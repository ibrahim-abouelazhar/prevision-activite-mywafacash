"""Tests de P5-D : preparation de l'historique d'inference.

Couvre les 19 exigences du cahier des charges P5-D. Les tests sont ecrits
contre le COMPORTEMENT contractuel, pas contre l'implementation : ils
resteraient valides si l'orchestration etait reecrite autrement, tant que le
flux source -> grille -> anomalies -> controles est respecte.

Le referentiel reel (`data/referentiel/anomalies.csv`) n'est utilise que par
les tests qui portent explicitement sur lui. Partout ailleurs on injecte un
referentiel FABRIQUE : un test ne doit pas devenir rouge parce que l'IT a
confirme un incident.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.aggregation import appliquer_masque_anomalies as masque_entrainement
from src.data.aggregation import completer_grille
from src.data.anomalies import charger_anomalies
from src.inference.exceptions import DonneesInvalides, HistoriqueInsuffisant
from src.inference.preparation import (
    COLONNE_TRACE,
    exiger_historique_servable,
    preparer_historique,
)

PRODUIT = "retrait"
AUTRE = "versement propre"
PAS = pd.Timedelta(minutes=15)


# --- Fabriques ----------------------------------------------------------------


def _table(
    produits=(PRODUIT,),
    debut="2026-01-01",
    instant="2026-04-01 08:00",
    graine=0,
):
    """Table agregee DENSE du contrat P5-A, bornee a `instant - 1 pas`."""
    fin = pd.Timestamp(instant) - PAS
    idx = pd.date_range(pd.Timestamp(debut), fin, freq="15min")
    rng = np.random.default_rng(graine)
    morceaux = [
        pd.DataFrame(
            {
                "produit": p,
                "slot_start": idx,
                "nbre_transaction": rng.integers(1, 50, len(idx)),
            }
        )
        for p in produits
    ]
    return pd.concat(morceaux, ignore_index=True)


def _referentiel(lignes):
    """Referentiel fabrique, deja au format rendu par `charger_anomalies`."""
    table = pd.DataFrame(
        lignes,
        columns=[
            "type",
            "date_debut",
            "slot_debut",
            "date_fin",
            "slot_fin",
            "produit",
            "statut",
            "motif",
        ],
    )
    for colonne in ("date_debut", "date_fin"):
        table[colonne] = pd.to_datetime(table[colonne])
    for colonne in ("slot_debut", "slot_fin"):
        table[colonne] = table[colonne].astype(int)
    return table


def _incident(date, slot_debut, slot_fin, produit="*", statut="confirme"):
    return (
        "incident_plateforme",
        date,
        slot_debut,
        date,
        slot_fin,
        produit,
        statut,
        "test",
    )


def _cible(grille, produit, date, slot):
    ligne = grille[
        (grille["produit"] == produit)
        & (grille["date"] == pd.Timestamp(date))
        & (grille["slot"] == slot)
    ]
    assert len(ligne) == 1, f"creneau ({produit}, {date}, {slot}) absent ou duplique"
    return ligne["nb_transactions"].iloc[0]


# --- 1. Historique normal -----------------------------------------------------


def test_historique_sans_anomalie_active_est_inchange():
    """Exigence 1 : un referentiel sans entree ACTIVE ne change rien.

    A la maille 15min la politique retient `confirme` ET `provisoire` ; le
    referentiel neutre est donc ici le referentiel vide.
    """
    table = _table()
    ref = _referentiel([])

    grille, rapport = preparer_historique(table, "15min", anomalies=ref)

    assert rapport.total_masque == 0
    assert not grille[COLONNE_TRACE].any()
    assert grille["nb_transactions"].isna().sum() == 0


# --- 2, 3, 4. Statuts confirme / provisoire -----------------------------------


def test_anomalie_confirmee_met_la_cible_a_na():
    """Exigence 2 : une anomalie confirmee -> nb_transactions = NA."""
    ref = _referentiel([_incident("2026-02-10", 40, 44)])

    grille, rapport = preparer_historique(_table(), "15min", anomalies=ref)

    assert rapport.total_masque == 5  # slots 40..44 inclus
    for slot in range(40, 45):
        assert pd.isna(_cible(grille, PRODUIT, "2026-02-10", slot))


def test_anomalie_provisoire_masquee_en_15min():
    """Exigence 3 : en 15min le provisoire EST masque.

    C'est la convention d'entrainement de `final_15min` : le masque de
    `config.yaml` a ete applique sans distinction de statut, et ces entrees
    sont aujourd'hui `provisoire` dans le referentiel versionne.
    """
    ref = _referentiel([_incident("2026-02-10", 40, 44, statut="provisoire")])

    grille, rapport = preparer_historique(_table(), "15min", anomalies=ref)

    assert rapport.statuts_actifs == ("confirme", "provisoire")
    assert rapport.total_masque == 5
    assert pd.isna(_cible(grille, PRODUIT, "2026-02-10", 42))


def test_surcharge_explicite_de_la_politique():
    """Exigence 4 : la politique de maille reste surchargeable pour l'audit."""
    ref = _referentiel([_incident("2026-02-10", 40, 44, statut="provisoire")])

    grille, rapport = preparer_historique(
        _table(), "15min", anomalies=ref, statuts_actifs={"confirme"}
    )

    assert rapport.statuts_actifs == ("confirme",)
    assert rapport.total_masque == 0
    assert pd.notna(_cible(grille, PRODUIT, "2026-02-10", 42))


# --- 5, 6. Changements d'heure ------------------------------------------------


def test_changement_heure_declare_est_masque():
    """Exigence 5 : un changement d'heure du referentiel est masque comme le reste."""
    ref = _referentiel(
        [
            (
                "changement_heure",
                "2026-03-22",
                9,
                "2026-03-22",
                12,
                "*",
                "confirme",
                "bascule legale",
            )
        ]
    )

    grille, rapport = preparer_historique(_table(), "15min", anomalies=ref)

    assert rapport.total_masque == 4
    for slot in range(9, 13):
        assert pd.isna(_cible(grille, PRODUIT, "2026-03-22", slot))


def test_aucun_changement_heure_invente_pour_une_annee_sans_entree():
    """Exigence 6 : aucune date n'est deduite d'une regle calendaire.

    L'historique couvre le dernier dimanche de mars 2026 (29), date a laquelle
    une regle calendaire europeenne classique placerait une bascule. Le
    referentiel n'en declare aucune : rien ne doit etre masque.
    """
    table = _table(debut="2026-03-01", instant="2026-03-31 08:00")
    ref = _referentiel([])

    grille, rapport = preparer_historique(table, "15min", anomalies=ref)

    assert rapport.anomalies_actives == 0
    assert rapport.total_masque == 0
    assert grille["nb_transactions"].isna().sum() == 0


def test_referentiel_reel_ne_masque_que_les_changements_heure_declares():
    """Le referentiel LIVRE ne porte que 4 confirmes, tous des changements d'heure."""
    reel = charger_anomalies()
    confirmes = reel[reel["statut"] == "confirme"]

    assert set(confirmes["type"]) == {"changement_heure"}
    dates = set(confirmes["date_debut"].dt.strftime("%Y-%m-%d"))

    table = _table(debut="2026-01-01", instant="2026-04-01 08:00")
    # Surcharge explicite : on isole ici les seuls confirmes pour verifier leur
    # nature. La politique de service de la maille 15min est testee ailleurs.
    grille, rapport = preparer_historique(
        table, "15min", anomalies=reel, statuts_actifs={"confirme"}
    )

    masques = grille.loc[grille[COLONNE_TRACE], "date"].dt.strftime("%Y-%m-%d")
    assert set(masques) <= dates
    assert rapport.statuts_actifs == ("confirme",)


# --- 7, 8. Portee produit -----------------------------------------------------


def test_anomalie_produit_laisse_les_autres_produits_intacts():
    """Exigence 7 : une anomalie nominative ne touche que son produit."""
    ref = _referentiel([_incident("2026-02-10", 40, 44, produit=PRODUIT)])

    grille, rapport = preparer_historique(
        _table(produits=(PRODUIT, AUTRE)), "15min", anomalies=ref
    )

    assert rapport.creneaux_masques == {PRODUIT: 5}
    assert pd.isna(_cible(grille, PRODUIT, "2026-02-10", 42))
    assert pd.notna(_cible(grille, AUTRE, "2026-02-10", 42))


def test_anomalie_globale_touche_tous_les_produits():
    """Exigence 8 : `*` designe toute la plateforme."""
    ref = _referentiel([_incident("2026-02-10", 40, 44, produit="*")])

    grille, rapport = preparer_historique(
        _table(produits=(PRODUIT, AUTRE)), "15min", anomalies=ref
    )

    assert rapport.creneaux_masques == {PRODUIT: 5, AUTRE: 5}
    assert pd.isna(_cible(grille, PRODUIT, "2026-02-10", 42))
    assert pd.isna(_cible(grille, AUTRE, "2026-02-10", 42))


# --- 9, 10, 11. Contrat zero / NA ---------------------------------------------


def test_vrai_zero_reste_zero():
    """Exigence 9 : un creneau sans transaction reste 0, jamais NA."""
    table = _table()
    # Table CREUSE : on retire une journee entiere de creneaux, que la grille
    # doit recreer a zero.
    trous = table["slot_start"].dt.normalize() == pd.Timestamp("2026-02-11")
    creuse = table[~trous]
    ref = _referentiel([_incident("2026-02-10", 40, 44)])

    grille, _ = preparer_historique(creuse, "15min", anomalies=ref)

    recrees = grille[grille["date"] == pd.Timestamp("2026-02-11")]
    assert len(recrees) == 96
    assert (recrees["nb_transactions"] == 0).all()
    assert not recrees[COLONNE_TRACE].any()


def test_na_de_masque_reste_na_et_nest_jamais_comble():
    """Exigence 10 : aucun NA -> 0 apres masquage."""
    ref = _referentiel([_incident("2026-02-10", 1, 96)])

    grille, _ = preparer_historique(_table(), "15min", anomalies=ref)

    jour = grille[grille["date"] == pd.Timestamp("2026-02-10")]
    assert jour["nb_transactions"].isna().all()
    assert (jour["nb_transactions"] == 0).sum() == 0


def test_na_de_source_est_preserve_et_non_marque_suspect():
    """Un inconnu de la SOURCE reste NA, mais n'est pas une anomalie declaree."""
    table = _table()
    cible = table["slot_start"] == pd.Timestamp("2026-02-12 10:00")
    table.loc[cible, "nbre_transaction"] = pd.NA
    table["nbre_transaction"] = table["nbre_transaction"].astype("Int64")

    grille, rapport = preparer_historique(table, "15min", anomalies=_referentiel([]))

    assert pd.isna(_cible(grille, PRODUIT, "2026-02-12", 41))
    assert rapport.total_masque == 0
    assert not grille[COLONNE_TRACE].any()


def test_aucune_ligne_supprimee_par_le_masque():
    """Exigence 11 : le masque modifie des valeurs, jamais la cardinalite."""
    table = _table(produits=(PRODUIT, AUTRE))
    sans, _ = preparer_historique(table, "15min", anomalies=_referentiel([]))
    avec, _ = preparer_historique(
        table, "15min", anomalies=_referentiel([_incident("2026-02-10", 1, 96)])
    )

    assert len(sans) == len(avec)
    pd.testing.assert_series_equal(sans["slot_start"], avec["slot_start"])
    pd.testing.assert_series_equal(sans["produit"], avec["produit"])


def test_le_masque_ne_touche_que_la_cible():
    """Exigence 6 du cahier : seule `nb_transactions` est modifiee."""
    table = _table()
    ref = _referentiel([_incident("2026-02-10", 40, 44)])
    sans, _ = preparer_historique(table, "15min", anomalies=_referentiel([]))
    avec, _ = preparer_historique(table, "15min", anomalies=ref)

    for colonne in ("produit", "slot_start", "date", "slot"):
        pd.testing.assert_series_equal(sans[colonne], avec[colonne])


# --- 12. La cible future n'est pas dans l'historique --------------------------


def test_historique_ne_contient_pas_la_cible_future():
    """Exigence 12 : rien a `t` ni au-dela."""
    instant = pd.Timestamp("2026-04-01 08:00")
    grille, _ = preparer_historique(
        _table(instant=instant), "15min", instant, anomalies=_referentiel([])
    )

    assert grille["slot_start"].max() == instant - PAS
    assert (grille["slot_start"] < instant).all()


def test_la_cible_future_nest_jamais_masquee_comme_anomalie():
    """Une anomalie declaree a `t` ne cree pas de ligne et ne masque rien."""
    instant = pd.Timestamp("2026-04-01 08:00")
    # 08:00 = slot 33 du 2026-04-01, soit exactement la cible.
    ref = _referentiel([_incident("2026-04-01", 33, 33)])

    grille, rapport = preparer_historique(
        _table(instant=instant), "15min", instant, anomalies=ref
    )

    assert rapport.total_masque == 0
    assert (grille["slot_start"] < instant).all()


# --- 13, 14. Fraicheur --------------------------------------------------------


def test_fraicheur_nominale_est_acceptee():
    """Exigence 14 : historique complet jusqu'a t-1 -> servable."""
    instant = pd.Timestamp("2026-04-01 08:00")
    _, rapport = preparer_historique(
        _table(instant=instant), "15min", instant, anomalies=_referentiel([])
    )

    assert rapport.historique.produits[PRODUIT].retard_creneaux == 0
    exiger_historique_servable(rapport, PRODUIT)


def test_historique_arrete_avant_t_moins_1_est_refuse():
    """Exigence 13 : un retard est constate puis refuse, jamais comble."""
    instant = pd.Timestamp("2026-04-01 08:00")
    # La source s'arrete 4 creneaux trop tot.
    table = _table(instant=instant - 4 * PAS)

    grille, rapport = preparer_historique(
        table, "15min", instant, anomalies=_referentiel([])
    )

    assert rapport.historique.produits[PRODUIT].retard_creneaux == 4
    # Les creneaux manquants n'ont pas ete fabriques.
    assert grille["slot_start"].max() == instant - 5 * PAS
    with pytest.raises(DonneesInvalides, match="retard"):
        exiger_historique_servable(rapport, PRODUIT)


def test_fraicheur_relue_apres_masque_sur_le_bord_droit():
    """Un incident confirme au bord droit fait reculer la derniere valeur FIABLE.

    La grille, elle, s'arrete toujours a t-1 : `retard_creneaux` de P5-B reste
    nominal. C'est le controle de P5-D qui doit le voir.
    """
    instant = pd.Timestamp("2026-04-01 08:00")
    # 07:00..07:45 du 2026-04-01 = slots 29..32, les 4 derniers creneaux.
    ref = _referentiel([_incident("2026-04-01", 29, 32)])

    _, rapport = preparer_historique(
        _table(instant=instant), "15min", instant, anomalies=ref
    )

    assert rapport.historique.produits[PRODUIT].retard_creneaux == 0
    assert any("FIABLE" in a for a in rapport.avertissements)


def test_historique_en_avance_est_une_fuite():
    """Une table depassant t-1 est refusee : lire la cible serait une fuite."""
    instant = pd.Timestamp("2026-04-01 08:00")
    table = _table(instant=instant + 4 * PAS)

    _, rapport = preparer_historique(
        table, "15min", instant, anomalies=_referentiel([])
    )

    assert rapport.historique.produits[PRODUIT].retard_creneaux < 0
    with pytest.raises(DonneesInvalides, match="fuite"):
        exiger_historique_servable(rapport, PRODUIT)


# --- 15. Profondeur contractuelle 28 jours ------------------------------------


def test_historique_profond_est_accepte():
    """Exigence 14 : au-dela de 28 jours, l'historique est servable."""
    instant = pd.Timestamp("2026-04-01 08:00")
    _, rapport = preparer_historique(
        _table(debut="2026-01-01", instant=instant),
        "15min",
        instant,
        anomalies=_referentiel([]),
    )

    assert rapport.profondeur_observable[PRODUIT] >= 28
    exiger_historique_servable(rapport, PRODUIT)


def test_historique_trop_court_leve_historique_insuffisant():
    """Exigence 15 : moins de 28 jours -> HistoriqueInsuffisant."""
    instant = pd.Timestamp("2026-04-01 08:00")
    _, rapport = preparer_historique(
        _table(debut="2026-03-20", instant=instant),
        "15min",
        instant,
        anomalies=_referentiel([]),
    )

    assert rapport.profondeur_observable[PRODUIT] < 28
    with pytest.raises(HistoriqueInsuffisant, match="OBSERVABLE"):
        exiger_historique_servable(rapport, PRODUIT)


def test_les_na_du_masque_ne_comptent_pas_comme_des_jours_disponibles():
    """Exigence 9 du cahier : ne pas conclure sur l'etendue max - min.

    L'historique s'ETEND sur 32 jours, mais 10 journees entieres sont masquees
    par un incident confirme. L'etendue passerait le seuil de 28 ; la
    profondeur observable, non.
    """
    instant = pd.Timestamp("2026-04-02 00:00")
    table = _table(debut="2026-03-01", instant=instant)
    ref = _referentiel(
        [_incident(d.strftime("%Y-%m-%d"), 1, 96) for d in pd.date_range("2026-03-05", periods=10)]
    )

    _, rapport = preparer_historique(table, "15min", instant, anomalies=ref)

    etendue = rapport.historique.produits[PRODUIT].jours
    observable = rapport.profondeur_observable[PRODUIT]
    assert etendue > 28, "le test perd son sens si l'etendue ne depasse pas le seuil"
    assert observable == pytest.approx(etendue - 10)
    assert observable < 28
    with pytest.raises(HistoriqueInsuffisant):
        exiger_historique_servable(rapport, PRODUIT)


def test_produit_absent_de_la_grille():
    """Un produit inconnu de l'historique prepare est refuse franchement."""
    instant = pd.Timestamp("2026-04-01 08:00")
    _, rapport = preparer_historique(
        _table(), "15min", instant, anomalies=_referentiel([])
    )

    with pytest.raises(HistoriqueInsuffisant, match="absent"):
        exiger_historique_servable(rapport, "produit fantome")


# --- 16, 17, 18. Grille, semantique temporelle, fuite -------------------------


def test_grille_reste_complete_apres_masquage():
    """Exigence 16 : le masque ne troue pas la grille, il change des valeurs."""
    table = _table(debut="2026-02-01", instant="2026-03-01 00:00")
    ref = _referentiel([_incident("2026-02-10", 1, 96)])

    grille, _ = preparer_historique(table, "15min", anomalies=ref)

    par_jour = grille.groupby("date").size()
    assert (par_jour == 96).all()
    assert not grille.duplicated(["produit", "slot_start"]).any()
    assert grille["slot_start"].is_monotonic_increasing


def test_lag_96_conserve_sa_semantique_temporelle():
    """Exigence 17 : 96 creneaux en arriere = exactement 24 heures.

    C'est l'invariant que la grille complete existe pour garantir, et qu'un
    masque mal concu casserait s'il supprimait des lignes.
    """
    ref = _referentiel([_incident("2026-02-10", 1, 96)])
    grille, _ = preparer_historique(_table(), "15min", anomalies=ref)

    serie = grille.sort_values("slot_start").reset_index(drop=True)
    ecart = serie["slot_start"] - serie["slot_start"].shift(96)
    assert (ecart.dropna() == pd.Timedelta(days=1)).all()


def test_aucune_fuite_temporelle_le_masque_ne_regarde_pas_le_futur():
    """Exigence 18 : tronquer l'historique plus tot ne change pas le passe.

    Si le masquage dependait de valeurs futures, couper la table modifierait
    les creneaux anterieurs. Ils doivent etre identiques.
    """
    ref = _referentiel([_incident("2026-02-10", 40, 44)])
    longue, _ = preparer_historique(
        _table(instant="2026-04-01 08:00"), "15min", anomalies=ref
    )
    courte, _ = preparer_historique(
        _table(instant="2026-03-01 08:00"), "15min", anomalies=ref
    )

    commun = longue[longue["slot_start"].isin(courte["slot_start"])].reset_index(
        drop=True
    )
    courte = courte.reset_index(drop=True)
    pd.testing.assert_frame_equal(commun, courte)


# --- 19. Compatibilite avec features_inference --------------------------------


def test_resultat_compatible_avec_construire_features():
    """Exigence 19 : la sortie alimente P5-C sans adaptation.

    On n'appelle pas `construire_features` (elle exige un modele charge, hors
    perimetre P5-D) mais son assembleur, qui porte tout le contrat de forme.
    """
    from src.inference.features_inference import _assembler

    instant = pd.Timestamp("2026-04-01 08:00")
    ref = _referentiel([_incident("2026-02-10", 40, 44)])
    grille, _ = preparer_historique(
        _table(instant=instant), "15min", instant, anomalies=ref
    )

    assemble = _assembler(grille, PRODUIT, instant, "15min")

    assert assemble["slot_start"].max() == instant
    assert pd.isna(assemble["nb_transactions"].iloc[-1])
    assert str(assemble["nb_transactions"].dtype) == "Int32"


def test_les_features_longues_traversent_un_historique_masque():
    """Exigence 19 du cahier : les six features longues traversent le masque.

    Les formules ne sont PAS modifiees : on les applique telles quelles a une
    grille masquee et on verifie le comportement attendu — un creneau masque
    reste NA, et un lag pointant sur un creneau masque rend NA. C'est
    exactement ce qui se passe a l'entrainement, ou le masque precede aussi le
    feature engineering.
    """
    from src.features.lag_rolling_features import (
        ajouter_decalages,
        ajouter_fenetres_glissantes,
        ajouter_fenetres_meme_creneau,
    )

    instant = pd.Timestamp("2026-06-01 00:00")
    table = _table(debut="2026-01-01", instant=instant)
    jour_masque = "2026-03-10"
    ref = _referentiel([_incident(jour_masque, 1, 96)])
    grille, _ = preparer_historique(table, "15min", anomalies=ref)

    # `_horodatage` est la cle de tri exigee par `verifier_tri`, posee a
    # l'identique de ce que fait `_assembler` en P5-C : `slot_start` la porte
    # deja, on la recopie sans la recalculer.
    travail = grille.copy()
    travail["_horodatage"] = travail["slot_start"]

    enrichie = ajouter_decalages(travail, [1, 96, 672, 1344])
    enrichie = ajouter_fenetres_glissantes(enrichie, [672])
    enrichie = ajouter_fenetres_meme_creneau(enrichie, [28], "15min")

    attendues = ["lag_1", "lag_96", "lag_672", "lag_1344", "moy_672",
                 "moy_meme_creneau_28j"]
    assert all(c in enrichie.columns for c in attendues)

    # 1. La cible masquee reste NA : aucune feature ne l'a comblee.
    masquee = enrichie[COLONNE_TRACE]
    assert enrichie.loc[masquee, "nb_transactions"].isna().all()

    # 2. Un lag pointant DANS la journee masquee rend NA. `lag_96` = 24 h :
    #    le lendemain du jour masque doit etre integralement NA.
    lendemain = enrichie["date"] == pd.Timestamp(jour_masque) + pd.Timedelta(days=1)
    assert enrichie.loc[lendemain, "lag_96"].isna().all()

    # 3. Hors zone d'influence, les features restent calculees : le masque
    #    n'a pas contamine tout l'historique.
    loin = enrichie["date"] == pd.Timestamp("2026-05-20")
    assert enrichie.loc[loin, "lag_96"].notna().all()
    assert enrichie.loc[loin, "moy_672"].notna().all()
    assert enrichie.loc[loin, "moy_meme_creneau_28j"].notna().all()


# --- Parite entrainement / inference ------------------------------------------


def test_parite_masque_entrainement_vs_inference():
    """Test critique (cahier §11) : meme anomalie -> meme observation masquee.

    Le chemin d'entrainement (`completer_grille` + masque depuis des periodes)
    et le chemin d'inference (P5-D) doivent produire le MEME historique masque.
    Les deux masques sont pilotes par les memes 4 entrees confirmees du
    referentiel reel.
    """
    reel = charger_anomalies()
    confirmes = reel[reel["statut"] == "confirme"]
    instant = pd.Timestamp("2026-04-01 08:00")
    table = _table(debut="2026-01-01", instant=instant)

    # --- chemin inference. On aligne explicitement les DEUX cotes sur les
    # memes entrees (les confirmees), sinon le test comparerait deux
    # referentiels differents et non deux chemins de code.
    inference, _ = preparer_historique(
        table, "15min", instant, anomalies=reel, statuts_actifs={"confirme"}
    )

    # --- chemin entrainement, avec ses propres conventions
    panel = table.copy()
    panel["date"] = panel["slot_start"].dt.normalize()
    panel["slot"] = (
        panel["slot_start"].dt.hour * 60 + panel["slot_start"].dt.minute
    ) // 15 + 1
    panel = panel.rename(columns={"nbre_transaction": "nb_transactions"})
    entrainement = completer_grille(
        panel[["produit", "date", "slot", "nb_transactions"]],
        {"grille": {"slots_par_jour": 96}},
        produits=[PRODUIT],
        dates=pd.date_range("2026-01-01", instant.normalize(), freq="D"),
    )
    periodes = [
        {
            "date": ligne.date_debut.strftime("%Y-%m-%d"),
            "slot_debut": int(ligne.slot_debut),
            "slot_fin": int(ligne.slot_fin),
            "produits": ["*"],
        }
        for ligne in confirmes.itertuples()
    ]
    entrainement = masque_entrainement(entrainement, periodes)
    entrainement["produit"] = entrainement["produit"].astype(str)

    gauche = inference.set_index(["produit", "date", "slot"])
    droite = entrainement.set_index(["produit", "date", "slot"])
    commun = gauche.index.intersection(droite.index)
    assert len(commun) > 5000, "intersection trop petite pour conclure"

    gauche, droite = gauche.loc[commun], droite.loc[commun]

    # meme anomalie -> meme observation masquee
    pd.testing.assert_series_equal(
        gauche[COLONNE_TRACE], droite[COLONNE_TRACE], check_names=False
    )
    # NA aux memes endroits
    pd.testing.assert_series_equal(
        gauche["nb_transactions"].isna(),
        droite["nb_transactions"].isna(),
        check_names=False,
    )
    # memes valeurs fiables -> inchangees
    fiables = gauche["nb_transactions"].notna()
    pd.testing.assert_series_equal(
        gauche.loc[fiables, "nb_transactions"],
        droite.loc[fiables, "nb_transactions"],
        check_names=False,
    )


# --- Maille horaire et perimetre du registre ----------------------------------


def test_maille_horaire_masquee_avec_la_bonne_convention():
    """A la maille heure, le slot 1-24 du masque doit designer la bonne heure.

    Le referentiel raisonne en slots de 15 min ; a la maille horaire la grille
    porte `heure` (0-23). Une erreur de translation masquerait la mauvaise
    heure — silencieusement.
    """
    idx = pd.date_range("2026-01-01", "2026-04-01 07:00", freq="h")
    rng = np.random.default_rng(3)
    table = pd.DataFrame(
        {
            "produit": "distribution cash express",
            "slot_start": idx,
            "nbre_transaction": rng.integers(1, 50, len(idx)),
        }
    )
    # slot 10 en convention 1-24 = heure 9.
    ref = _referentiel([_incident("2026-02-10", 10, 10)])

    # La politique de SERVICE a la maille heure est le frozenset vide (le
    # modele gele n'a vu aucun masque) ; on la surcharge ici parce que ce test
    # porte sur la TRANSLATION slot -> heure, pas sur la politique.
    grille, rapport = preparer_historique(
        table, "heure", anomalies=ref, statuts_actifs={"confirme"}
    )

    assert rapport.total_masque == 1
    ligne = grille[grille[COLONNE_TRACE]]
    assert ligne["heure"].iloc[0] == 9
    assert ligne["slot_start"].iloc[0] == pd.Timestamp("2026-02-10 09:00")
    assert "slot" not in grille.columns


def test_perimetre_des_produits_ml_du_registre():
    """Exigence 12 du cahier : la preparation marche sur le perimetre servi.

    Les 18 produits ML du registre (13 en 15 min, 5 en horaire) doivent tous
    traverser la preparation. Les 25 Classe 3 et 3 Classe 2 ne passent pas ici.
    """
    from src.models.routage import charger_registre

    registre = charger_registre()
    quinze = [p for p, e in registre.items() if e.strategie_code == "lgbm_15min"]
    assert len(quinze) == 13

    table = _table(produits=tuple(quinze), debut="2026-03-01", instant="2026-04-01 08:00")
    grille, rapport = preparer_historique(
        table, "15min", pd.Timestamp("2026-04-01 08:00"), anomalies=charger_anomalies()
    )

    assert set(grille["produit"]) == set(quinze)
    assert len(rapport.historique.produits) == 13
    for produit in quinze:
        exiger_historique_servable(rapport, produit)
