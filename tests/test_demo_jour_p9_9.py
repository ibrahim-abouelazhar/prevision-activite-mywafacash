"""Declenchement de la maille JOUR dans le scenario de demonstration (P9-9).

Ce que ces tests couvrent
-------------------------
Le chainon manquant identifie a l'audit : `demo_scenario` produisait `15min` et
`heure` mais AUCUNE ligne `jour`, parce que rien n'appelait le chemin des trois
regles gelees de Classe 2. `ScenarioDemo._prevoir_jour_si_cloture` comble ce
trou, et c'est lui — et lui seul — qui est teste ici.

Ce qui n'est PAS retesté, parce que deja couvert ailleurs :

- la densification de l'historique journalier : `test_historique_jour_p9_4.py` ;
- la forme des lignes `jour` produites par `resultats_en_lignes` (creneau NULL,
  refus persistes avec leur statut) : `test_ecrivain_predictions_p8_4.py` ;
- le refus de la maille `jour` par l'ordonnanceur : `test_ordonnanceur_p8_3.py`.

La strategie de test
--------------------
Les collaborateurs LOURDS sont doubles — `prevoir` (qui lirait SQL, chargerait
le referentiel et construirait un `Predicteur`) et `watermark_batch`. Ce qui est
reellement exerce, c'est la DECISION : un jour vient-il de clôturer, quelle date
est visee, et le flux transmis est-il celui du scenario.

Deux tests vont au bout de la chaine reelle (`resultats_en_lignes`) pour
verifier la FORME persistee, sans base : la fonction est pure.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.ecrivain_predictions import (
    NIVEAUX_AVEC_CRENEAU,
    NIVEAUX_PERSISTES,
    resultats_en_lignes,
)
from src.demo.etat import EtatScenario
from src.demo.scenario import RapportStep, ScenarioDemo
from src.inference.types import ResultatPrevision

#: Les trois produits de Classe 2 et leurs strategies gelees. Miroir de
#: `scripts.prevoir_jour.STRATEGIE_ATTENDUE` ; un ecart doit casser ici.
CLASSE_2 = {
    7: ("Annulation cash express", "mm7"),
    28: ("Retour Cash Express", "mm56"),
    33: ("Virement reçu", "regle_paie"),
}


# ---------------------------------------------------------------------------
# Outillage
# ---------------------------------------------------------------------------


class EcrivainDouble:
    """Compte les appels et conserve les resultats, sans SQL."""

    def __init__(self) -> None:
        self.appels: list[list] = []

    def ecrire(self, resultats):
        self.appels.append(list(resultats))

        class _Rapport:
            inserees = len(resultats)
            mises_a_jour = 0
            inchangees = 0

        return _Rapport()


def resultat(produit: str, strategie: str, cible: pd.Timestamp, statut: str = "ok"):
    """`ResultatPrevision` a la maille jour, servi ou refuse."""
    return ResultatPrevision(
        produit=produit,
        instant=pd.Timestamp(cible).normalize(),
        maille="jour",
        strategie_code=strategie,
        statut=statut,
        # L'invariant du contrat impose `prediction=None` des que le statut
        # n'est pas `ok` : il est verifie a la CONSTRUCTION, pas ici.
        prediction=3.5 if statut == "ok" else None,
        message=None if statut == "ok" else "historique trop court",
    )


def scenario_pret(tmp_path: Path, monkeypatch, watermark, prevoir_double=None):
    """`ScenarioDemo` arme pour la maille jour, sans SQL ni modeles.

    `_dernier_jour_jour_servi_sql` est neutralise : la relecture SQL du garde-fou
    a sa propre couverture, et la laisser active exigerait une base.
    """
    from src.demo import scenario as module

    chemin = tmp_path / "demo_state.json"
    etat = EtatScenario(
        scenario="flux_du_scenario",
        debut=pd.Timestamp("2026-05-03 23:45"),
        fin=pd.Timestamp("2026-05-04 00:30"),
        pas_minutes=15,
        temps_simule=pd.Timestamp("2026-05-03 23:45"),
        base="MyWafacash_Dev",
    )
    etat.ecrire(chemin)

    demo = ScenarioDemo(chemin_etat=chemin)
    demo._etat = etat
    demo._ecrivain_predictions = EcrivainDouble()
    monkeypatch.setattr(
        ScenarioDemo, "_dernier_jour_jour_servi_sql", lambda self: None
    )

    vus: dict = {}

    def _watermark(flux=None, fabrique_connexion=None):
        vus["flux_watermark"] = flux
        return watermark

    monkeypatch.setattr(
        "src.api.service_activite.watermark_batch", _watermark
    )

    def _prevoir_defaut(source=None, date_cible=None, flux=None, **kw):
        vus["flux_prevoir"] = flux
        vus["date_cible"] = date_cible
        resultats = [
            resultat(libelle, strategie, date_cible)
            for _pid, (libelle, strategie) in CLASSE_2.items()
        ]
        return resultats, None, date_cible

    import scripts.prevoir_jour as module_prevoir

    monkeypatch.setattr(
        module_prevoir, "prevoir", prevoir_double or _prevoir_defaut
    )
    return demo, vus


def etat_du(demo) -> EtatScenario:
    return demo._etat


# ===========================================================================
# 1. Journee NON clôturee -> aucune prevision jour
# ===========================================================================


def test_journee_non_cloturee_ne_declenche_rien(tmp_path, monkeypatch):
    """A 13:00 le 04/05, la journee du 04/05 n'est pas clôturee.

    Le dernier jour clôture est le 03/05. Si le garde-fou le connait deja, rien
    ne doit etre servi : c'est le cas NOMINAL de l'immense majorite des STEP.
    """
    demo, vus = scenario_pret(
        tmp_path, monkeypatch, pd.Timestamp("2026-05-04 13:00")
    )
    demo._dernier_jour_servi = pd.Timestamp("2026-05-03")

    rapport = RapportStep(
        instant_precedent=pd.Timestamp("2026-05-04 12:45"),
        instant_courant=pd.Timestamp("2026-05-04 13:00"),
    )
    demo._prevoir_jour_si_cloture(rapport, rapport.instant_courant)

    assert demo._ecrivain_predictions.appels == []
    assert "jour" not in rapport.previsions
    assert "date_cible" not in vus
    assert rapport.erreurs == []


def test_watermark_absent_ne_declenche_rien(tmp_path, monkeypatch):
    """Sans borne connue, aucune journee n'est clôturee. Aucune date fabriquee."""
    demo, vus = scenario_pret(tmp_path, monkeypatch, None)

    rapport = RapportStep(
        instant_precedent=pd.Timestamp("2026-05-04 12:45"),
        instant_courant=pd.Timestamp("2026-05-04 13:00"),
    )
    demo._prevoir_jour_si_cloture(rapport, rapport.instant_courant)

    assert demo._ecrivain_predictions.appels == []
    assert rapport.erreurs == []


# ===========================================================================
# 2. Passage non clôturee -> clôturee : exactement 3 previsions
# ===========================================================================


def test_franchissement_de_minuit_declenche_trois_previsions(tmp_path, monkeypatch):
    """Le watermark atteint `2026-05-04 00:00` : le 03/05 devient clôture.

    Critere `est_traitee` a la maille jour : minuit(03/05) + 1j <= watermark.
    Le jour VISE est alors le lendemain du dernier clôture, soit le 04/05.
    """
    demo, vus = scenario_pret(
        tmp_path, monkeypatch, pd.Timestamp("2026-05-04 00:00")
    )

    rapport = RapportStep(
        instant_precedent=pd.Timestamp("2026-05-03 23:45"),
        instant_courant=pd.Timestamp("2026-05-04 00:00"),
    )
    demo._prevoir_jour_si_cloture(rapport, rapport.instant_courant)

    assert len(demo._ecrivain_predictions.appels) == 1
    resultats = demo._ecrivain_predictions.appels[0]
    assert len(resultats) == 3
    assert rapport.previsions["jour"] == 3
    assert rapport.refus["jour"] == 0
    assert rapport.erreurs == []


def test_date_cible_est_le_lendemain_du_dernier_jour_cloture(tmp_path, monkeypatch):
    """La cible vient du WATERMARK, jamais de l'horloge ni de `temps_simule`.

    `temps_simule` vaut ici 23:45 le 03/05 ; la cible doit valoir le 04/05,
    deduite de la clôture et non de la position du scenario.
    """
    demo, vus = scenario_pret(
        tmp_path, monkeypatch, pd.Timestamp("2026-05-04 00:00")
    )

    rapport = RapportStep(
        instant_precedent=pd.Timestamp("2026-05-03 23:45"),
        instant_courant=pd.Timestamp("2026-05-04 00:00"),
    )
    demo._prevoir_jour_si_cloture(rapport, rapport.instant_courant)

    assert vus["date_cible"] == pd.Timestamp("2026-05-04")
    assert demo._dernier_jour_servi == pd.Timestamp("2026-05-03")


def test_les_trois_produits_et_leurs_strategies(tmp_path, monkeypatch):
    """Produits 7 / 28 / 33, strategies mm7 / mm56 / regle_paie."""
    demo, _ = scenario_pret(
        tmp_path, monkeypatch, pd.Timestamp("2026-05-04 00:00")
    )

    rapport = RapportStep(
        instant_precedent=pd.Timestamp("2026-05-03 23:45"),
        instant_courant=pd.Timestamp("2026-05-04 00:00"),
    )
    demo._prevoir_jour_si_cloture(rapport, rapport.instant_courant)

    resultats = demo._ecrivain_predictions.appels[0]
    obtenus = {(r.produit, r.strategie_code) for r in resultats}
    attendus = {(libelle, strat) for libelle, strat in CLASSE_2.values()}
    assert obtenus == attendus
    assert all(r.maille == "jour" for r in resultats)


# ===========================================================================
# 3. Forme persistee : creneau et bornes horaires a NULL
# ===========================================================================


def test_les_lignes_jour_portent_un_creneau_null(tmp_path, monkeypatch):
    """`plage_horaire_id`, `heure_debut` et `heure_fin` sont NULL a la maille jour.

    Verifie sur la vraie fonction de traduction, pas sur un double : c'est elle
    qui decide de la forme, et elle est pure.
    """
    demo, _ = scenario_pret(
        tmp_path, monkeypatch, pd.Timestamp("2026-05-04 00:00")
    )
    rapport = RapportStep(
        instant_precedent=pd.Timestamp("2026-05-03 23:45"),
        instant_courant=pd.Timestamp("2026-05-04 00:00"),
    )
    demo._prevoir_jour_si_cloture(rapport, rapport.instant_courant)
    resultats = demo._ecrivain_predictions.appels[0]

    mapping = {libelle: pid for pid, (libelle, _s) in CLASSE_2.items()}
    lignes, _rapport_ecriture = resultats_en_lignes(resultats, mapping)

    assert len(lignes) == 3
    assert set(lignes["niveau_agregation"]) == {"jour"}
    assert set(lignes["date_plage"]) == {pd.Timestamp("2026-05-04")}
    for colonne in ("plage_horaire_id", "heure_debut", "heure_fin"):
        assert lignes[colonne].isna().all(), colonne
        # NULL et non NaN : `COLONNES_OBJET` force le dtype `object` pour que
        # l'absence survive jusqu'a SQL.
        assert all(valeur is None for valeur in lignes[colonne])
    assert set(lignes["produit_id"]) == set(CLASSE_2)
    assert "jour" in NIVEAUX_PERSISTES
    assert "jour" not in NIVEAUX_AVEC_CRENEAU


def test_les_refus_sont_persistes_avec_leur_statut_et_prediction_nulle(
    tmp_path, monkeypatch
):
    """Un refus s'ecrit AVEC son statut et `prediction = NULL`.

    Jamais converti en 0 : un zero est une mesure, un refus est une ignorance.
    """

    def _prevoir_refus(source=None, date_cible=None, flux=None, **kw):
        return (
            [
                resultat("Annulation cash express", "mm7", date_cible),
                resultat(
                    "Retour Cash Express",
                    "mm56",
                    date_cible,
                    statut="historique_insuffisant",
                ),
                resultat("Virement reçu", "regle_paie", date_cible),
            ],
            None,
            date_cible,
        )

    demo, _ = scenario_pret(
        tmp_path,
        monkeypatch,
        pd.Timestamp("2026-05-04 00:00"),
        prevoir_double=_prevoir_refus,
    )
    rapport = RapportStep(
        instant_precedent=pd.Timestamp("2026-05-03 23:45"),
        instant_courant=pd.Timestamp("2026-05-04 00:00"),
    )
    demo._prevoir_jour_si_cloture(rapport, rapport.instant_courant)

    # Le refus n'empeche PAS l'ecriture : les trois lignes partent.
    resultats = demo._ecrivain_predictions.appels[0]
    assert len(resultats) == 3
    assert rapport.previsions["jour"] == 2
    assert rapport.refus["jour"] == 1

    mapping = {libelle: pid for pid, (libelle, _s) in CLASSE_2.items()}
    lignes, _r = resultats_en_lignes(resultats, mapping)
    refusee = lignes[lignes["produit_id"] == 28].iloc[0]
    assert refusee["statut"] == "historique_insuffisant"
    assert refusee["prediction"] is None
    assert refusee["message"]
    # Les deux autres restent servies et chiffrees.
    servies = lignes[lignes["produit_id"] != 28]
    assert all(v is not None for v in servies["prediction"])


# ===========================================================================
# 4. Idempotence : un second STEP ne rejoue rien
# ===========================================================================


def test_second_step_sur_la_meme_journee_ne_rejoue_rien(tmp_path, monkeypatch):
    """Le garde-fou evite de reconstruire l'historique a chaque STEP.

    Couche 1 de l'idempotence — celle du COUT. La couche 2 (le MERGE SQL sur
    `(produit_id, niveau, date_plage, plage_horaire_id)`) est couverte par
    `test_ecrivain_predictions_p8_4.py`.
    """
    demo, vus = scenario_pret(
        tmp_path, monkeypatch, pd.Timestamp("2026-05-04 00:00")
    )

    for instant in ("2026-05-04 00:00", "2026-05-04 00:15", "2026-05-04 00:30"):
        rapport = RapportStep(
            instant_precedent=pd.Timestamp(instant),
            instant_courant=pd.Timestamp(instant),
        )
        demo._prevoir_jour_si_cloture(rapport, rapport.instant_courant)

    # Trois STEP, UN seul appel : les deux suivants voient le meme jour clôture.
    assert len(demo._ecrivain_predictions.appels) == 1


def test_une_nouvelle_cloture_declenche_a_nouveau(tmp_path, monkeypatch):
    """Le garde-fou bloque le REJEU, pas la journee suivante."""
    demo, vus = scenario_pret(
        tmp_path, monkeypatch, pd.Timestamp("2026-05-04 00:00")
    )
    rapport = RapportStep(
        instant_precedent=pd.Timestamp("2026-05-04 00:00"),
        instant_courant=pd.Timestamp("2026-05-04 00:00"),
    )
    demo._prevoir_jour_si_cloture(rapport, rapport.instant_courant)
    assert vus["date_cible"] == pd.Timestamp("2026-05-04")

    # Le watermark avance d'un jour : le 04/05 clôture a son tour.
    monkeypatch.setattr(
        "src.api.service_activite.watermark_batch",
        lambda flux=None, fabrique_connexion=None: pd.Timestamp("2026-05-05 00:00"),
    )
    rapport2 = RapportStep(
        instant_precedent=pd.Timestamp("2026-05-05 00:00"),
        instant_courant=pd.Timestamp("2026-05-05 00:00"),
    )
    demo._prevoir_jour_si_cloture(rapport2, rapport2.instant_courant)

    assert len(demo._ecrivain_predictions.appels) == 2
    assert vus["date_cible"] == pd.Timestamp("2026-05-05")


def test_plusieurs_journees_rattrapees_ne_servent_que_la_derniere(
    tmp_path, monkeypatch
):
    """Rattrapage : SEULE la journee la plus recemment clôturee est servie.

    Le watermark saute du 02/05 au 05/05. Les journees intermediaires ne
    donnent AUCUNE prevision retroactive — decision explicite, pas un oubli.
    """
    demo, vus = scenario_pret(
        tmp_path, monkeypatch, pd.Timestamp("2026-05-05 00:00")
    )
    demo._dernier_jour_servi = pd.Timestamp("2026-05-01")

    rapport = RapportStep(
        instant_precedent=pd.Timestamp("2026-05-05 00:00"),
        instant_courant=pd.Timestamp("2026-05-05 00:00"),
    )
    demo._prevoir_jour_si_cloture(rapport, rapport.instant_courant)

    assert len(demo._ecrivain_predictions.appels) == 1
    assert vus["date_cible"] == pd.Timestamp("2026-05-05")
    assert demo._dernier_jour_servi == pd.Timestamp("2026-05-04")


def test_le_garde_fou_se_reconstruit_depuis_sql(tmp_path, monkeypatch):
    """Apres un redemarrage du processus, la borne est relue en base.

    `_dernier_jour_servi` repart a `None` ; la table porte deja l'information,
    et c'est elle qui evite de re-servir une journee au premier STEP suivant.
    """
    from src.demo import scenario as module

    requetes: list[tuple] = []

    class Curseur:
        def execute(self, sql, params=None):
            requetes.append((sql, params))
            return self

        def fetchone(self):
            # Une prevision jour deja persistee pour le 04/05.
            return (pd.Timestamp("2026-05-04").date(),)

    class Conn:
        def cursor(self):
            return Curseur()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(module, "connexion", lambda *a, **k: Conn())

    demo, vus = scenario_pret(
        tmp_path, monkeypatch, pd.Timestamp("2026-05-04 00:00")
    )
    # On REACTIVE la vraie relecture SQL, neutralisee par l'outillage.
    monkeypatch.undo()
    monkeypatch.setattr(module, "connexion", lambda *a, **k: Conn())
    monkeypatch.setattr(
        "src.api.service_activite.watermark_batch",
        lambda flux=None, fabrique_connexion=None: pd.Timestamp("2026-05-04 00:00"),
    )
    import scripts.prevoir_jour as module_prevoir

    monkeypatch.setattr(
        module_prevoir,
        "prevoir",
        lambda source=None, date_cible=None, flux=None, **k: (
            [
                resultat(lib, strat, date_cible)
                for _p, (lib, strat) in CLASSE_2.items()
            ],
            None,
            date_cible,
        ),
    )
    demo._dernier_jour_servi = None

    rapport = RapportStep(
        instant_precedent=pd.Timestamp("2026-05-04 00:00"),
        instant_courant=pd.Timestamp("2026-05-04 00:00"),
    )
    demo._prevoir_jour_si_cloture(rapport, rapport.instant_courant)

    # Le 04/05 etant deja persiste, le dernier clôture (03/05) est deja servi.
    assert demo._ecrivain_predictions.appels == []
    assert demo._dernier_jour_servi == pd.Timestamp("2026-05-03")
    # La relecture est BORNEE : une ligne posterieure a la fenetre du scenario
    # ne doit pas pouvoir eteindre la maille jour.
    sql, params = requetes[0]
    assert "date_plage <= ?" in sql
    assert params == (pd.Timestamp("2026-05-04 00:30").normalize().date(),)


# ===========================================================================
# 5. Le flux du scenario, jamais MYWAFACASH_BATCH_FLUX
# ===========================================================================


def test_le_flux_du_scenario_prime_sur_la_variable_d_environnement(
    tmp_path, monkeypatch
):
    """Regression du piege identifie a l'audit.

    `prevoir()` laisserait sinon `flux_batch()` lire `MYWAFACASH_BATCH_FLUX`.
    `batch_agregation_etat` porte plusieurs flux aux watermarks divergents : la
    journee serait declaree clôturee sur la foi d'un flux sans rapport.
    """
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", "un_autre_flux_totalement")

    demo, vus = scenario_pret(
        tmp_path, monkeypatch, pd.Timestamp("2026-05-04 00:00")
    )
    rapport = RapportStep(
        instant_precedent=pd.Timestamp("2026-05-03 23:45"),
        instant_courant=pd.Timestamp("2026-05-04 00:00"),
    )
    demo._prevoir_jour_si_cloture(rapport, rapport.instant_courant)

    assert vus["flux_watermark"] == "flux_du_scenario"
    assert vus["flux_prevoir"] == "flux_du_scenario"


def test_prevoir_transmet_le_flux_a_historique_jour_dense(monkeypatch):
    """Le parametre `flux` de `prevoir()` est un PASSE-PLAT, et il passe."""
    import scripts.prevoir_jour as module_prevoir

    vus = {}

    def _historique(produit_ids, source=None, flux=None, **kw):
        vus["flux"] = flux
        raise RuntimeError("arret volontaire apres la lecture du flux")

    monkeypatch.setattr(module_prevoir, "historique_jour_dense", _historique)
    with pytest.raises(RuntimeError):
        module_prevoir.prevoir(source=object(), flux="flux_explicite")
    assert vus["flux"] == "flux_explicite"

    # Sans argument, le comportement du CLI est conserve : `None` laisse
    # `flux_batch()` trancher.
    with pytest.raises(RuntimeError):
        module_prevoir.prevoir(source=object())
    assert vus["flux"] is None


# ===========================================================================
# 6. Isolation : la maille jour ne peut pas defaire 15min / heure
# ===========================================================================


def test_une_erreur_jour_n_empeche_pas_les_previsions_cadencees(
    tmp_path, monkeypatch
):
    """Une defaillance de la maille jour est journalisee, jamais propagee.

    Les previsions 15min/heure sont DEJA commitees quand cette branche tourne.
    """

    def _prevoir_qui_casse(source=None, date_cible=None, flux=None, **kw):
        raise RuntimeError("panne simulee du chemin jour")

    demo, _ = scenario_pret(
        tmp_path,
        monkeypatch,
        pd.Timestamp("2026-05-04 00:00"),
        prevoir_double=_prevoir_qui_casse,
    )

    rapport = RapportStep(
        instant_precedent=pd.Timestamp("2026-05-03 23:45"),
        instant_courant=pd.Timestamp("2026-05-04 00:00"),
    )
    # Ce qu'une salve cadencee aurait deja pose dans le rapport.
    rapport.previsions["15min"] = 12
    rapport.ecrites = 12

    demo._prevoir_jour_si_cloture(rapport, rapport.instant_courant)  # ne leve pas

    assert rapport.previsions["15min"] == 12
    assert rapport.ecrites == 12
    assert "jour" not in rapport.previsions
    assert len(rapport.erreurs) == 1
    assert "maille jour" in rapport.erreurs[0]
    assert etat_du(demo).erreurs


def test_la_branche_jour_est_inerte_sans_ecrivain(tmp_path, monkeypatch):
    """`predire=False` : aucun ecrivain, donc aucune tentative jour."""
    demo, vus = scenario_pret(
        tmp_path, monkeypatch, pd.Timestamp("2026-05-04 00:00")
    )
    demo._ecrivain_predictions = None

    rapport = RapportStep(
        instant_precedent=pd.Timestamp("2026-05-03 23:45"),
        instant_courant=pd.Timestamp("2026-05-04 00:00"),
    )
    demo._prevoir_jour_si_cloture(rapport, rapport.instant_courant)

    assert "date_cible" not in vus
    assert rapport.erreurs == []


# ===========================================================================
# 7. L'ordonnanceur reste STRICTEMENT limite a 15min / heure
# ===========================================================================


def test_l_ordonnanceur_refuse_toujours_la_maille_jour():
    """La correction n'a PAS ouvert `jour` a l'ordonnanceur."""
    from src.inference.ordonnanceur import NIVEAUX_CADENCES, STRATEGIE_PAR_NIVEAU

    assert "jour" not in NIVEAUX_CADENCES
    assert "jour" not in STRATEGIE_PAR_NIVEAU
    assert set(STRATEGIE_PAR_NIVEAU) == {"15min", "heure"}
