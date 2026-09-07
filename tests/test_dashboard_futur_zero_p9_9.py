"""P9-9 : le creneau FUTUR vaut zero, et l'axe porte des DATES.

Deux changements de PRESENTATION, et un seul fichier de tests pour les deux
parce qu'ils partagent le meme axe et la meme source de verite : la reponse de
`/api/creneau`.

1. UN CRENEAU FUTUR VAUT `0`, PAS `null`
----------------------------------------
Un creneau qui n'a pas encore commence ne peut contenir aucune transaction :
son zero se deduit du calendrier, sans rien lire en base. La courbe du reel se
prolonge donc a plat jusqu'au bout de la journee au lieu de disparaitre au
watermark.

Le point delicat, et tout l'objet de la moitie des tests ci-dessous, est que ce
zero ne doit PAS deborder sur les trois autres facons de n'avoir pas de valeur :

    creneau EN COURS          debut deja parcouru par le watermark et aucune
                              ligne -> `0` PARTIEL, mesure sur la part lue
    creneau clos NON traite   le batch n'a rien dit -> `null`
    batch EN RETARD           la periode a eu lieu, son contenu est inconnu

La derniere est la plus subtile : `disponibilite()` compare au WATERMARK, qui
est une borne de traitement et non une horloge. « Au-dela du watermark » ne
signifie donc pas « pas encore arrive ». `est_futur_calendaire` tranche en
n'affirmant le futur que sur la journee que le watermark occupe — la seule ou
sa progression est celle du scenario.

2. L'AXE PORTE LES DATES, PLUS `S-8`..`S-1`
-------------------------------------------
Les etiquettes deviennent `JJ/MM`, derivees des dates que l'API a REELLEMENT
lues. Les tests verifient cette derivation plutot qu'un format : une etiquette
juste par accident sur une fixture ne prouverait rien.
"""

from __future__ import annotations

import datetime as dt

import pytest

from src.api.service_activite import (
    construire_creneau,
    dates_historiques,
    est_futur_calendaire,
)
from tests.double_lecture_api import (
    BaseDouble,
    ligne_prevision,
    ligne_reel,
)

LUNDI = dt.date(2026, 5, 4)

P_15MIN = 10
P_HEURE = 43
P_JOUR = 28

FLUX = "flux_test"


@pytest.fixture(autouse=True)
def _flux_de_test(monkeypatch):
    """Le flux lu par l'API vient de l'environnement, jamais d'un defaut code.

    Sans ce reglage, `flux_batch()` rendrait le flux de demonstration reel et
    les doubles de base ci-dessous ne porteraient aucun watermark a ses yeux.
    """
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", FLUX)


def etat(watermark, flux=FLUX):
    """Une ligne de `batch_agregation_etat`, telle que le double la sert.

    La colonne porte son nom de base — `watermark_date_op` — et non un alias :
    le double reproduit le schema, et une cle mal nommee rendrait un flux sans
    watermark, ce qui fait lever `CreneauIndisponible` bien avant toute
    assertion utile.
    """
    return {"flux": flux, "watermark_date_op": watermark, "maj_le": watermark}


def _base(watermark, reel=None, previsions=None):
    return BaseDouble(
        reel=reel or [],
        previsions=previsions or [],
        profils=[],
        etat_batch=[etat(watermark)],
    )


# ---------------------------------------------------------------------------
# CAS A - creneau FUTUR : le reel vaut 0 et la courbe reste continue
# ---------------------------------------------------------------------------


def test_A01_un_creneau_futur_du_jour_courant_vaut_zero():
    """Watermark a 08:05, creneau demande a 20:00 : il n'a pas commence."""
    reponse = construire_creneau(
        P_15MIN, date=LUNDI, plage_horaire_id=81,  # [20:00, 20:15[
        fabrique_connexion=_base(dt.datetime(2026, 5, 4, 8, 5)).fabrique(),
    )
    assert reponse["creneau"]["statut"] == "futur"
    assert reponse["reel_courant"] == 0
    # Un zero d'anticipation n'est pas un comptage en cours.
    assert reponse["reel_partiel"] is False


def test_A02_la_serie_de_la_journee_n_a_aucune_coupure_apres_la_cible():
    """La continuite de la courbe, verifiee sur la serie elle-meme.

    C'est le test qui porte l'exigence d'affichage : entre le premier creneau
    futur et la fin de la journee, il ne doit rester AUCUN `null` - un seul
    suffirait a rompre le trace, `spanGaps` etant a `false` cote Chart.js.
    """
    serie = construire_creneau(
        P_15MIN, date=LUNDI,
        fabrique_connexion=_base(dt.datetime(2026, 5, 4, 8, 5)).fabrique(),
    )["journee"]["reel_courant"]

    # [08:00, 08:15[ contient 08:05 : c'est le creneau EN COURS, index 32.
    # Son debut est deja parcouru et aucune ligne n'est ecrite -> zero
    # PARTIEL. Tout ce qui suit est futur, donc zero et sans trou.
    assert serie[32] == 0
    queue = serie[33:]
    assert queue, "la journee doit avoir des creneaux apres la cible"
    assert None not in queue
    assert all(v == 0 for v in queue)


def test_A03_le_point_zero_est_reellement_present_dans_la_serie():
    """Un zero explicite, distinct d'une serie tronquee.

    La longueur n'est jamais raccourcie : la grille reste complete, et les
    creneaux futurs y sont des VALEURS, pas des absences. Une implementation
    qui couperait la liste apres le watermark echouerait ici.
    """
    reponse = construire_creneau(
        P_15MIN, date=LUNDI,
        fabrique_connexion=_base(dt.datetime(2026, 5, 4, 8, 5)).fabrique(),
    )
    serie = reponse["journee"]["reel_courant"]
    assert len(serie) == 96
    assert serie.count(0) > 0
    assert serie[95] == 0  # le tout dernier creneau de la journee


def test_A04_aucune_ligne_ecrite_en_avance_n_est_servie_sur_un_futur():
    """Le zero du futur est deduit, jamais lu - meme si une ligne existe.

    Une ligne ecrite sur un creneau que le watermark n'a pas atteint (ecriture
    en avance, horloge desynchronisee) ne doit pas fuir dans la reponse. Le
    controle anti-fuite de P9-5 reste donc entier : seule la valeur servie a la
    place change, de `null` a `0`.
    """
    base = _base(
        dt.datetime(2026, 5, 4, 8, 5),
        reel=[ligne_reel(P_15MIN, LUNDI, 81, 999)],
    )
    reponse = construire_creneau(
        P_15MIN, date=LUNDI, plage_horaire_id=81,
        fabrique_connexion=base.fabrique(),
    )
    assert reponse["reel_courant"] == 0
    assert reponse["reel_courant"] != 999
    assert 999 not in reponse["journee"]["reel_courant"]


# ---------------------------------------------------------------------------
# CAS B - creneau COURANT / en cours : DISTINCT du futur, et non plus `null`
#         (debut deja parcouru sans ligne ecrite -> `0` PARTIEL)
# ---------------------------------------------------------------------------


def test_B01_le_creneau_en_cours_garde_son_comptage_partiel():
    """Une ligne ecrite sur le creneau en cours est servie et marquee partielle."""
    base = _base(
        dt.datetime(2026, 5, 4, 8, 5),
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 412)],
    )
    reponse = construire_creneau(
        P_15MIN, date=LUNDI, fabrique_connexion=base.fabrique()
    )
    assert reponse["creneau"]["statut"] == "en_cours"
    assert reponse["reel_courant"] == 412
    assert reponse["reel_partiel"] is True


def test_B02_le_creneau_en_cours_sans_ligne_vaut_zero_partiel():
    """En cours et sans ligne : zero MESURE sur la part deja lue.

    Le watermark a 08:05 a parcouru cinq minutes du creneau [08:00, 08:15[
    sans qu'aucune ligne ne soit ecrite. La table etant sparse, cette absence
    EST la mesure « rien pour l'instant ». Le drapeau partiel dit que le
    comptage a venir montera encore : rien n'est efface.
    """
    reponse = construire_creneau(
        P_15MIN, date=LUNDI,
        fabrique_connexion=_base(dt.datetime(2026, 5, 4, 8, 5)).fabrique(),
    )
    assert reponse["creneau"]["statut"] == "en_cours"
    assert reponse["reel_courant"] == 0
    assert reponse["reel_partiel"] is True


def test_B03_la_prediction_du_creneau_courant_reste_affichee():
    """La prediction est LUE et servie, independamment du reel."""
    base = _base(
        dt.datetime(2026, 5, 4, 8, 5),
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 412)],
        previsions=[ligne_prevision(P_15MIN, LUNDI, 33, 611.84)],
    )
    reponse = construire_creneau(
        P_15MIN, date=LUNDI, fabrique_connexion=base.fabrique()
    )
    assert reponse["prediction"]["value"] == 611.84
    assert reponse["prediction"]["statut"] == "ok"
    assert reponse["reel_courant"] == 412
    assert reponse["reel_partiel"] is True


# ---------------------------------------------------------------------------
# CAS C - creneau PASSE : les reels historiques sont inchanges
# ---------------------------------------------------------------------------


def test_C01_un_creneau_passe_et_traite_garde_sa_valeur():
    base = _base(
        dt.datetime(2026, 5, 4, 8, 5),
        reel=[ligne_reel(P_15MIN, LUNDI, 20, 644)],  # [04:45, 05:00[
    )
    reponse = construire_creneau(
        P_15MIN, date=LUNDI, plage_horaire_id=20,
        fabrique_connexion=base.fabrique(),
    )
    assert reponse["creneau"]["statut"] == "close"
    assert reponse["reel_courant"] == 644
    assert reponse["reel_partiel"] is False


def test_C02_un_zero_mesure_reste_un_zero_mesure():
    """Passe, traite, aucune ligne : le batch a couvert et n'a rien vu.

    Ce zero-la existait AVANT P9-9 et n'a pas la meme origine que celui du
    futur : il est mesure, l'autre est deduit. Les deux coexistent sur le meme
    axe sans se confondre.
    """
    reponse = construire_creneau(
        P_15MIN, date=LUNDI, plage_horaire_id=20,
        fabrique_connexion=_base(dt.datetime(2026, 5, 4, 8, 5)).fabrique(),
    )
    assert reponse["reel_courant"] == 0
    assert reponse["reel_partiel"] is False


def test_C03_les_huit_reels_historiques_sont_inchanges():
    dates = dates_historiques(LUNDI)
    base = _base(
        dt.datetime(2026, 5, 4, 8, 5),
        reel=[
            ligne_reel(P_15MIN, jour, 33, 100 + rang)
            for rang, jour in enumerate(dates)
        ],
    )
    historique = construire_creneau(
        P_15MIN, date=LUNDI, fabrique_connexion=base.fabrique()
    )["historique"]
    assert [h["reel"] for h in historique] == [100 + r for r in range(8)]


# ---------------------------------------------------------------------------
# CAS D - absence de donnee pour une AUTRE raison : jamais de zero invente
# ---------------------------------------------------------------------------


def test_D01_un_batch_en_retard_ne_produit_aucun_zero():
    """La distinction centrale de P9-9, prise par son cote dangereux.

    Watermark quatre mois en arriere, journee demandee bien apres : « au-dela
    du watermark » ne veut pas dire « pas encore arrive ». Confondre les deux
    ferait afficher `0` partout pendant une panne de batch, ce qui la
    masquerait au lieu de la signaler.
    """
    journee = construire_creneau(
        P_15MIN, date=LUNDI,
        fabrique_connexion=_base(dt.datetime(2026, 1, 1, 0, 0)).fabrique(),
    )["journee"]
    assert all(v is None for v in journee["reel_courant"])
    assert 0 not in journee["reel_courant"]


def test_D02_une_prediction_absente_ne_devient_pas_un_reel_zero():
    """`prediction = None` et `reel` sont deux grandeurs independantes.

    Aucune des deux ne se substitue a l'autre : un creneau passe sans
    prevision garde son reel, et sa prediction reste `null`.
    """
    base = _base(
        dt.datetime(2026, 5, 4, 8, 5),
        reel=[ligne_reel(P_15MIN, LUNDI, 20, 644)],
        previsions=[],
    )
    reponse = construire_creneau(
        P_15MIN, date=LUNDI, plage_horaire_id=20,
        fabrique_connexion=base.fabrique(),
    )
    assert reponse["prediction"]["value"] is None
    assert reponse["reel_courant"] == 644


def test_D03_un_futur_sans_prediction_garde_zero_en_reel_et_null_en_prediction():
    """Les deux cles ne se contaminent pas, meme sur un creneau futur."""
    reponse = construire_creneau(
        P_15MIN, date=LUNDI, plage_horaire_id=81,
        fabrique_connexion=_base(dt.datetime(2026, 5, 4, 8, 5)).fabrique(),
    )
    assert reponse["reel_courant"] == 0
    assert reponse["prediction"]["value"] is None


def test_D04_est_futur_calendaire_est_faux_hors_de_la_journee_du_watermark():
    """La regle, isolee de tout le reste de la chaine."""
    wm = dt.datetime(2026, 5, 4, 8, 5)
    # Meme journee, creneau posterieur -> futur.
    assert est_futur_calendaire(
        dt.datetime(2026, 5, 4, 20, 0), dt.datetime(2026, 5, 4, 20, 15),
        LUNDI, "15min", wm,
    )
    # Meme journee, creneau anterieur -> passe.
    assert not est_futur_calendaire(
        dt.datetime(2026, 5, 4, 4, 45), dt.datetime(2026, 5, 4, 5, 0),
        LUNDI, "15min", wm,
    )
    # Journee POSTERIEURE : indistinguable d'un retard de batch -> prudence.
    demain = LUNDI + dt.timedelta(days=1)
    assert not est_futur_calendaire(
        dt.datetime(2026, 5, 5, 20, 0), dt.datetime(2026, 5, 5, 20, 15),
        demain, "15min", wm,
    )
    # Journee anterieure -> passe.
    hier = LUNDI - dt.timedelta(days=1)
    assert not est_futur_calendaire(
        dt.datetime(2026, 5, 3, 20, 0), dt.datetime(2026, 5, 3, 20, 15),
        hier, "15min", wm,
    )


# ---------------------------------------------------------------------------
# CAS E - les trois mailles
# ---------------------------------------------------------------------------


def test_E01_maille_15min_futur_vaut_zero():
    reponse = construire_creneau(
        P_15MIN, date=LUNDI, plage_horaire_id=81,
        fabrique_connexion=_base(dt.datetime(2026, 5, 4, 8, 5)).fabrique(),
    )
    assert reponse["niveau_agregation"] == "15min"
    assert reponse["creneau"]["statut"] == "futur"
    assert reponse["reel_courant"] == 0


def test_E02_maille_heure_futur_vaut_zero():
    """La regle ne depend pas de la maille : seules les bornes changent."""
    reponse = construire_creneau(
        P_HEURE, date=LUNDI, plage_horaire_id=21,  # [20:00, 21:00[
        fabrique_connexion=_base(dt.datetime(2026, 5, 4, 8, 30)).fabrique(),
    )
    assert reponse["niveau_agregation"] == "heure"
    assert reponse["creneau"]["statut"] == "futur"
    assert reponse["reel_courant"] == 0
    assert reponse["reel_partiel"] is False


def test_E03_maille_heure_la_serie_reste_continue():
    serie = construire_creneau(
        P_HEURE, date=LUNDI,
        fabrique_connexion=_base(dt.datetime(2026, 5, 4, 8, 30)).fabrique(),
    )["journee"]["reel_courant"]
    assert len(serie) == 24
    # [08:00, 09:00[ contient 08:30 : en cours, debut deja parcouru, aucune
    # ligne -> zero PARTIEL (index 8). La serie est continue de bout en bout.
    assert serie[8] == 0
    assert all(v == 0 for v in serie[9:])


def test_E04_maille_jour_un_jour_en_cours_reste_null():
    """A la maille jour, la journee EST le creneau.

    Le watermark est place a minuit du 04/05 : la journee [00:00, 00:00+1j[
    contient cet instant, elle est donc EN COURS et non futur - son reel reste
    `null`. Le zero du futur ne s'y applique pas, et c'est correct : la journee
    a commence.
    """
    reponse = construire_creneau(
        P_JOUR, date=LUNDI,
        fabrique_connexion=_base(dt.datetime(2026, 5, 4, 0, 0)).fabrique(),
    )
    assert reponse["niveau_agregation"] == "jour"
    assert reponse["creneau"]["plage_horaire_id"] is None
    assert reponse["creneau"]["statut"] == "en_cours"
    assert reponse["reel_courant"] is None


def test_E05_maille_jour_la_serie_a_un_seul_point():
    """La grille du jour ne porte qu'un point, et il n'est pas fabrique."""
    reponse = construire_creneau(
        P_JOUR, date=LUNDI,
        fabrique_connexion=_base(dt.datetime(2026, 5, 4, 0, 0)).fabrique(),
    )
    assert len(reponse["journee"]["reel_courant"]) == 1
    assert len(reponse["grille"]) == 1


# ---------------------------------------------------------------------------
# CAS F - les etiquettes de l'axe portent les DATES
# ---------------------------------------------------------------------------


def test_F01_les_labels_sont_des_dates_pas_des_rangs():
    historique = construire_creneau(
        P_15MIN, date=LUNDI,
        fabrique_connexion=_base(dt.datetime(2026, 5, 4, 8, 5)).fabrique(),
    )["historique"]
    assert len(historique) == 8
    assert not any(h["label"].startswith("S-") for h in historique)


def test_F02_chaque_label_est_derive_de_la_date_de_SON_entree():
    """La derivation, pas le format.

    Verifier seulement « ca ressemble a une date » laisserait passer un decalage
    d'une semaine ou une date fabriquee ailleurs. L'assertion lie chaque
    etiquette a la cle `date` de la MEME entree, celle qui a servi a lire la
    base.
    """
    historique = construire_creneau(
        P_15MIN, date=LUNDI,
        fabrique_connexion=_base(dt.datetime(2026, 5, 4, 8, 5)).fabrique(),
    )["historique"]
    for point in historique:
        jour = dt.date.fromisoformat(point["date"])
        assert point["label"] == jour.strftime("%d/%m")


def test_F03_les_huit_dates_et_leur_ordre_sont_inchanges():
    """Ni le nombre, ni l'ordre chronologique, ni les dates elles-memes."""
    reponse = construire_creneau(
        P_15MIN, date=LUNDI,
        fabrique_connexion=_base(dt.datetime(2026, 5, 4, 8, 5)).fabrique(),
    )
    dates = [dt.date.fromisoformat(h["date"]) for h in reponse["historique"]]
    assert dates == dates_historiques(LUNDI)
    assert dates == sorted(dates)          # du plus ancien au plus recent
    assert all(j < LUNDI for j in dates)   # aucune fuite future


def test_F04_les_labels_suivent_la_date_selectionnee():
    """« pour n'importe quelle date selectionnee » : les labels suivent.

    Deux dates cibles distinctes doivent produire deux jeux d'etiquettes
    distincts. Des labels identiques signaleraient un axe fige - precisement le
    defaut des rangs `S-k`, qui restaient `S-8`..`S-1` quelle que soit la date.

    La comparaison se fait sur une fenetre entierement DISJOINTE (huit semaines
    d'ecart) plutot que sur la semaine precedente : deux fenetres glissantes
    voisines partagent sept de leurs huit dates, et cette intersection est
    parfaitement normale. La tester comme un defaut ferait echouer un code
    correct.
    """
    base = _base(dt.datetime(2026, 5, 4, 8, 5))
    labels_lundi = [
        h["label"] for h in construire_creneau(
            P_15MIN, date=LUNDI, fabrique_connexion=base.fabrique()
        )["historique"]
    ]
    # Huit semaines en arriere : les deux fenetres ne se recouvrent plus.
    autre = LUNDI - dt.timedelta(weeks=8)
    labels_autre = [
        h["label"] for h in construire_creneau(
            P_15MIN, date=autre, fabrique_connexion=base.fabrique()
        )["historique"]
    ]
    assert labels_lundi != labels_autre
    assert set(labels_lundi).isdisjoint(labels_autre)

    # Et le decalage d'UNE semaine glisse bien d'un cran, sans figer l'axe :
    # sept dates sur huit sont communes, la premiere et la derniere different.
    voisine = [
        h["label"] for h in construire_creneau(
            P_15MIN, date=LUNDI - dt.timedelta(weeks=1),
            fabrique_connexion=base.fabrique(),
        )["historique"]
    ]
    assert voisine[1:] == labels_lundi[:-1]


def test_F05_la_cle_date_reste_au_format_iso():
    """`label` est un texte d'affichage ; `date` reste la valeur exploitable."""
    reponse = construire_creneau(
        P_15MIN, date=LUNDI,
        fabrique_connexion=_base(dt.datetime(2026, 5, 4, 8, 5)).fabrique(),
    )
    for point in reponse["historique"]:
        assert dt.date.fromisoformat(point["date"])  # ne leve pas
    assert reponse["date_plage"] == LUNDI.isoformat()


def test_F06_la_vue_journee_porte_les_memes_labels_que_la_vue_creneau():
    """Les deux vues datent la meme occurrence de la meme facon."""
    reponse = construire_creneau(
        P_15MIN, date=LUNDI,
        fabrique_connexion=_base(dt.datetime(2026, 5, 4, 8, 5)).fabrique(),
    )
    assert (
        [h["label"] for h in reponse["historique"]]
        == [h["label"] for h in reponse["journee"]["historique"]]
    )
