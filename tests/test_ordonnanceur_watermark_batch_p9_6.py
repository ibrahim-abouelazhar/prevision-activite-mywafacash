"""Bornage du watermark par ce que le batch a REELLEMENT traite (etape P9-6).

Le defaut corrige
-----------------
La borne haute d'un lot est INCLUSIVE :

    MN_date_op > ancien_watermark  AND  MN_date_op <= nouveau_watermark

Une transaction posee EXACTEMENT sur la frontiere entre donc dans le lot. Avec
un watermark batch a 12:45 et une transaction a 12:45:00, le batch ecrit une
ligne dans le creneau [12:45, 13:00[ — un creneau dont il n'a traite que la
premiere seconde. `source_activite.watermark` (MAX(heure_debut) + pas) rend
alors 13:00, et l'ordonnanceur predisait [13:00, 13:15[ en SAUTANT
[12:45, 13:00[, qui n'etait jamais servi.

La correction est locale a l'ordonnanceur :

    watermark_effectif = min(watermark_donnees, watermark_batch)

Ce que ces tests ne font PAS
----------------------------
- aucun modele reentraine ;
- aucune ecriture SQL : la borne batch est INJECTEE, jamais lue en base ;
- aucun changement du contrat du batch : la borne haute reste inclusive, et
  `source_transactions` n'est pas touche.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.adaptateur_sql import COLONNES_SOURCE, PAS_PAR_NIVEAU
from src.data.referentiel_produits import charger_referentiel_produits
from src.inference.ordonnanceur import STRATEGIE_PAR_NIVEAU, Ordonnanceur
from src.inference.predictor import Predicteur
from src.inference.source_activite import SourceMemoire, watermark
from src.models.routage import charger_registre

PAS = pd.Timedelta(minutes=15)

#: Le jour du scenario reel qui avait echoue, et ses trois steps.
JOUR = pd.Timestamp("2026-05-04")
STEP_1 = JOUR + pd.Timedelta(hours=12, minutes=15)
STEP_2 = JOUR + pd.Timedelta(hours=12, minutes=30)
STEP_3 = JOUR + pd.Timedelta(hours=12, minutes=45)
SUIVANT = JOUR + pd.Timedelta(hours=13)

#: 60 jours d'historique : au-dela des 28 jours OBSERVABLES exiges par P5-D,
#: pour que les tests traversent reellement la chaine et non un refus.
DEBUT = JOUR - pd.Timedelta(days=60)


def _produits(niveau: str) -> list[str]:
    entrees = charger_registre()
    return sorted(
        e.produit
        for e in entrees.values()
        if e.strategie_code == STRATEGIE_PAR_NIVEAU[niveau] and e.est_servi
    )


def _bloc(niveau: str, fin_exclue: pd.Timestamp) -> pd.DataFrame:
    """Table SQL synthetique, un creneau par pas, de DEBUT a `fin_exclue`.

    Les comptages sont CONSTANTS : ce test verifie un instant de declenchement,
    jamais une performance. Une valeur non nulle suffit a ce que les lignes
    existent et que le watermark de donnees soit defini.
    """
    pas = PAS_PAR_NIVEAU[niveau]
    referentiel = charger_referentiel_produits()
    vers_id = dict(
        zip(referentiel["produit"].astype(str), referentiel["produit_id"].astype(int))
    )
    instants = pd.date_range(DEBUT, fin_exclue, freq=pas, inclusive="left")
    morceaux = []
    for nom in _produits(niveau):
        morceaux.append(
            pd.DataFrame(
                {
                    "date_plage": instants.normalize(),
                    "plage_horaire_id": (
                        (instants - instants.normalize()) // pas
                    ).astype("Int64")
                    + 1,
                    "heure_debut": instants,
                    "heure_fin": instants + pas,
                    "niveau_agregation": niveau,
                    "produit_id": vers_id[nom],
                    "nb_transactions": 5,
                    "date_creation": instants + pas,
                    "date_derniere_maj": instants + pas,
                }
            )
        )
    return pd.concat(morceaux, ignore_index=True)


def _monitoring(fin_exclue: pd.Timestamp) -> pd.DataFrame:
    """Monitoring aux deux mailles cadencees, jusqu'a `fin_exclue` EXCLUE."""
    table = pd.concat(
        [
            _bloc("15min", fin_exclue),
            _bloc("heure", fin_exclue.floor("h")),
        ],
        ignore_index=True,
    )
    return table[list(COLONNES_SOURCE)].reset_index(drop=True)


def _ordonnanceur(table: pd.DataFrame, batch: pd.Timestamp | None) -> Ordonnanceur:
    """Ordonnanceur sur table en memoire, avec borne batch INJECTEE.

    L'injection est ce qui permet de tester la regle sans base et sans toucher
    a la moindre donnee SQL : `batch` joue le role de
    `batch_agregation_etat.watermark_date_op`.
    """
    return Ordonnanceur(
        SourceMemoire(table),
        Predicteur(),
        lecteur_watermark_batch=lambda: batch,
    )


def _cible(table: pd.DataFrame, batch: pd.Timestamp | None, niveau: str = "15min"):
    """Instant cible retenu par l'ordonnanceur, sans declencher de prevision.

    On sonde `_sonder_watermark` plutot que `executer()` : c'est exactement la
    valeur corrigee, et cela evite de faire tourner LightGBM pour verifier une
    regle de dates.
    """
    return _ordonnanceur(table, batch)._sonder_watermark(niveau)


@pytest.fixture(scope="module")
def table_12h45() -> pd.DataFrame:
    """Monitoring ecrit jusqu'a 12:45 EXCLU : dernier creneau [12:30, 12:45[."""
    return _monitoring(STEP_3)


@pytest.fixture(scope="module")
def table_frontiere() -> pd.DataFrame:
    """LE cas du bug : une ligne existe DEJA dans [12:45, 13:00[.

    C'est ce qu'ecrit le batch quand une transaction tombe exactement a
    12:45:00 et que sa borne haute inclusive l'attrape.
    """
    return _monitoring(SUIVANT)


# ----------------------------------------------------------------------
# A — cas normal, aucune transaction sur la frontiere
# ----------------------------------------------------------------------


def test_a_cas_normal_sans_transaction_frontiere(table_12h45):
    """Donnees et batch coincident a 12:45 : le `min` est l'identite."""
    assert watermark(table_12h45, "15min") == STEP_3
    assert _cible(table_12h45, STEP_3) == STEP_3


def test_a_bis_batch_en_avance_ne_tire_jamais_vers_le_haut(table_12h45):
    """Batch a 13:00, donnees a 12:45 -> 12:45.

    Cas NOMINAL frequent : le batch a traite une periode sans transaction, qui
    n'ecrit donc aucune ligne. La borne batch depasse le dernier creneau ecrit
    et ne doit surtout pas faire predire un creneau non observe.
    """
    assert _cible(table_12h45, SUIVANT) == STEP_3


# ----------------------------------------------------------------------
# B / D — transaction exactement a la frontiere : LE defaut corrige
# ----------------------------------------------------------------------


def test_b_transaction_exactement_a_la_frontiere(table_frontiere):
    """Le watermark de DONNEES saute a 13:00 ; le batch, lui, est a 12:45."""
    assert watermark(table_frontiere, "15min") == SUIVANT
    assert _cible(table_frontiere, STEP_3) == STEP_3


def test_d_batch_12h45_donnees_13h00_donne_12h45(table_frontiere):
    """Cas D de la specification, ecrit tel quel."""
    assert _cible(table_frontiere, pd.Timestamp("2026-05-04 12:45")) == pd.Timestamp(
        "2026-05-04 12:45"
    )


def test_d_bis_le_creneau_predit_est_bien_12h45_13h00(table_frontiere):
    """La PREUVE de bout en bout : le creneau servi est [12:45, 13:00[.

    Ici on passe par `executer()` — donc par la chaine complete — parce que
    c'est le creneau REELLEMENT prevu qui est en cause, pas seulement la date
    intermediaire.
    """
    declenchement = _ordonnanceur(table_frontiere, STEP_3).executer().pour("15min")

    assert declenchement.declenche, declenchement.motif
    assert declenchement.watermark == STEP_3
    assert declenchement.instant_cible == STEP_3
    assert declenchement.fin_creneau_prevu == SUIVANT
    # Le creneau du bug ne doit PAS etre servi.
    assert declenchement.instant_cible != SUIVANT


# ----------------------------------------------------------------------
# C — creneau partiellement entame
# ----------------------------------------------------------------------


def test_c_creneau_partiellement_entame(table_frontiere):
    """Batch a 12:50 : [12:45, 13:00[ est ENTAME, pas termine.

    Le batch n'a traite que jusqu'a 12:50 ; le creneau en cours n'est pas
    complet. La borne descend au dernier debut de creneau atteint, 12:45, et
    l'ordonnanceur sert donc [12:45, 13:00[ et non [13:00, 13:15[.
    """
    entame = pd.Timestamp("2026-05-04 12:50")
    assert _cible(table_frontiere, entame) == STEP_3


def test_c_bis_un_batch_non_aligne_ne_produit_jamais_un_instant_non_aligne(
    table_frontiere,
):
    """Aucune borne intra-creneau ne peut sortir comme instant cible.

    Un instant non aligne serait refuse par le controle de fraicheur (tolerance
    ZERO) sans dire pourquoi.
    """
    for minute in (46, 50, 55, 59):
        borne = pd.Timestamp(f"2026-05-04 12:{minute}")
        cible = _cible(table_frontiere, borne)
        assert cible == STEP_3, f"borne {borne} -> {cible}"


# ----------------------------------------------------------------------
# E — donnees en retard sur le batch
# ----------------------------------------------------------------------


def test_e_donnees_12h30_batch_12h45_donne_12h30():
    """Cas E : le `min` retient la DONNEE, qui est la plus basse."""
    table = _monitoring(STEP_2)
    assert watermark(table, "15min") == STEP_2
    assert _cible(table, STEP_3) == STEP_2


# ----------------------------------------------------------------------
# F — borne batch inconnue
# ----------------------------------------------------------------------


def test_f_watermark_batch_null_ne_fabrique_rien(table_frontiere):
    """`None` = borne inconnue -> watermark de donnees, comportement d'avant."""
    assert _cible(table_frontiere, None) == watermark(table_frontiere, "15min")


def test_f_bis_source_en_memoire_n_est_pas_bornee_par_une_base_etrangere(
    table_frontiere,
):
    """Sans injection, une `SourceMemoire` ignore `batch_agregation_etat`.

    Une table fabriquee par un test n'a aucun batch derriere elle : la borne
    d'une base reelle, sur un autre flux, n'a aucune autorite sur elle. C'est
    ce qui garantit que les tests P8-3 restent deterministes.
    """
    ordonnanceur = Ordonnanceur(SourceMemoire(table_frontiere), Predicteur())
    assert ordonnanceur.lecteur_watermark_batch() is None
    assert ordonnanceur._sonder_watermark("15min") == watermark(
        table_frontiere, "15min"
    )


def test_f_ter_un_flux_inconnu_ne_bloque_pas_le_declenchement(table_frontiere):
    """Un flux absent de `batch_agregation_etat` rend `None`, pas une erreur.

    La borne batch est un GARDE-FOU, pas une dependance dure : si elle est
    illisible ou inconnue, on retombe sur le watermark de donnees seul.
    """
    from src.inference.ordonnanceur import _watermark_batch_defaut

    ordonnanceur = Ordonnanceur(
        SourceMemoire(table_frontiere),
        Predicteur(),
        lecteur_watermark_batch=lambda: _watermark_batch_defaut(
            "flux_qui_n_existe_pas_p9_6"
        ),
    )
    assert ordonnanceur.lecteur_watermark_batch() is None
    assert ordonnanceur._sonder_watermark("15min") == watermark(
        table_frontiere, "15min"
    )


# ----------------------------------------------------------------------
# G — aucun recul incorrect du watermark
# ----------------------------------------------------------------------


def test_g_le_watermark_ne_recule_jamais_le_long_des_steps():
    """Le long des trois steps, la suite des instants cibles est CROISSANTE.

    C'est la propriete que la correction pourrait casser : borner par une
    seconde source, c'est risquer de rendre une valeur plus basse qu'au tour
    precedent. Elle ne le fait pas, parce que les deux watermarks bornes sont
    eux-memes monotones.
    """
    cibles = []
    for borne in (STEP_1, STEP_2, STEP_3):
        # Donnees en avance d'un creneau a chaque step : c'est le cas du bug,
        # reproduit a chacun des trois tours.
        table = _monitoring(borne + PAS)
        cibles.append(_cible(table, borne))

    assert cibles == sorted(cibles), cibles
    assert len(set(cibles)) == len(cibles), f"instants cibles repetes : {cibles}"


def test_g_bis_le_min_ne_peut_que_retenir_jamais_avancer(table_12h45):
    """Pour toute borne batch, le resultat reste <= watermark de donnees."""
    donnees = watermark(table_12h45, "15min")
    bornes = (
        None,
        STEP_1,
        STEP_2,
        STEP_3,
        SUIVANT,
        SUIVANT + pd.Timedelta(days=1),
    )
    for borne in bornes:
        assert _cible(table_12h45, borne) <= donnees


# ----------------------------------------------------------------------
# H — le scenario reel qui avait echoue, steps 1 a 3
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "batch, creneau_attendu",
    [
        (STEP_1, (STEP_1, STEP_1 + PAS)),  # 12:15 -> [12:15, 12:30[
        (STEP_2, (STEP_2, STEP_2 + PAS)),  # 12:30 -> [12:30, 12:45[
        (STEP_3, (STEP_3, STEP_3 + PAS)),  # 12:45 -> [12:45, 13:00[
    ],
)
def test_h_les_trois_steps_de_la_demo(batch, creneau_attendu):
    """STEP 1/2/3 : chaque step sert le creneau qui commence a son watermark.

    A chaque step, la donnee DEBORDE d'un creneau (transaction sur la
    frontiere) : c'est precisement la situation qui faisait sauter un creneau.
    """
    table = _monitoring(batch + PAS)
    declenchement = _ordonnanceur(table, batch).executer().pour("15min")

    debut, fin = creneau_attendu
    assert declenchement.declenche, declenchement.motif
    assert declenchement.instant_cible == debut
    assert declenchement.fin_creneau_prevu == fin


def test_h_bis_le_creneau_13h00_n_est_pas_predit_au_step_3(table_frontiere):
    """L'assertion centrale du ticket, isolee."""
    declenchement = _ordonnanceur(table_frontiere, STEP_3).executer().pour("15min")

    assert declenchement.instant_cible != SUIVANT
    assert declenchement.instant_cible == STEP_3


def test_h_ter_les_steps_precedents_sont_inchanges():
    """Sans transaction sur la frontiere, les steps 1 et 2 rendent l'identique.

    C'est la non-regression : la correction ne devait rien changer la ou le
    watermark de donnees etait deja juste.
    """
    for borne in (STEP_1, STEP_2):
        table = _monitoring(borne)
        avant = watermark(table, "15min")
        assert avant == borne
        assert _cible(table, borne) == avant


# ----------------------------------------------------------------------
# Maille horaire : la meme regle, avec son propre pas
# ----------------------------------------------------------------------


def test_maille_heure_bornee_avec_son_propre_pas(table_frontiere):
    """A la maille heure, la borne descend au dernier debut d'HEURE atteint."""
    cible = _cible(table_frontiere, STEP_3, niveau="heure")
    assert cible == pd.Timestamp("2026-05-04 12:00")
