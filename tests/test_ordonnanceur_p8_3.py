"""Ordonnanceur monitoring -> moteur de prediction (etape P8-3).

Ce que ces tests demontrent
---------------------------
Le point central de P8-3 n'est pas qu'une prevision sorte — P8-2 l'avait deja
etabli — mais que la DECISION de prevoir soit prise au bon moment :

    batch toutes les X minutes   !=   prevision toutes les X minutes

La prevision se declenche quand une nouvelle MAILLE devient predictible, ce que
le watermark de `monitoring_activite_produits` dit, et que l'horloge systeme ne
dit pas.

La fixture porte 60 jours de donnees a la maille 15 min et a la maille heure,
soit bien au-dela des 28 jours OBSERVABLES exiges par P5-D : les tests
traversent donc reellement historique -> features -> LightGBM, au lieu de se
contenter de constater un statut `historique_insuffisant`.

Aucun modele n'est reentraine, aucun artefact n'est reecrit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.adaptateur_sql import COLONNES_SOURCE, PAS_PAR_NIVEAU
from src.data.referentiel_produits import charger_referentiel_produits
from src.inference.ordonnanceur import (
    STRATEGIE_PAR_NIVEAU,
    JournalMailles,
    Ordonnanceur,
)
from src.inference.predictor import Predicteur
from src.inference.source_activite import SourceMemoire, watermark
from src.models.routage import charger_registre

#: 60 jours : la profondeur OBSERVABLE minimale est de 28 jours, et elle se
#: compte en jours reellement observes, pas en etendue calendaire. La marge
#: garantit que le refus eventuel ne vienne pas de la fixture.
JOURS = 60
DEBUT = pd.Timestamp("2025-03-03")  # un lundi
#: Instant ou la fixture s'arrete de produire des observations. Le dernier
#: creneau 15 min observe est [09:45, 10:00[, le dernier creneau horaire
#: [09:00, 10:00[ : les deux mailles ont donc le MEME watermark, 10:00, ce qui
#: rend le test des cadences independantes non trivial.
FIN = DEBUT + pd.Timedelta(days=JOURS - 1, hours=10)


def _produits(niveau: str) -> list[str]:
    entrees = charger_registre()
    return sorted(
        e.produit
        for e in entrees.values()
        if e.strategie_code == STRATEGIE_PAR_NIVEAU[niveau] and e.est_servi
    )


def _bloc(produits: list[str], niveau: str, fin: pd.Timestamp) -> pd.DataFrame:
    """Table SQL synthetique, un creneau par pas, de DEBUT a `fin` EXCLU.

    Les comptages sont tires d'une loi de Poisson de graine fixe : ils sont
    reproductibles et n'ont AUCUNE valeur metier. Ce test verifie un
    declenchement, jamais une performance.
    """
    pas = PAS_PAR_NIVEAU[niveau]
    alea = np.random.default_rng(20260823)
    referentiel = charger_referentiel_produits()
    vers_id = dict(
        zip(referentiel["produit"].astype(str), referentiel["produit_id"].astype(int))
    )

    instants = pd.date_range(DEBUT, fin, freq=pas, inclusive="left")
    morceaux = []
    for nom in produits:
        heure = instants.hour
        intensite = np.where((heure >= 8) & (heure < 20), 8.0, 0.5)
        if niveau == "heure":
            intensite = intensite * 4
        valeurs = alea.poisson(intensite)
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
                    "nb_transactions": valeurs,
                    "date_creation": instants + pas,
                    "date_derniere_maj": instants + pas,
                }
            )
        )
    return pd.concat(morceaux, ignore_index=True)


def _monitoring(fin: pd.Timestamp) -> pd.DataFrame:
    """Table de monitoring complete : les deux mailles cadencees, tous produits."""
    table = pd.concat(
        [
            _bloc(_produits("15min"), "15min", fin),
            _bloc(_produits("heure"), "heure", fin.floor("h")),
        ],
        ignore_index=True,
    )
    return table[list(COLONNES_SOURCE)].reset_index(drop=True)


@pytest.fixture(scope="module")
def table_complete() -> pd.DataFrame:
    return _monitoring(FIN)


def _ordonnanceur(table: pd.DataFrame) -> tuple[Ordonnanceur, SourceMemoire]:
    source = SourceMemoire(table)
    return Ordonnanceur(source, Predicteur()), source


# ----------------------------------------------------------------------
# 1 / 2 / 3 — non-declenchement, declenchement, idempotence
# ----------------------------------------------------------------------


def test_1_batch_sans_nouveau_creneau_ne_declenche_rien(table_complete):
    """Le batch tourne, la donnee ne bouge pas : AUCUNE nouvelle prevision.

    C'est la demonstration que « batch toutes les X minutes » n'est pas
    « prevision toutes les X minutes ».
    """
    ordonnanceur, _ = _ordonnanceur(table_complete)

    premier = ordonnanceur.executer()
    assert premier.a_declenche

    # Cinq passages supplementaires du batch, sans nouvelle donnee.
    for _ in range(5):
        rapport = ordonnanceur.executer()
        assert not rapport.a_declenche
        assert rapport.resultats == ()
        for declenchement in rapport.declenchements:
            assert "deja servie" in declenchement.motif


def test_2_nouveau_creneau_declenche_exactement_une_salve(table_complete):
    """Un creneau complet de plus : une salve, et une seule."""
    tronquee = table_complete[
        table_complete["heure_debut"] < FIN - pd.Timedelta(minutes=15)
    ].copy()
    source = SourceMemoire(tronquee)
    ordonnanceur = Ordonnanceur(source, Predicteur())

    ordonnanceur.executer()  # premiere salve, sur le watermark tronque
    assert not ordonnanceur.executer().a_declenche

    # Le batch ecrit le creneau suivant : la table de la source est remplacee
    # en place, exactement comme la vraie table gagne des lignes.
    source.table = table_complete
    rapport = ordonnanceur.executer()

    assert rapport.a_declenche
    quinze = rapport.pour("15min")
    assert quinze.declenche
    assert quinze.instant_cible == FIN
    # ... et une seule salve : le passage suivant ne redeclenche pas.
    assert not ordonnanceur.executer().a_declenche


def test_3_idempotence_deux_appels_une_seule_salve(table_complete):
    """Deux appels sans nouvelle donnee : previsions, puis rien."""
    ordonnanceur, _ = _ordonnanceur(table_complete)

    premier = ordonnanceur.executer()
    second = ordonnanceur.executer()

    assert len(premier.resultats) > 0
    assert second.resultats == ()
    assert not second.a_declenche


def test_3_bis_journal_est_injectable_et_inspectable(table_complete):
    """L'idempotence repose sur un objet, pas sur un etat global fragile.

    Un journal neuf REDECLENCHE la meme maille : la memoire est bien portee par
    le journal, et par rien d'autre.
    """
    journal = JournalMailles()
    source = SourceMemoire(table_complete)
    Ordonnanceur(source, Predicteur(), journal=journal).executer()

    assert journal.deja_servie("15min", FIN)
    assert journal.dernier_servi("15min") == FIN

    autre = Ordonnanceur(source, Predicteur(), journal=JournalMailles())
    assert autre.executer().a_declenche


# ----------------------------------------------------------------------
# 4 / 5 — semantique des deux mailles
# ----------------------------------------------------------------------


def test_4_maille_15min_watermark_cible_et_creneau(table_complete):
    """watermark = 10:00 -> cible = 10:00 -> prevision [10:00, 10:15[."""
    ordonnanceur, source = _ordonnanceur(table_complete)
    lu = source.lire(niveau="15min")

    assert watermark(lu, "15min") == FIN

    declenchement = ordonnanceur.executer().pour("15min")
    assert declenchement.watermark == FIN
    assert declenchement.instant_cible == FIN
    assert declenchement.fin_creneau_prevu == FIN + pd.Timedelta(minutes=15)


def test_5_maille_heure_watermark_cible_et_creneau(table_complete):
    """watermark = 10:00 -> cible = 10:00 -> prevision [10:00, 11:00[."""
    ordonnanceur, source = _ordonnanceur(table_complete)
    lu = source.lire(niveau="heure")

    assert watermark(lu, "heure") == FIN.floor("h")

    declenchement = ordonnanceur.executer().pour("heure")
    assert declenchement.watermark == FIN.floor("h")
    assert declenchement.instant_cible == FIN.floor("h")
    assert declenchement.fin_creneau_prevu == FIN.floor("h") + pd.Timedelta(hours=1)


def test_6_cadences_independantes_sur_une_heure(table_complete):
    """Sur une heure pleine : 4 declenchements a 15 min, 1 a l'heure.

    C'est la propriete qui interdit de confondre les deux cadences. La table
    est allongee creneau par creneau, comme le batch le ferait.
    """
    depart = FIN - pd.Timedelta(hours=1)
    debut_table = table_complete[table_complete["heure_debut"] < depart].copy()
    source = SourceMemoire(debut_table)
    ordonnanceur = Ordonnanceur(source, Predicteur())
    ordonnanceur.executer()  # salve initiale sur le watermark de depart

    salves = {"15min": 0, "heure": 0}
    # Le batch progresse par pas de 15 minutes pendant une heure.
    for k in range(1, 5):
        instant = depart + k * pd.Timedelta(minutes=15)
        source.table = table_complete[table_complete["heure_debut"] < instant].copy()
        rapport = ordonnanceur.executer()
        for niveau in salves:
            if rapport.pour(niveau).declenche:
                salves[niveau] += 1

    assert salves["15min"] == 4
    assert salves["heure"] == 1


# ----------------------------------------------------------------------
# 7 — perimetre
# ----------------------------------------------------------------------


def test_7_hors_perimetre_ne_genere_aucune_demande(table_complete):
    """Les 25 produits hors perimetre ne produisent ni demande ni modele.

    On verifie les deux faces : aucun libelle hors perimetre parmi les
    resultats, et aucun modele charge POUR eux — le chargement des artefacts
    etant paresseux, un produit sans demande ne peut en declencher aucun.
    """
    entrees = charger_registre()
    hors = {e.produit for e in entrees.values() if e.statut == "hors_perimetre"}
    jour = {e.produit for e in entrees.values() if e.maille == "jour"}
    assert len(hors) == 25  # garde-fou sur le registre lui-meme

    ordonnanceur, _ = _ordonnanceur(table_complete)
    rapport = ordonnanceur.executer()

    servis = {r.produit for r in rapport.resultats}
    assert not (servis & hors)
    # Les 3 produits 'jour' de Classe 2 ne passent pas non plus par le chemin ML.
    assert not (servis & jour)
    assert servis == set(_produits("15min")) | set(_produits("heure"))


def test_7_bis_aucun_modele_charge_sans_produit_a_servir():
    """Un ordonnanceur sans donnee ne lit AUCUN artefact LightGBM."""
    vide = pd.DataFrame({c: pd.Series(dtype="object") for c in COLONNES_SOURCE})
    predicteur = Predicteur()
    rapport = Ordonnanceur(SourceMemoire(vide), predicteur).executer()

    assert not rapport.a_declenche
    assert predicteur.modeles_charges() == {}


# ----------------------------------------------------------------------
# 8 / 9 — garde-fous P5 / P6
# ----------------------------------------------------------------------


def test_8_watermark_en_retard_ne_fabrique_aucune_valeur():
    """Un historique trop court sort en STATUT, jamais en valeur inventee.

    La fixture ne porte que 3 jours : la profondeur observable de 28 jours
    n'est pas atteinte. La salve a bien lieu (le watermark a avance) mais tous
    les produits sont refuses, et aucun ne recoit de prevision.
    """
    court = _monitoring(DEBUT + pd.Timedelta(days=3))
    rapport = Ordonnanceur(SourceMemoire(court), Predicteur()).executer()

    assert rapport.a_declenche
    resultats = rapport.resultats
    assert len(resultats) == 18  # 13 + 5
    assert all(r.statut == "historique_insuffisant" for r in resultats), {
        r.statut for r in resultats
    }
    # Aucune valeur fabriquee, pas meme un zero.
    assert all(r.prediction is None for r in resultats)
    # Chaque refus est motive.
    assert all(r.message for r in resultats)
    assert rapport.refus_par_motif() == {"historique_insuffisant": 18}


def test_9_anti_leakage_aucune_donnee_au_dela_de_la_cible(table_complete, monkeypatch):
    """Rien a `slot_start >= instant_cible` n'atteint le moteur.

    On intercepte la table effectivement posee sur le predicteur : c'est le
    dernier point ou l'ordonnanceur peut encore laisser passer une observation
    du futur.
    """
    ordonnanceur, _ = _ordonnanceur(table_complete)
    vues: dict[str, pd.DataFrame] = {}

    predire_lot = ordonnanceur.predicteur.predire_lot

    def espion(demandes, features=None):
        demandes = list(demandes)
        cible = demandes[0].instant
        for niveau, table in ordonnanceur.predicteur._tables.items():
            vues[niveau] = table[table["slot_start"] >= cible]
        return predire_lot(demandes, features)

    monkeypatch.setattr(ordonnanceur.predicteur, "predire_lot", espion)
    ordonnanceur.executer()

    assert vues, "l'espion n'a jamais ete appele"
    for niveau, depassement in vues.items():
        assert depassement.empty, f"{niveau} : {len(depassement)} creneau(x) du futur"


# ----------------------------------------------------------------------
# 10 — parite des sources
# ----------------------------------------------------------------------


class _ConnexionFausse:
    """Base double : sert la table de la fixture, avec la semantique SQL reelle.

    Elle rejoue le `SELECT ... WHERE ... ORDER BY` de `lire_monitoring` sur un
    DataFrame. Le but n'est pas de tester ODBC — c'est le role du script de
    validation contre la vraie base — mais de verifier que `SourceMonitoringSql`
    ne fait bien qu'ENVELOPPER la lecture, sans deformer ce qu'elle rend.
    """

    def __init__(self, table: pd.DataFrame) -> None:
        self.table = table
        self.lignes: list[tuple] = []
        #: Reponse de la seule agregation emise, `MAX(date_plage)`.
        self.agregat: pd.Timestamp | None = None

    def __call__(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return self

    def execute(self, sql: str, params: tuple) -> None:
        vue = self.table
        restants = list(params)
        # Ancrage de la sonde de watermark : `MAX(date_plage)`. Rejoue ici pour
        # que la fausse connexion reste un calque FIDELE de `lire_monitoring`,
        # qui emet cette agregation avant toute lecture de detail.
        if sql.startswith("SELECT MAX(date_plage)"):
            if "niveau_agregation = ?" in sql:
                vue = vue[vue["niveau_agregation"].astype(str) == str(restants.pop(0))]
            self.agregat = None if vue.empty else pd.Timestamp(vue["date_plage"].max())
            self.lignes = []
            return
        if "niveau_agregation = ?" in sql:
            vue = vue[vue["niveau_agregation"].astype(str) == str(restants.pop(0))]
        if "date_plage >= ?" in sql:
            vue = vue[vue["date_plage"] >= pd.Timestamp(restants.pop(0))]
        if "date_plage <= ?" in sql:
            vue = vue[vue["date_plage"] <= pd.Timestamp(restants.pop(0))]
        vue = vue.sort_values(
            ["niveau_agregation", "produit_id", "date_plage", "plage_horaire_id"]
        )
        self.lignes = [tuple(r) for r in vue[list(COLONNES_SOURCE)].itertuples(index=False)]

    def fetchone(self):
        return (self.agregat,)

    def fetchall(self):
        return self.lignes


def test_10_parite_source_memoire_et_source_sql(table_complete):
    """Memes donnees, deux implementations : meme resultat de bout en bout."""
    from src.inference.source_activite import SourceMonitoringSql

    en_memoire = Ordonnanceur(SourceMemoire(table_complete), Predicteur()).executer()
    en_sql = Ordonnanceur(
        SourceMonitoringSql(fabrique_connexion=_ConnexionFausse(table_complete)),
        Predicteur(),
    ).executer()

    assert [d.instant_cible for d in en_memoire.declenchements] == [
        d.instant_cible for d in en_sql.declenchements
    ]
    assert [d.watermark for d in en_memoire.declenchements] == [
        d.watermark for d in en_sql.declenchements
    ]

    lignes_memoire = [r.en_ligne() for r in en_memoire.resultats]
    lignes_sql = [r.en_ligne() for r in en_sql.resultats]
    assert lignes_memoire == lignes_sql


# ----------------------------------------------------------------------
# 11 — la chaine entiere, jusqu'a une valeur reelle
# ----------------------------------------------------------------------


def test_11_prediction_reelle_sur_les_deux_mailles(table_complete):
    """Au moins un produit 15 min et un produit heure traversent tout.

    source -> adaptateur -> historique -> features -> predictor -> LightGBM
    -> ResultatPrevision, avec une valeur FINIE.
    """
    ordonnanceur, _ = _ordonnanceur(table_complete)
    rapport = ordonnanceur.executer()

    for niveau in ("15min", "heure"):
        declenchement = rapport.pour(niveau)
        assert declenchement.declenche, declenchement.motif
        servis = declenchement.servis
        assert servis, {r.statut: r.message for r in declenchement.resultats}

        for resultat in servis:
            assert resultat.statut == "ok"
            assert resultat.prediction is not None
            assert np.isfinite(resultat.prediction)
            assert resultat.prediction >= 0
            assert resultat.maille == niveau
            assert resultat.strategie_code == STRATEGIE_PAR_NIVEAU[niveau]
            assert resultat.instant == declenchement.instant_cible


def test_11_bis_le_predicteur_est_reutilise_entre_les_salves(table_complete):
    """Les artefacts sont charges une fois, pas une fois par salve ni par produit."""
    depart = FIN - pd.Timedelta(minutes=30)
    source = SourceMemoire(table_complete[table_complete["heure_debut"] < depart].copy())
    predicteur = Predicteur()
    ordonnanceur = Ordonnanceur(source, predicteur)

    ordonnanceur.executer()
    modeles = predicteur.modeles_charges()
    assert set(modeles) == {"lgbm_15min", "lgbm_heure"}

    source.table = table_complete
    ordonnanceur.executer()

    # Identite, pas seulement egalite : aucun artefact n'a ete relu.
    apres = predicteur.modeles_charges()
    assert all(apres[code] is modeles[code] for code in modeles)
