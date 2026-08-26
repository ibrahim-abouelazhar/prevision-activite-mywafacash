"""Bornage temporel de la lecture SQL de l'ordonnanceur (petit test P8-6A).

Ce que ces tests demontrent
---------------------------
L'ordonnanceur lisait `monitoring_activite_produits` SANS borne, puis jetait en
Python tout ce qui sortait de la fenetre utile. Le correctif fait descendre les
bornes jusqu'a SQL. Trois proprietes doivent tenir ENSEMBLE, et un test qui
n'en verifierait qu'une ne prouverait rien :

    1. la requete recoit reellement `debut` et `fin`, et le VOLUME lu chute
       (il ne suffit pas que la signature accepte les arguments) ;
    2. la donnee remise au moteur est INCHANGEE ligne pour ligne ;
    3. aucune ligne `>= instant_cible` n'entre, la causalite restant intacte.

L'instrumentation compte les lignes reellement RENDUES par le curseur, pas les
lignes demandees en intention : c'est la seule mesure qui distingue un bornage
effectif d'un bornage decoratif.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.adaptateur_sql import COLONNES_SOURCE
from src.inference.ordonnanceur import Ordonnanceur
from src.inference.predictor import Predicteur
from src.inference.source_activite import SourceMonitoringSql

from tests.test_ordonnanceur_p8_3 import FIN, _monitoring


class ConnexionInstrumentee:
    """Rejoue le SQL de `lire_monitoring` en MESURANT ce qu'il rend.

    Reproduit fidelement la semantique des trois clauses (`niveau_agregation`,
    `date_plage >=`, `date_plage <=`) et journalise, pour chaque `execute`, les
    bornes recues et le nombre de lignes rendues.
    """

    def __init__(self, table: pd.DataFrame) -> None:
        self.table = table
        self.lignes: list[tuple] = []
        self.agregat = None
        #: Un enregistrement par requete : bornes vues et volume rendu.
        self.appels: list[dict] = []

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

        # Agregation d'ancrage : `MAX(date_plage)`. Elle ne rend qu'une valeur
        # et n'est donc PAS comptee comme une lecture de lignes.
        if sql.startswith("SELECT MAX(date_plage)"):
            if "niveau_agregation = ?" in sql:
                vue = vue[vue["niveau_agregation"].astype(str) == str(restants.pop(0))]
            self.agregat = None if vue.empty else pd.Timestamp(vue["date_plage"].max())
            self.lignes = []
            self.appels.append({"agregat": True, "lignes": 0, "borne": True,
                                "debut": None, "fin": None})
            return

        trace: dict = {"debut": None, "fin": None, "borne": False, "agregat": False}
        if "niveau_agregation = ?" in sql:
            vue = vue[vue["niveau_agregation"].astype(str) == str(restants.pop(0))]
        if "date_plage >= ?" in sql:
            trace["debut"] = pd.Timestamp(restants.pop(0))
            trace["borne"] = True
            vue = vue[vue["date_plage"] >= trace["debut"]]
        if "date_plage <= ?" in sql:
            trace["fin"] = pd.Timestamp(restants.pop(0))
            vue = vue[vue["date_plage"] <= trace["fin"]]
        vue = vue.sort_values(
            ["niveau_agregation", "produit_id", "date_plage", "plage_horaire_id"]
        )
        self.lignes = [
            tuple(r) for r in vue[list(COLONNES_SOURCE)].itertuples(index=False)
        ]
        trace["lignes"] = len(self.lignes)
        self.appels.append(trace)

    def fetchone(self):
        return (self.agregat,)

    def fetchall(self):
        return self.lignes


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return _monitoring(FIN)


def _executer(table: pd.DataFrame) -> tuple:
    connexion = ConnexionInstrumentee(table)
    rapport = Ordonnanceur(
        SourceMonitoringSql(fabrique_connexion=connexion), Predicteur()
    ).executer()
    return rapport, connexion


def test_01_toute_requete_est_bornee_en_bas(table):
    """Aucune lecture ne part sans borne basse : plus de `SELECT` integral."""
    _rapport, connexion = _executer(table)

    assert connexion.appels, "aucune requete emise"
    non_bornees = [
        a for a in connexion.appels if not a["agregat"] and not a["borne"]
    ]
    assert not non_bornees, (
        f"{len(non_bornees)} requete(s) sans borne basse : la lecture "
        f"integrale de la table n'a pas disparu."
    )


def test_02_le_volume_lu_chute_franchement(table):
    """Mesure avant/apres, en LIGNES REELLEMENT RENDUES par le curseur.

    Deux mesures distinctes, parce que les deux lectures n'ont pas le meme
    levier :

    - la SONDE de watermark doit s'effondrer : elle ne couvre que quelques
      jours la ou l'ancien code rapatriait toute la maille ;
    - la lecture de SERVICE est bornee a `fenetre_jours` (120). Sur cette
      fixture, qui ne porte que 60 jours, la fenetre est plus LARGE que la
      donnee : elle selectionne donc legitimement tout, et exiger ici une
      chute serait exiger une perte de donnee. Ce qu'on verifie est que ses
      bornes sont bien transmises — le gain de volume, lui, apparait des que
      l'historique depasse la fenetre, ce que teste `test_05`.
    """
    _rapport, connexion = _executer(table)

    detail = [a for a in connexion.appels if not a["agregat"]]
    assert detail, "aucune lecture de detail"

    integral = {
        niveau: int((table["niveau_agregation"].astype(str) == niveau).sum())
        for niveau in ("15min", "heure")
    }
    plafond = max(integral.values())

    sondes = [a for a in detail if a["fin"] is None]
    assert len(sondes) == 2, "une sonde par maille cadencee est attendue"
    for sonde in sondes:
        assert sonde["lignes"] < plafond / 4, (
            f"la sonde de watermark rend {sonde['lignes']} lignes sur un "
            f"maximum integral de {plafond} : ce n'est pas une sonde."
        )

    services = [a for a in detail if a["fin"] is not None]
    assert services, "aucune lecture de service"
    for service in services:
        assert service["debut"] is not None and service["fin"] is not None, (
            "la lecture de service part sans borne : le correctif est absent."
        )


def test_05_la_fenetre_de_service_coupe_l_historique_excedentaire(table):
    """Le gain de volume de la lecture de SERVICE, rendu observable.

    On reduit `fenetre_jours` a 10 jours sur une fixture qui en porte 60 : la
    lecture de service doit alors rendre bien MOINS de lignes que la table.
    C'est la demonstration directe que `debut`/`fin` coupent en SQL et non
    apres coup en Python.
    """
    from src.inference.source_activite import SourceMonitoringSql

    connexion = ConnexionInstrumentee(table)
    Ordonnanceur(
        SourceMonitoringSql(fabrique_connexion=connexion),
        Predicteur(),
        fenetre_jours=10,
    ).executer()

    integral = int((table["niveau_agregation"].astype(str) == "15min").sum())
    services = [
        a for a in connexion.appels if not a["agregat"] and a["fin"] is not None
    ]
    assert services, "aucune lecture de service"
    plus_grosse = max(a["lignes"] for a in services)
    assert plus_grosse < integral / 4, (
        f"fenetre de 10 jours sur 60 : la lecture rend encore {plus_grosse} "
        f"lignes sur {integral}. Les bornes ne coupent pas en SQL."
    )


def test_03_aucune_ligne_future_n_est_demandee(table):
    """Causalite : la borne haute SQL ne depasse jamais le jour de la cible."""
    rapport, connexion = _executer(table)

    cibles = [d.instant_cible for d in rapport.declenchements if d.declenche]
    assert cibles, "rien n'a ete declenche : le test ne prouverait rien"
    cible_max = max(cibles)

    for appel in connexion.appels:
        if appel["fin"] is not None:
            assert appel["fin"] <= cible_max.normalize(), (
                f"borne haute {appel['fin']} au-dela du jour de la cible "
                f"{cible_max} : du futur peut entrer."
            )


def test_04_les_predictions_sont_identiques_au_bit_pres(table):
    """Parite stricte : le bornage SQL ne deplace aucune valeur.

    Reference locale : le meme ordonnanceur servi par une source EN MEMOIRE non
    bornee. Si le bornage retirait une seule ligne utile, les lags et rollings
    changeraient et cette egalite tomberait.
    """
    from src.inference.source_activite import SourceMemoire

    rapport_sql, _ = _executer(table)
    rapport_mem = Ordonnanceur(SourceMemoire(table), Predicteur()).executer()

    assert [d.instant_cible for d in rapport_sql.declenchements] == [
        d.instant_cible for d in rapport_mem.declenchements
    ]
    assert [d.watermark for d in rapport_sql.declenchements] == [
        d.watermark for d in rapport_mem.declenchements
    ]
    assert [r.en_ligne() for r in rapport_sql.resultats] == [
        r.en_ligne() for r in rapport_mem.resultats
    ]
