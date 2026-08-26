"""Fraicheur bloquante de l'historique avant scoring (etape P6-C).

L'audit P6 a releve un bloquant : `exiger_historique_servable` existait,
etait testee, et n'etait JAMAIS appelee par le predicteur. `grille_preparee`
jetait le rapport de preparation (`grille, _ = preparer_historique(...)`), si
bien que `retard_creneaux` n'atteignait aucun point de decision. Consequence
mesuree : un historique arrete un jour trop tot produisait une prevision de
statut « ok », donc publiable et indistinguable d'une bonne.

Ces tests verrouillent la regle metier decidee pour ce projet :

    tolerance de fraicheur = ZERO creneau.

    retard_creneaux == 0   -> autorise
    retard_creneaux  > 0   -> refus `DonneesInvalides`  (statut donnees_invalides)
    retard_creneaux  < 0   -> fuite, refus `DonneesInvalides`

et la profondeur OBSERVABLE (creneaux renseignes apres masque, pas l'etendue
`max - min`) contre le seuil contractuel de 28 jours.

Le calendrier hors couverture n'est PAS concerne : il conserve la politique A
(avertissement + prediction). La fraicheur, elle, est bloquante.

Tous les instants sont anterieurs au 2026-05-18 : le test scelle reste ferme.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.inference.exceptions import DonneesInvalides, HistoriqueInsuffisant
from src.inference.predictor import Predicteur
from src.inference.preparation import exiger_historique_servable, preparer_historique
from src.inference.types import DemandePrevision

PRODUIT = "versement propre"
INSTANT = pd.Timestamp("2026-05-01 10:15")
PAS = pd.Timedelta(minutes=15)

#: Prevision de reference validee en P5-G, AVANT la correction P6-C. Le chemin
#: nominal doit rendre exactement cette valeur : la correction ajoute un refus,
#: elle ne deplace aucune formule.
REFERENCE_P5G = 10.705375321004464


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    df = pd.read_parquet(
        "data/processed/panel_15min.parquet",
        columns=["produit", "date", "slot", "nb_transactions"],
    )
    df["slot_start"] = df["date"] + pd.to_timedelta((df["slot"] - 1) * 15, unit="m")
    return df


def _table(
    panel: pd.DataFrame,
    borne_haute: pd.Timestamp,
    *,
    debut: pd.Timestamp | None = None,
    produit: str = PRODUIT,
) -> pd.DataFrame:
    """Table agregee P5-A bornee STRICTEMENT sous `borne_haute`.

    Deplacer `borne_haute` sous `INSTANT` est exactement ce qui fabrique un
    retard de collecte : aucune ligne n'est falsifiee, la source s'arrete
    simplement plus tot.
    """
    sous = panel[panel["produit"].astype(str) == produit]
    sous = sous[sous["slot_start"] < borne_haute]
    if debut is not None:
        sous = sous[sous["slot_start"] >= debut]
    table = (
        sous[["produit", "slot_start", "nb_transactions"]]
        .rename(columns={"nb_transactions": "nbre_transaction"})
        .copy()
    )
    table["produit"] = table["produit"].astype(str)
    table["nbre_transaction"] = table["nbre_transaction"].astype("Int32")
    return table


def _predire(table: pd.DataFrame, instant: pd.Timestamp = INSTANT):
    return Predicteur(tables_agregees={"15min": table}).predire(
        DemandePrevision(produit=PRODUIT, instant=instant)
    )


# --- A. Historique nominal ----------------------------------------------------


def test_a_historique_nominal_autorise(panel):
    """A. retard = 0 -> prevision autorisee."""
    resultat = _predire(_table(panel, INSTANT))

    assert resultat.statut == "ok"
    assert resultat.prediction is not None


# --- B a D. Le retard est refuse, quelle que soit son ampleur -----------------


@pytest.mark.parametrize(
    ("libelle", "recul"),
    [
        ("B. un creneau", PAS),
        ("C. un jour", pd.Timedelta(days=1)),
        ("D. plusieurs jours", pd.Timedelta(days=3)),
    ],
)
def test_bcd_retard_refuse(panel, libelle, recul):
    """B/C/D. Tout retard strictement positif est refuse, sans prevision.

    Le cas C est celui de l'audit P6 : il rendait auparavant un « ok » assis
    sur des lags decales d'une journee entiere.
    """
    resultat = _predire(_table(panel, INSTANT - recul))

    assert resultat.statut == "donnees_invalides", libelle
    assert resultat.prediction is None
    assert "retard" in (resultat.message or "").lower()


# --- E. Fuite -----------------------------------------------------------------


def test_e_historique_en_avance_refuse(panel):
    """E. retard < 0 : l'historique atteint `t` ou au-dela -> refus.

    Lire la cible pour la prevoir n'est pas un historique frais, c'est une
    fuite. Elle est refusee au meme titre qu'un retard.
    """
    table = _table(panel, INSTANT + 2 * PAS)
    assert table["slot_start"].max() >= INSTANT

    resultat = _predire(table)

    assert resultat.statut == "donnees_invalides"
    assert resultat.prediction is None


def test_e_bis_fuite_refusee_par_exiger_historique_servable(panel):
    """E bis. La regle est portee par la fonction, pas seulement par le predicteur."""
    table = _table(panel, INSTANT + 2 * PAS)
    _, rapport = preparer_historique(table, "15min", instant_prevu=INSTANT)

    assert rapport.historique.produits[PRODUIT].retard_creneaux < 0
    with pytest.raises(DonneesInvalides):
        exiger_historique_servable(rapport, PRODUIT)


# --- F et G. Profondeur OBSERVABLE, pas etendue -------------------------------


def test_f_quarante_jours_mais_profondeur_observable_insuffisante(panel):
    """F. 40 jours d'ETENDUE, moins de 28 jours OBSERVABLES -> refus.

    L'historique est frais (il va bien jusqu'a `t - 1 pas`) et son etendue
    `max - min` depasse le seuil. Ce qui manque, c'est la MATIERE.

    Le creux se fabrique en posant des `pd.NA`, et non en RETIRANT des lignes :
    une ligne absente de la source est completee a zero par P5-B, et un zero est
    une observation — la plus frequente de toutes. Seul un `pd.NA` (valeur
    declaree non fiable, ou inconnue de la source) retire de la matiere. C'est
    exactement ce que produit le masque d'anomalies en exploitation.
    """
    table = _table(panel, INSTANT, debut=INSTANT - pd.Timedelta(days=40))
    etendue = table["slot_start"].max() - table["slot_start"].min()
    assert etendue >= pd.Timedelta(days=39)

    # On evide le coeur de la fenetre en conservant les deux bords : l'etendue
    # ne bouge pas, la quantite de creneaux renseignes s'effondre.
    coeur = (table["slot_start"] >= INSTANT - pd.Timedelta(days=38)) & (
        table["slot_start"] < INSTANT - pd.Timedelta(days=3)
    )
    creuse = table.copy()
    creuse.loc[coeur, "nbre_transaction"] = pd.NA

    _, rapport = preparer_historique(creuse, "15min", instant_prevu=INSTANT)
    assert rapport.historique.produits[PRODUIT].retard_creneaux == 0
    assert rapport.profondeur_observable[PRODUIT] < 28

    with pytest.raises(HistoriqueInsuffisant):
        exiger_historique_servable(rapport, PRODUIT)

    resultat = _predire(creuse)
    assert resultat.statut == "historique_insuffisant"
    assert resultat.prediction is None


def test_g_profondeur_observable_suffisante_acceptee(panel):
    """G. Profondeur observable >= 28 jours et fraicheur nominale -> accepte."""
    table = _table(panel, INSTANT, debut=INSTANT - pd.Timedelta(days=40))
    _, rapport = preparer_historique(table, "15min", instant_prevu=INSTANT)

    assert rapport.profondeur_observable[PRODUIT] >= 28
    exiger_historique_servable(rapport, PRODUIT)  # ne leve pas

    assert _predire(table).statut == "ok"


def test_g_bis_le_seuil_reste_28_jours_et_non_90(panel):
    """G bis. 90 jours est une RECOMMANDATION de chargement, pas le seuil.

    Un historique de 40 jours observables doit etre servi : substituer 90 au
    seuil contractuel refuserait des produits parfaitement servables.
    """
    table = _table(panel, INSTANT, debut=INSTANT - pd.Timedelta(days=40))
    _, rapport = preparer_historique(table, "15min", instant_prevu=INSTANT)

    assert 28 <= rapport.profondeur_observable[PRODUIT] < 90
    exiger_historique_servable(rapport, PRODUIT)


# --- H. LightGBM n'est pas appele ---------------------------------------------


def test_h_un_historique_en_retard_n_appelle_pas_lightgbm(panel, monkeypatch):
    """H. Aucun scoring apres refus : le booster n'est jamais sollicite.

    L'espion est pose sur `Booster.predict` lui-meme, et non sur une methode du
    predicteur : c'est la derniere porte avant qu'une erreur ne devienne un
    nombre.
    """
    import lightgbm as lgb

    appels: list[int] = []
    original = lgb.Booster.predict

    def espion(self, *args, **kwargs):
        appels.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(lgb.Booster, "predict", espion)

    # Contre-epreuve : le chemin nominal, lui, appelle bien le booster.
    assert _predire(_table(panel, INSTANT)).statut == "ok"
    assert appels, "l'espion ne capte rien : le test H ne prouverait rien"

    appels.clear()
    resultat = _predire(_table(panel, INSTANT - pd.Timedelta(days=1)))

    assert resultat.statut == "donnees_invalides"
    assert appels == [], "LightGBM a ete appele malgre un historique en retard"


# --- I. Jamais « ok » sur un historique en retard -----------------------------


@pytest.mark.parametrize(
    "recul",
    [PAS, 2 * PAS, pd.Timedelta(hours=1), pd.Timedelta(days=1), pd.Timedelta(days=7)],
)
def test_i_statut_jamais_ok_en_retard(panel, recul):
    """I. Sur toute l'echelle de retard, le statut n'est jamais `ok`."""
    resultat = _predire(_table(panel, INSTANT - recul))

    assert resultat.statut != "ok"
    assert not resultat.est_servi
    assert resultat.prediction is None
    assert (resultat.message or "").strip()


# --- J. Non-regression : la valeur nominale est inchangee ---------------------


def test_j_prediction_nominale_identique_a_p5g(panel):
    """J. Non-regression stricte sur le cas de reference de P5-G.

    `versement propre`, 2026-05-01 10:15, horizon 1. La correction P6-C ajoute
    un refus en amont ; elle ne touche ni les features ni le modele, donc la
    valeur doit etre identique au BIT pres.
    """
    resultat = _predire(_table(panel, INSTANT))

    assert resultat.statut == "ok"
    assert resultat.prediction == REFERENCE_P5G


def test_j_bis_les_47_features_sont_inchangees(panel):
    """J bis. Le vecteur presente au modele est identique, en noms et en valeurs."""
    from src.config_loader import load_config
    from src.inference.features_inference import construire_features
    from src.inference.modeles import charger_modele

    predicteur = Predicteur(tables_agregees={"15min": _table(panel, INSTANT)})
    grille = predicteur.grille_preparee("15min", INSTANT)
    modele = charger_modele("lgbm_15min")

    vecteur, _ = construire_features(
        grille, PRODUIT, INSTANT, "15min", modele, load_config("config/config.yaml")
    )

    assert list(vecteur.columns) == list(modele.features)
    assert len(modele.features) == 47
    assert float(modele.booster.predict(vecteur)[0]) == REFERENCE_P5G


# --- Le controle est bien branche dans le chemin de production ----------------


def test_le_predicteur_expose_le_rapport_de_preparation(panel):
    """Le rapport n'est plus jete : c'est la cause racine du bloquant P6."""
    predicteur = Predicteur(tables_agregees={"15min": _table(panel, INSTANT)})
    rapport = predicteur.rapport_prepare("15min", INSTANT)

    assert rapport.historique.produits[PRODUIT].retard_creneaux == 0
    assert PRODUIT in rapport.profondeur_observable


def test_la_politique_calendrier_reste_un_avertissement(panel):
    """Le calendrier hors couverture conserve la decision A : pas de blocage.

    Garde-fou de perimetre : la correction P6-C rend bloquante la FRAICHEUR et
    elle seule. Un instant nominal doit continuer a sortir en `ok` meme si le
    calendrier emet des avertissements.
    """
    resultat = _predire(_table(panel, INSTANT))
    assert resultat.statut == "ok"
