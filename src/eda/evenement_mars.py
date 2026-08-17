"""Analyse descriptive de l'evenement du 14-20 mars 2026 (maille 15 minutes).

Sous-etape exploratoire ajoutee a l'EDA 4c. Le but est de QUALIFIER un episode
qui pese lourd dans l'erreur du modele de reference (LightGBM Poisson), sans
rien decider a la place du metier et sans toucher au pipeline.

CONTRAINTE DE SCELLEMENT
------------------------
Le jeu de test final commence a ``modelisation.split_train_test_date``
(2026-05-18). Aucune fonction de ce module ne lit une date >= a cette borne :
``garde_fou_scellement`` le verifie explicitement et leve si la borne est
franchie. Elle est appelee sur chaque table utilisee par le notebook.

CONTRAT DE DONNEES
------------------
``nb_transactions`` est en ``Int32`` nullable : ``0`` = absence reelle,
``pd.NA`` = valeur inconnue. Les agregations de ce module utilisent
``min_count=1`` ou ``skipna`` par defaut pour ne jamais transformer un NA en
zero.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MINUTES_PAR_CRENEAU = 15

# Fenetres de l'analyse avant / pendant / apres. Ce sont des DONNEES, pas des
# constantes de calcul : elles cadrent la lecture, aucune n'est un seuil.
PERIODES = {
    "avant": ("2026-03-10", "2026-03-13"),
    "pendant": ("2026-03-14", "2026-03-20"),
    "apres": ("2026-03-21", "2026-03-24"),
}
EVENEMENT = PERIODES["pendant"]
FENETRE_LARGE = ("2026-03-10", "2026-03-24")


def borne_scellement(config: dict) -> pd.Timestamp:
    """Premier jour du jeu de test final — jamais franchi par l'EDA."""
    return pd.Timestamp(config["modelisation"]["split_train_test_date"])


def garde_fou_scellement(tableau: pd.DataFrame, config: dict, nom: str) -> pd.Timestamp:
    """Verifie qu'aucune date de ``tableau`` n'atteint le jeu de test final.

    Leve ``ValueError`` plutot que d'avertir : une fuite du test ne doit pas
    pouvoir passer inapercue dans une sortie de notebook.
    """
    borne = borne_scellement(config)
    maximum = pd.Timestamp(tableau["date"].max())
    if maximum >= borne:
        raise ValueError(
            f"Scellement rompu sur « {nom} » : date maximale {maximum:%Y-%m-%d} "
            f">= debut du test {borne:%Y-%m-%d}. Le test final ne doit jamais "
            "etre lu pendant l'EDA."
        )
    logger.info("%s : date max %s < test %s — OK", nom, maximum.date(), borne.date())
    return maximum


def _fenetre(tableau: pd.DataFrame, debut: str, fin: str) -> pd.DataFrame:
    return tableau[(tableau["date"] >= debut) & (tableau["date"] <= fin)]


def horodatage(tableau: pd.DataFrame) -> pd.Series:
    """Horodatage reel du creneau, reconstruit depuis ``date`` et ``slot``.

    Convention du projet : ``slot`` va de 1 a 96, le slot 1 couvrant
    00:00-00:15. L'axe des graphiques doit porter l'heure vraie, pas le numero
    de creneau, sinon la lecture d'un pic a 06:15 est impossible.
    """
    return tableau["date"] + pd.to_timedelta(
        (tableau["slot"] - 1) * MINUTES_PAR_CRENEAU, unit="m"
    )


def libelle_creneau(slot: int) -> str:
    """« 25 » -> « 06:00 ». Utilise pour annoter les axes et les tableaux."""
    minutes = (int(slot) - 1) * MINUTES_PAR_CRENEAU
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def serie_totale(panel: pd.DataFrame, debut: str, fin: str) -> pd.DataFrame:
    """Volume total tous produits, un point par creneau de 15 minutes.

    ``min_count=1`` : un creneau ou tous les produits sont inconnus reste
    inconnu et laisse un trou dans la courbe, il ne devient pas un zero.
    """
    fenetre = _fenetre(panel, debut, fin)
    total = (
        fenetre.groupby(["date", "slot"], observed=True)["nb_transactions"]
        .sum(min_count=1)
        .reset_index()
    )
    total["horodatage"] = horodatage(total)
    return total.sort_values("horodatage").reset_index(drop=True)


def cadrage_evenement(panel: pd.DataFrame) -> dict:
    """Chiffres de cadrage de la fenetre 14-20 mars (etape 2 de l'analyse)."""
    evenement = _fenetre(panel, *EVENEMENT)
    return {
        "lignes": len(evenement),
        "produits": int(evenement["produit"].nunique()),
        "jours": int(evenement["date"].nunique()),
        "volume_total": int(evenement["nb_transactions"].sum()),
        "creneaux_inconnus": int(evenement["nb_transactions"].isna().sum()),
    }


def volume_par_axe(panel: pd.DataFrame, axe: str) -> pd.Series:
    """Volume de l'evenement agrege sur un axe (``produit``, ``date``, ``slot``)."""
    evenement = _fenetre(panel, *EVENEMENT)
    return (
        evenement.groupby(axe, observed=True)["nb_transactions"]
        .sum(min_count=1)
        .sort_values(ascending=False)
    )


def creneaux_les_plus_charges(panel: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    """Les ``n`` creneaux (date x slot) les plus volumineux de l'evenement."""
    total = serie_totale(panel, *EVENEMENT)
    tete = total.nlargest(n, "nb_transactions").copy()
    tete["heure"] = tete["slot"].map(libelle_creneau)
    return tete[["date", "slot", "heure", "nb_transactions", "horodatage"]]


def statistiques_comparees(
    panel: pd.DataFrame, reference_debut: str, reference_fin: str
) -> pd.DataFrame:
    """Compare la distribution des volumes par creneau : reference vs evenement.

    La reference est une periode « normale » choisie par l'appelant et
    documentee dans le notebook — ce module n'en impose aucune.
    """
    blocs = {
        "reference": serie_totale(panel, reference_debut, reference_fin),
        "evenement": serie_totale(panel, *EVENEMENT),
    }
    lignes = {}
    for nom, bloc in blocs.items():
        valeurs = bloc["nb_transactions"].astype("Float64").dropna()
        lignes[nom] = {
            "nb_creneaux": len(valeurs),
            "moyenne": valeurs.mean(),
            "mediane": valeurs.median(),
            "ecart_type": valeurs.std(),
            "q90": valeurs.quantile(0.90),
            "q99": valeurs.quantile(0.99),
            "maximum": valeurs.max(),
        }
    return pd.DataFrame(lignes).T


def depassements_de_seuil(
    panel: pd.DataFrame,
    reference_debut: str,
    reference_fin: str,
    seuils: list[int],
) -> pd.DataFrame:
    """Part des creneaux au-dessus de chaque seuil, reference contre evenement.

    Les seuils sont fournis et documentes par l'appelant : aucun seuil arbitraire
    n'est cache dans le code.
    """
    blocs = {
        "reference": serie_totale(panel, reference_debut, reference_fin),
        "evenement": serie_totale(panel, *EVENEMENT),
    }
    lignes = []
    for seuil in seuils:
        ligne = {"seuil": seuil}
        for nom, bloc in blocs.items():
            valeurs = bloc["nb_transactions"].astype("Float64").dropna()
            ligne[f"{nom}_nb"] = int((valeurs > seuil).sum())
            ligne[f"{nom}_pct"] = 100 * float((valeurs > seuil).mean())
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def amplification_par_produit(
    panel: pd.DataFrame, reference_debut: str, reference_fin: str
) -> pd.DataFrame:
    """Classe les produits par amplification « evenement / reference ».

    L'amplification est calculee sur le volume MOYEN PAR JOUR, pas sur le volume
    total : les deux periodes n'ont pas la meme duree.
    """
    evenement = _fenetre(panel, *EVENEMENT)
    reference = _fenetre(panel, reference_debut, reference_fin)

    def par_jour(bloc: pd.DataFrame) -> pd.Series:
        jours = bloc["date"].nunique()
        return (
            bloc.groupby("produit", observed=True)["nb_transactions"].sum(min_count=1)
            / jours
        )

    tableau = pd.DataFrame(
        {
            "volume_jour_reference": par_jour(reference),
            "volume_jour_evenement": par_jour(evenement),
        }
    )
    tableau["volume_total_evenement"] = evenement.groupby(
        "produit", observed=True
    )["nb_transactions"].sum(min_count=1)
    tableau["max_creneau_evenement"] = evenement.groupby(
        "produit", observed=True
    )["nb_transactions"].max()
    tableau["ecart_jour"] = (
        tableau["volume_jour_evenement"] - tableau["volume_jour_reference"]
    )
    # Rapport laisse a NaN quand la reference est nulle : une division par zero
    # produirait un « infini » qui donnerait un faux classement.
    reference_positive = tableau["volume_jour_reference"].replace(0, np.nan)
    tableau["amplification"] = (
        tableau["volume_jour_evenement"] / reference_positive
    ).astype(float)
    return tableau.sort_values("ecart_jour", ascending=False)


def profil_horaire(
    panel: pd.DataFrame, debut: str, fin: str, produit: str | None = None
) -> pd.Series:
    """Volume moyen par creneau de la journee, moyenne sur les jours de la fenetre."""
    fenetre = _fenetre(panel, debut, fin)
    if produit is not None:
        fenetre = fenetre[fenetre["produit"] == produit]
    par_creneau = (
        fenetre.groupby(["date", "slot"], observed=True)["nb_transactions"]
        .sum(min_count=1)
        .reset_index()
    )
    return par_creneau.groupby("slot")["nb_transactions"].mean().astype(float)


def matrice_jour_creneau(
    panel: pd.DataFrame, debut: str, fin: str, produit: str | None = None
) -> pd.DataFrame:
    """Matrice jours x creneaux pour la heatmap (valeur = nb de transactions)."""
    fenetre = _fenetre(panel, debut, fin)
    if produit is not None:
        fenetre = fenetre[fenetre["produit"] == produit]
    return (
        fenetre.groupby(["date", "slot"], observed=True)["nb_transactions"]
        .sum(min_count=1)
        .unstack("slot")
        .astype(float)
    )


def comparaison_periodes(panel: pd.DataFrame) -> pd.DataFrame:
    """Table avant / pendant / apres sur les memes indicateurs (etape 7)."""
    lignes = {}
    for nom, (debut, fin) in PERIODES.items():
        bloc = serie_totale(panel, debut, fin)
        valeurs = bloc["nb_transactions"].astype("Float64").dropna()
        jours = bloc["date"].nunique()
        lignes[nom] = {
            "debut": debut,
            "fin": fin,
            "jours": jours,
            "volume_total": float(valeurs.sum()),
            "volume_moyen_jour": float(valeurs.sum()) / jours,
            "moyenne_creneau": valeurs.mean(),
            "mediane_creneau": valeurs.median(),
            "maximum_creneau": valeurs.max(),
        }
    return pd.DataFrame(lignes).T


def episodes_atypiques(
    panel: pd.DataFrame,
    config: dict,
    produit: str,
    slot: int,
    seuil_absolu: int,
) -> pd.DataFrame:
    """Journees ou (``produit``, ``slot``) depasse ``seuil_absolu``, hors test.

    Sert a repondre a « l'episode est-il unique ? ». Le seuil est un argument
    explicite, documente par l'appelant dans le notebook : aucune detection
    d'anomalie implicite n'est faite ici.
    """
    borne = borne_scellement(config)
    bloc = panel[
        (panel["produit"] == produit)
        & (panel["slot"] == slot)
        & (panel["date"] < borne)
    ]
    depassements = bloc[bloc["nb_transactions"] > seuil_absolu]
    return depassements[["date", "produit", "slot", "nb_transactions"]].sort_values(
        "date"
    )


def journees_les_plus_atypiques(
    panel: pd.DataFrame, config: dict, n: int = 15
) -> pd.DataFrame:
    """Classement des journees par creneau le plus charge (tous produits).

    Indicateur volontairement simple et lisible : le maximum intra-journalier du
    volume total par creneau. Une journee ne monte dans ce classement que si elle
    contient au moins un creneau exceptionnellement charge — c'est exactement la
    forme d'evenement recherchee.
    """
    borne = borne_scellement(config)
    bloc = panel[panel["date"] < borne]
    total = (
        bloc.groupby(["date", "slot"], observed=True)["nb_transactions"]
        .sum(min_count=1)
        .reset_index()
    )
    par_jour = total.groupby("date")["nb_transactions"].agg(
        max_creneau="max", total_jour="sum"
    )
    creneau_du_max = total.loc[
        total.groupby("date")["nb_transactions"].idxmax(), ["date", "slot"]
    ].set_index("date")
    par_jour["slot_du_max"] = creneau_du_max["slot"]
    par_jour["heure_du_max"] = par_jour["slot_du_max"].map(libelle_creneau)
    par_jour["part_du_max_dans_la_journee"] = (
        par_jour["max_creneau"] / par_jour["total_jour"]
    ).astype(float)
    return par_jour.nlargest(n, "max_creneau").reset_index()


def plateaux_par_produit(
    panel: pd.DataFrame,
    config: dict,
    produit: str,
    slot: int,
    facteur: float = 5.0,
    quantile_reference: float = 0.95,
) -> pd.DataFrame:
    """Cherche, pour un couple (produit, creneau), les journees en rupture nette.

    METHODE ET SEUIL — a lire avant d'interpreter le resultat.
    Une journee est retenue lorsque son volume sur ce creneau depasse
    ``facteur`` fois le quantile ``quantile_reference`` de la distribution
    historique du meme couple (produit, creneau).

    POURQUOI UN QUANTILE HAUT ET NON LA MEDIANE. Sur un creneau nocturne, la
    mediane vaut tres souvent 0 : un seuil « facteur x mediane » s'effondre alors
    a zero et retient toutes les journees ou le produit a la moindre activite.
    Le quantile 0,95 decrit le HAUT du regime ordinaire — une journee qui le
    depasse d'un facteur 5 sort de ce que le creneau a produit de plus charge en
    temps normal, ce qui est exactement la definition recherchee.

    Les deux parametres sont des arguments : ils sont choisis et justifies dans
    le notebook, pas figes ici.
    """
    borne = borne_scellement(config)
    bloc = panel[
        (panel["produit"] == produit)
        & (panel["slot"] == slot)
        & (panel["date"] < borne)
    ]
    valeurs = bloc["nb_transactions"].astype("Float64")
    reference = float(valeurs.quantile(quantile_reference))
    seuil = facteur * reference
    retenues = bloc[bloc["nb_transactions"] > seuil].copy()
    retenues["quantile_historique"] = reference
    retenues["seuil_applique"] = seuil
    return retenues[
        ["date", "produit", "slot", "nb_transactions", "quantile_historique", "seuil_applique"]
    ].sort_values("date")


def profil_de_regularite(
    panel: pd.DataFrame, config: dict, produit: str, slot: int
) -> pd.DataFrame:
    """Serie quotidienne d'un couple (produit, creneau) sur tout l'historique de dev.

    Permet de distinguer visuellement un pic isole d'un plateau installe puis
    retire, et de reperer d'eventuelles recurrences mensuelles.
    """
    borne = borne_scellement(config)
    bloc = panel[
        (panel["produit"] == produit)
        & (panel["slot"] == slot)
        & (panel["date"] < borne)
    ]
    return bloc[["date", "nb_transactions"]].sort_values("date").reset_index(drop=True)


def erreurs_evenement(predictions: pd.DataFrame) -> pd.DataFrame:
    """Restreint les predictions B0 deja calculees a la fenetre large.

    AUCUN modele n'est entraine ni rejoue : on relit un artefact existant.
    Les lignes non evaluables (cible masquee, prevision indefinie) sont retirees,
    comme dans le module de metriques du projet.
    """
    bloc = _fenetre(predictions, *FENETRE_LARGE).copy()
    for colonne in ("cible_masquee", "prevision_indefinie"):
        if colonne in bloc.columns:
            bloc = bloc[~bloc[colonne].fillna(False).astype(bool)]
    bloc["horodatage"] = horodatage(bloc)
    bloc["dans_evenement"] = (bloc["date"] >= EVENEMENT[0]) & (
        bloc["date"] <= EVENEMENT[1]
    )
    return bloc


def erreur_par_axe(erreurs: pd.DataFrame, axe: str) -> pd.DataFrame:
    """MAE et biais moyen agreges sur un axe (``date``, ``slot``, ``produit``)."""
    groupes = erreurs.groupby(axe, observed=True)
    return pd.DataFrame(
        {
            "n": groupes.size(),
            "mae": groupes["erreur_absolue"].mean(),
            "biais": groupes["erreur"].mean(),
        }
    )
