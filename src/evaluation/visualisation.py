"""Figures de lecture des resultats d'evaluation (etape 6a et suivantes).

Meme contrat que ``src/eda/graphiques.py`` : chaque fonction recoit des donnees
**deja preparees** plus la configuration, enregistre sa figure via
:func:`src.eda.graphiques.enregistrer` et renvoie son chemin. Aucun chemin,
aucun seuil, aucun produit n'est en dur.

Ce module contient les traces, **pas les calculs** : les metriques viennent de
``src.evaluation.metrics``, les tableaux de synthese de
``src.models.run_baselines``. Une moyenne recalculee ici divergerait
silencieusement de celle du rapport le jour ou l'une des deux evoluerait.

CONVERSION DE TYPE
------------------
``reel`` est en ``Int32`` nullable, que matplotlib refuse. La conversion en
flottant est faite au moment du trace par
:func:`src.eda.graphiques._en_float` : les ``pd.NA`` deviennent des ``np.nan``,
que matplotlib laisse en trou dans la courbe. C'est exactement la representation
voulue d'une valeur inconnue — surtout pas un zero.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eda.graphiques import JOURS_SEMAINE, _en_float, enregistrer

logger = logging.getLogger(__name__)

# Une couleur par baseline, stable d'une figure a l'autre : le lecteur ne doit
# pas avoir a relire la legende a chaque figure.
COULEURS_BASELINE = {
    "zero": "#adb5bd",
    "persistance": "#457b9d",
    "naif_saisonnier": "#e9c46a",
    "moyenne_mobile_4s": "#e76f51",
    "lissage_exponentiel": "#2a9d8f",
    # Le modele partage le meme espace de noms que les baselines : ses
    # predictions ont exactement le meme schema, et se superposent donc sans
    # adaptation aux figures de la session 6a.
    "lightgbm_6b": "#c1121f",
}
COULEUR_REEL = "#1d3557"

LIBELLES_BASELINE = {
    "zero": "prédicteur zéro",
    "persistance": "persistance",
    "naif_saisonnier": "naïf saisonnier",
    "moyenne_mobile_4s": "moyenne mobile 4 sem. (métier)",
    "lissage_exponentiel": "lissage exponentiel",
    "lightgbm_6b": "modèle LightGBM (6b)",
}


def _libelle(nom: str) -> str:
    """Libelle lisible d'une baseline, avec repli sur son nom technique."""
    return LIBELLES_BASELINE.get(nom, nom)


# --- 3. Quelle baseline gagne, et ou -----------------------------------------


def tracer_baselines_gagnantes(
    compte: pd.DataFrame, config: dict, nom_fichier: str = "06a_baselines_gagnantes"
) -> Path:
    """Barres empilees : combien de produits chaque baseline domine, par maille.

    Lecture attendue : si la **persistance** ou le lissage exponentiel dominent a
    15 minutes, l'autocorrelation immediate est le signal dominant a l'horizon
    t+1 — et la vraie difficulte sera de la battre, pas de battre la moyenne
    mobile. Si la **moyenne mobile** domine, la structure hebdomadaire prime et
    les variables calendaires seront decisives.

    Parameters
    ----------
    compte : pandas.DataFrame
        Colonnes ``maille``, ``baseline``, ``produits``.
    """
    table = compte.pivot(index="maille", columns="baseline", values="produits").fillna(0)
    fig, axe = plt.subplots(figsize=(9, 4))

    bas = np.zeros(len(table))
    for nom, couleur in COULEURS_BASELINE.items():
        if nom not in table.columns:
            continue
        hauteurs = table[nom].to_numpy(dtype="float64")
        axe.barh(table.index, hauteurs, left=bas, color=couleur,
                 label=_libelle(nom), height=0.55)
        for position, (depart, hauteur) in enumerate(zip(bas, hauteurs, strict=True)):
            if hauteur > 0:
                axe.text(depart + hauteur / 2, position, f"{int(hauteur)}",
                         ha="center", va="center", fontsize=8, color="white", weight="bold")
        bas += hauteurs

    axe.set_xlabel("nombre de produits (évalués à leur maille)")
    axe.set_title("Baseline la plus difficile à battre, par maille", fontsize=11)
    axe.legend(fontsize=8, frameon=False, ncols=3, loc="lower right")
    axe.grid(axis="y", visible=False)
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


# --- 4. Stabilite entre plis --------------------------------------------------


def tracer_stabilite_plis(
    detail: pd.DataFrame,
    produits: list[str],
    config: dict,
    baseline: str | None = None,
    nom_fichier: str = "06a_stabilite_plis",
) -> Path:
    """Metrique principale pli par pli, pour quelques produits representatifs.

    Une degradation reguliere du pli 1 au pli 4 signale une **derive
    temporelle** : le passe ancien cesse d'etre representatif, ce qui plaiderait
    pour la fenetre d'entrainement glissante plutot qu'extensible.

    Une simple dispersion sans tendance signale au contraire un produit
    intrinsequement volatil, dont le chiffre de test sera peu fiable.
    """
    baseline = baseline or config["metriques"]["baseline_de_reference"]
    bloc = detail[(detail["baseline"] == baseline) & (detail["produit"].isin(produits))]

    fig, axe = plt.subplots(figsize=(9, 4.5))
    for produit in produits:
        serie = bloc[bloc["produit"] == produit].sort_values("pli")
        if serie.empty:
            continue
        axe.plot(serie["pli"], serie["valeur_principale"], marker="o", lw=1.4,
                 label=f"{produit[:34]} ({serie['maille'].iloc[0]})")

    axe.set_xticks(sorted(bloc["pli"].unique()))
    axe.set_xlabel("pli de validation (1 = le plus ancien)")
    axe.set_ylabel("métrique principale")
    axe.set_title(
        f"Stabilité entre plis — {_libelle(baseline)}\n"
        "une pente régulière signale une dérive, une dispersion un produit volatil",
        fontsize=10,
    )
    axe.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


# --- 5. La vue metier ---------------------------------------------------------


def tracer_vue_metier(
    predictions: pd.DataFrame,
    produit: str,
    config: dict,
    creneau: int | None = None,
    baselines: list[str] | None = None,
    nom_fichier: str | None = None,
) -> Path:
    """Reproduction du tableau de bord interne, semaine apres semaine.

    L'outil de pilotage Wafacash affiche, pour un produit et une plage horaire
    donnes, les transactions reellement observees et une moyenne mobile sur
    quatre semaines. Cette figure reprend cette vue sur la periode de validation.

    **Trois courbes et non deux.** La moyenne mobile seule laisserait croire que
    l'enjeu du projet est de la battre. A 15 minutes elle affiche un MAE de 39,2
    sur ``retrait`` la ou la persistance fait 7,0 : la barre honnete est ailleurs,
    et la figure doit le montrer.

    **Produit modelise au jour.** Il n'a pas de creneau — la restitution est
    journaliere (decision D-003, ``docs/decisions.md``). La fonction bascule
    alors sur la serie journaliere et le titre porte la mention. L'ecart avec
    l'outil interne est assume et rendu visible : c'est une consequence directe
    de la decision d'architecture, pas un defaut de la figure.

    Parameters
    ----------
    creneau : int, optional
        Creneau fixe a afficher. ``None`` a la maille jour, ou lorsque la colonne
        est absente.
    baselines : list of str, optional
        Baselines a superposer. Defaut : la reference metier seule — l'appelant
        y ajoute la meilleure baseline du produit.

    Notes
    -----
    Signature volontairement parametrable : elle resservira telle quelle a
    l'etape 6b pour superposer la prevision du modele.
    """
    baselines = baselines or [config["metriques"]["baseline_de_reference"]]
    bloc = predictions[predictions["produit"] == produit]
    if bloc.empty:
        raise ValueError(f"Aucune prediction pour le produit {produit!r}.")

    maille = str(bloc["maille"].iloc[0])
    a_un_creneau = creneau is not None and "creneau" in bloc.columns
    if a_un_creneau:
        bloc = bloc[bloc["creneau"] == creneau]
        sous_titre = f"créneau {creneau} fixe — maille {maille}"
    else:
        sous_titre = (
            f"maille {maille} — restitution journalière, aucun créneau à afficher (D-003)"
        )

    fig, axe = plt.subplots(figsize=(13, 4.2))

    reel = bloc[bloc["baseline"] == baselines[0]].sort_values("date")
    axe.plot(reel["date"], _en_float(reel["reel"]), color=COULEUR_REEL, lw=1.6,
             marker="o", ms=3, label="réel observé")

    for nom in baselines:
        serie = bloc[bloc["baseline"] == nom].sort_values("date")
        if serie.empty:
            continue
        axe.plot(serie["date"], serie["prevu"].astype("float64"),
                 color=COULEURS_BASELINE.get(nom, "#6c757d"), lw=1.3, ls="--",
                 label=_libelle(nom))

    axe.set_ylabel("transactions")
    axe.set_title(f"Vue métier — {produit}\n{sous_titre}", fontsize=11)
    axe.legend(fontsize=8, frameon=False, ncols=3)
    fig.autofmt_xdate()
    fig.tight_layout()

    nom_fichier = nom_fichier or f"06a_vue_metier_{_ardoise(produit)}"
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_journee_type_baselines(
    predictions: pd.DataFrame,
    produits: list[str],
    config: dict,
    nom_fichier: str = "06a_journee_type_baselines",
) -> Path:
    """Profil moyen par creneau sur la validation : reel contre baselines.

    Complementaire de la vue metier : celle-ci montre la dynamique hebdomadaire,
    celle-la montre **ou dans la journee** les baselines se trompent.

    Les produits sans creneau sont ignores — la notion n'existe pas a la maille
    jour, et une journee type y serait un point unique.
    """
    avec_creneau = [
        p for p in produits
        if not predictions.loc[predictions["produit"] == p, "creneau"].isna().all()
    ]
    if not avec_creneau:
        raise ValueError("Aucun produit ne porte de créneau : journée type sans objet.")

    fig, axes = plt.subplots(
        len(avec_creneau), 1, figsize=(11, 3.2 * len(avec_creneau)), squeeze=False
    )

    for position, produit in enumerate(avec_creneau):
        axe = axes[position][0]
        bloc = predictions[predictions["produit"] == produit]
        maille = str(bloc["maille"].iloc[0])

        reference = bloc[bloc["baseline"] == bloc["baseline"].iloc[0]]
        profil_reel = reference.groupby("creneau", observed=True)["reel"].mean()
        axe.plot(profil_reel.index, _en_float(profil_reel), color=COULEUR_REEL, lw=1.8,
                 label="réel observé")

        for nom, couleur in COULEURS_BASELINE.items():
            serie = bloc[bloc["baseline"] == nom]
            if serie.empty:
                continue
            profil = serie.groupby("creneau", observed=True)["prevu"].mean()
            axe.plot(profil.index, profil.to_numpy(dtype="float64"), lw=1.1, ls="--",
                     color=couleur, label=_libelle(nom))

        axe.set_title(f"{produit[:52]} — maille {maille}", fontsize=9)
        axe.set_ylabel("transactions")
        if position == 0:
            axe.legend(fontsize=7, frameon=False, ncols=3)

    axes[-1][0].set_xlabel("créneau dans la journée")
    fig.suptitle(
        "Journée type sur la validation — où dans la journée les baselines se trompent",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


# --- 6. Distribution des performances -----------------------------------------


def tracer_distribution_performances(
    barre: pd.DataFrame,
    config: dict,
    nom_fichier: str = "06a_distribution_performances",
) -> Path:
    """Boites a moustaches de la metrique principale, par maille.

    Une boite etalee signale une famille de produits heterogene : le chiffre
    agrege de cette maille recouvrira des situations sans rapport entre elles.
    Les valeurs extremes sont annotees — ce sont elles qui tirent les moyennes.
    """
    mailles = sorted(barre["maille"].unique())
    donnees, etiquettes = [], []
    for maille in mailles:
        valeurs = barre.loc[barre["maille"] == maille, "principale_a_battre"].dropna()
        if valeurs.empty:
            continue
        donnees.append(valeurs.to_numpy(dtype="float64"))
        etiquettes.append(f"{maille}\n({len(valeurs)} produits)")

    fig, axe = plt.subplots(figsize=(8, 4.5))
    boites = axe.boxplot(donnees, tick_labels=etiquettes, patch_artist=True, widths=0.5)
    for boite in boites["boxes"]:
        boite.set(facecolor="#2a9d8f", alpha=0.35)

    # Nommer les valeurs extremes : une boite ne dit pas QUI est aberrant.
    for position, maille in enumerate(mailles, start=1):
        bloc = barre[(barre["maille"] == maille) & barre["principale_a_battre"].notna()]
        if bloc.empty:
            continue
        for _, ligne in bloc.nlargest(2, "principale_a_battre").iterrows():
            axe.annotate(
                ligne["produit"][:26], (position, ligne["principale_a_battre"]),
                textcoords="offset points", xytext=(9, 0), fontsize=6.5, color="#e76f51",
            )

    axe.axhline(1.0, color="#e63946", ls=":", lw=1)
    axe.set_ylabel("métrique principale de la meilleure baseline")
    axe.set_title(
        "Distribution des performances — MASE ou déviance selon le produit\n"
        "la ligne à 1 est la barre du naïf saisonnier (MASE seulement)",
        fontsize=10,
    )
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


# --- 7. Diagnostics -----------------------------------------------------------


def tracer_carte_erreur(
    ventilation: pd.DataFrame,
    config: dict,
    titre: str = "",
    nom_fichier: str = "06a_carte_erreur",
) -> Path:
    """Carte de chaleur de l'erreur par creneau x jour de semaine.

    **C'est la figure qui indique ou le modele peut gagner.** Les zones de forte
    erreur sont les moments que la reference metier ne sait pas anticiper —
    typiquement les ruptures de pente et les jours calendaires particuliers.

    Parameters
    ----------
    ventilation : pandas.DataFrame
        Sortie de ``metrics.ventiler(df, colonne, ["jour_semaine", "creneau"])``.
    """
    table = ventilation.pivot(index="jour_semaine", columns="creneau", values="mae")
    fig, axe = plt.subplots(figsize=(13, 3.6))

    image = axe.imshow(table.to_numpy(dtype="float64"), aspect="auto", cmap="magma_r",
                       origin="lower", interpolation="nearest")
    axe.set_yticks(range(len(table.index)))
    axe.set_yticklabels([JOURS_SEMAINE[int(j)] for j in table.index])
    axe.set_xlabel("créneau dans la journée")
    axe.set_title(titre or "Erreur absolue moyenne par créneau × jour de semaine", fontsize=11)
    axe.grid(visible=False)
    fig.colorbar(image, ax=axe, label="MAE")
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_biais_par_produit(
    stabilite: pd.DataFrame,
    config: dict,
    baseline: str | None = None,
    nom_fichier: str = "06a_biais_produits",
) -> Path:
    """Biais signe de la reference metier, trie.

    Les produits systematiquement **sous-estimes** (biais negatif) sont ceux ou
    l'apport du modele sera le plus visible : la moyenne mobile est centree deux
    semaines et demie dans le passe, et un produit en croissance lui echappe.

    Le biais n'est jamais absolu : un biais nul peut recouvrir de grosses erreurs
    qui se compensent, il ne se lit donc pas seul.
    """
    baseline = baseline or config["metriques"]["baseline_de_reference"]
    bloc = stabilite[
        (stabilite["baseline"] == baseline)
        & (stabilite["maille"] == stabilite["maille_du_produit"])
        & stabilite["biais_moyen"].notna()
    ].sort_values("biais_moyen")

    fig, axe = plt.subplots(figsize=(8, max(4, 0.22 * len(bloc))))
    couleurs = ["#457b9d" if v < 0 else "#e76f51" for v in bloc["biais_moyen"]]
    etiquettes = [f"{p[:38]} ({m})" for p, m in zip(bloc["produit"], bloc["maille"], strict=True)]
    axe.barh(etiquettes, bloc["biais_moyen"].to_numpy(dtype="float64"), color=couleurs,
             height=0.7)

    axe.axvline(0, color="#212529", lw=0.8)
    axe.set_xlabel("biais signé (négatif = sous-estimation)")
    axe.set_title(f"Biais de la référence métier — {_libelle(baseline)}", fontsize=11)
    axe.tick_params(axis="y", labelsize=6.5)
    axe.grid(axis="y", visible=False)
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


# --- 8. Produits a regime tarifaire -------------------------------------------


def tracer_regimes_tarifaires(
    volumes: pd.DataFrame,
    tarification: pd.DataFrame,
    config: dict,
    nom_fichier: str = "06a_regimes_tarifaires",
) -> Path:
    """Volume journalier des produits a frais, avec la bascule en repere.

    Rend visible ce qu'aucune metrique agregee ne montre : l'effondrement n'est
    ni une naissance ni une extinction mais un **retour des frais** (D-013), et
    c'est une rampe et non une marche — les clients ne reagissent pas tous
    instantanement.

    Parameters
    ----------
    volumes : pandas.DataFrame
        Colonnes ``produit``, ``date``, ``nb_transactions``.
    tarification : pandas.DataFrame
        Sortie de ``calendar_features.charger_tarification()``.
    """
    produits = sorted(volumes["produit"].unique())
    fig, axes = plt.subplots(
        len(produits), 1, figsize=(12, 2.3 * len(produits)), sharex=True, squeeze=False
    )

    for position, produit in enumerate(produits):
        axe = axes[position][0]
        serie = volumes[volumes["produit"] == produit].sort_values("date")
        axe.plot(serie["date"], _en_float(serie["nb_transactions"]), lw=1.0, color="#264653")
        axe.fill_between(serie["date"], 0, _en_float(serie["nb_transactions"]),
                         color="#264653", alpha=0.15, linewidth=0)

        bascules = tarification[
            (tarification["produit"] == produit)
            & (tarification["regime_tarifaire"] == "frais_normaux")
        ]
        for _, regime in bascules.iterrows():
            axe.axvline(regime["date_debut"], color="#e63946", ls="--", lw=1.2)
            axe.annotate(
                f" retour des frais\n {regime['date_debut'].date()}",
                (regime["date_debut"], axe.get_ylim()[1]),
                fontsize=6.5, color="#e63946", va="top",
            )

        axe.set_title(produit[:60], fontsize=9)
        axe.set_ylabel("transactions/j", fontsize=8)

    fig.suptitle(
        "Produits à régime tarifaire — la bascule est une rampe, pas une marche (D-013)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


# --- Etape 6b : gains et residus ----------------------------------------------


def tracer_distribution_gains(
    confrontation: pd.DataFrame, config: dict, nom_fichier: str = "06b_distribution_gains"
) -> Path:
    """Gain du modele sur la persistance et sur la moyenne mobile, par maille.

    Les **deux** gains sont traces cote a cote. Publier le seul gain sur la
    moyenne mobile serait trompeur : la session 6a a montre qu'elle est deja
    largement depassee a 15 minutes, et un gain spectaculaire sur elle ne
    demontrerait rien.
    """
    mailles = sorted(confrontation["maille"].unique())
    fig, axes = plt.subplots(1, len(mailles), figsize=(4.2 * len(mailles), 4.5),
                             squeeze=False, sharey=True)

    for position, maille in enumerate(mailles):
        axe = axes[0][position]
        bloc = confrontation[confrontation["maille"] == maille]
        donnees, etiquettes = [], []
        for colonne, etiquette in (("gain_sur_persistance", "vs persistance"),
                                   ("gain_sur_moyenne_mobile", "vs MM4s")):
            valeurs = bloc[colonne].replace([np.inf, -np.inf], np.nan).dropna()
            if not valeurs.empty:
                donnees.append(valeurs.to_numpy(dtype="float64"))
                etiquettes.append(etiquette)
        if not donnees:
            axe.axis("off")
            continue

        boites = axe.boxplot(donnees, tick_labels=etiquettes, patch_artist=True, widths=0.5)
        for boite, couleur in zip(boites["boxes"], ("#457b9d", "#e76f51"), strict=False):
            boite.set(facecolor=couleur, alpha=0.35)
        axe.axhline(0, color="#212529", lw=1, ls="--")
        axe.set_title(f"maille {maille} ({len(bloc)} produits)", fontsize=10)
        if position == 0:
            axe.set_ylabel("gain relatif (positif = le modèle fait mieux)")

    fig.suptitle(
        "Distribution des gains du modèle — la ligne à zéro est la référence",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_residus(
    predictions: pd.DataFrame,
    config: dict,
    produits: list[str] | None = None,
    nom_fichier: str = "06b_residus",
) -> Path:
    """Residus contre valeur prevue, et distribution par produit.

    Sous une loi de Poisson bien specifiee, la dispersion des residus doit
    croitre comme la racine de la valeur prevue. Un evasement plus rapide
    signale une **surdispersion** — l'argument en faveur de Tweedie, a trancher
    a l'etape 8.3 et non ici.
    """
    bloc = predictions.dropna(subset=["prevu"]).copy()
    bloc["reel_f"] = _en_float(bloc["reel"])
    bloc = bloc.dropna(subset=["reel_f"])
    if produits:
        bloc = bloc[bloc["produit"].isin(produits)]
    bloc["residu"] = bloc["reel_f"] - bloc["prevu"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    echantillon = bloc.sample(min(len(bloc), 40_000), random_state=
                              int(config["modelisation"]["random_state"]))
    axes[0].scatter(echantillon["prevu"], echantillon["residu"], s=3, alpha=0.15,
                    color="#264653", linewidths=0)
    axes[0].axhline(0, color="#e63946", lw=1)
    axes[0].set_xlabel("valeur prévue")
    axes[0].set_ylabel("résidu (réel − prévu)")
    axes[0].set_title("Résidus contre valeur prévue", fontsize=10)

    ordre = (
        bloc.groupby("produit", observed=True)["reel_f"].sum()
        .nlargest(12).index.tolist()
    )
    donnees = [bloc.loc[bloc["produit"] == p, "residu"].to_numpy(dtype="float64")
               for p in ordre]
    boites = axes[1].boxplot(donnees, tick_labels=[p[:20] for p in ordre],
                             patch_artist=True, showfliers=False, widths=0.6)
    for boite in boites["boxes"]:
        boite.set(facecolor="#2a9d8f", alpha=0.35)
    axes[1].axhline(0, color="#e63946", lw=1)
    axes[1].set_title("Distribution des résidus — douze plus gros produits", fontsize=10)
    axes[1].tick_params(axis="x", rotation=70, labelsize=7)

    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_ablation(
    synthese: pd.DataFrame, config: dict, nom_fichier: str = "06c_ablation"
) -> Path:
    """Les trois variantes de perimetre, par maille.

    Deux lectures cote a cote : le **nombre de produits au niveau de leur
    baseline** — le critere de decision — et le MAE non pondere. La premiere
    traite chaque produit a egalite, la seconde peut etre pilotee par un seul
    gros produit : les deux doivent designer la meme variante pour qu'on la
    retienne sans reserve.
    """
    couleurs = {"tous_produits": "#e76f51", "tous_sauf_batch": "#e9c46a",
                "produits_servis": "#2a9d8f"}
    mailles = sorted(synthese["maille"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    largeur = 0.26
    for rang, (perimetre, couleur) in enumerate(couleurs.items()):
        bloc = synthese[synthese["perimetre"] == perimetre].set_index("maille")
        positions = np.arange(len(mailles)) + (rang - 1) * largeur
        parts = [
            100 * bloc.loc[m, "gagne_ou_egalise"] / bloc.loc[m, "produits_servis"]
            if m in bloc.index else 0 for m in mailles
        ]
        maes = [bloc.loc[m, "mae_non_pondere"] if m in bloc.index else np.nan
                for m in mailles]
        axes[0].bar(positions, parts, largeur, color=couleur, label=perimetre)
        axes[1].bar(positions, maes, largeur, color=couleur, label=perimetre)

    axes[0].set_ylabel("% de produits au niveau de leur baseline")
    axes[0].set_title("Critère de décision", fontsize=10)
    axes[1].set_ylabel("MAE non pondéré")
    axes[1].set_yscale("log")
    axes[1].set_title("MAE non pondéré (échelle log)", fontsize=10)
    for axe in axes:
        axe.set_xticks(np.arange(len(mailles)))
        axe.set_xticklabels(mailles)
        axe.legend(fontsize=7, frameon=False)

    fig.suptitle("Ablation de périmètre d'entraînement — quatre plis", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def _ardoise(nom: str) -> str:
    """Nom de fichier sûr a partir d'un libelle de produit."""
    propre = (
        nom.lower()
        .replace("é", "e").replace("è", "e").replace("ê", "e")
        .replace("à", "a").replace("ç", "c").replace("ô", "o")
    )
    return "".join(c if c.isalnum() else "_" for c in propre).strip("_")[:48]
