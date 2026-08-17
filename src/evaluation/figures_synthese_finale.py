"""Figures de la synthèse finale des 46 produits.

Restitution seulement : les figures sont construites à partir du tableau maître
et des artefacts d'évaluation finale. Aucun modèle n'est chargé ni réentraîné.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.evaluation.synthese_finale import (
    FIGURES,
    charger_resultats_test,
    construire_tableau_maitre,
)

# Palette validée (dataviz, mode clair) — assignation par entité, jamais par rang.
BLEU = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
GRIS_TEXTE = "#52514e"
GRIS_GRILLE = "#d9d8d4"
ENCRE = "#0b0b0b"

COULEUR_CLASSE = {
    "Classe 1 (sous-groupe A)": BLEU,
    "Classe 1 (sous-groupe C)": AQUA,
    "Classe 1 (sous-groupe B)": "#9fb8d8",
    "Classe 2": ORANGE,
    "Classe 3": "#b9b8b3",
    "Classe 3 (groupe G)": "#d3d2ce",
}


def _style(ax) -> None:
    """Grille et axes récessifs, marques fines."""
    ax.set_facecolor("#fcfcfb")
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    for cote in ("left", "bottom"):
        ax.spines[cote].set_color(GRIS_GRILLE)
    ax.tick_params(colors=GRIS_TEXTE, labelsize=9, length=0)
    ax.grid(axis="x", color=GRIS_GRILLE, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def _figure(nom: str, fig) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    chemin = FIGURES / nom
    fig.savefig(chemin, dpi=160, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    return chemin


def figure_gains(tableau: pd.DataFrame) -> Path:
    """Gain MAE vs baseline de référence, pour les 21 produits évalués au test."""
    d = tableau[tableau["gain_vs_baseline_pct"] != "N/A"].copy()
    d["gain"] = d["gain_vs_baseline_pct"].astype(float)
    d = d.sort_values("gain")

    fig, ax = plt.subplots(figsize=(9, 7.5))
    couleurs = [COULEUR_CLASSE[c] for c in d["classe"]]
    ax.barh(d["produit"], d["gain"], color=couleurs, height=0.62)
    ax.axvline(0, color=ENCRE, linewidth=1.2)
    _style(ax)

    for produit, gain in zip(d["produit"], d["gain"]):
        decalage = 1.6 if gain >= 0 else -1.6
        ax.text(
            gain + decalage,
            produit,
            f"{gain:+.1f} %",
            va="center",
            ha="left" if gain >= 0 else "right",
            fontsize=8.5,
            color=GRIS_TEXTE,
        )

    ax.set_xlim(-70, 100)
    ax.set_xlabel("Gain MAE contre la baseline de référence (%)", color=GRIS_TEXTE, fontsize=9.5)
    ax.set_title(
        "Gain vs baseline sur le test final — 21 produits évalués\n"
        "Bleu : LGBM 15 min · Vert : LGBM horaire · Orange : règles Classe 2",
        color=ENCRE,
        fontsize=11.5,
        loc="left",
        pad=14,
    )
    return _figure("01_gain_vs_baseline.png", fig)


def figure_mase(tableau: pd.DataFrame) -> Path:
    """MASE de test par produit — la seule métrique comparable entre produits."""
    d = tableau[tableau["resultat_test"] != "N/A"].copy()
    d["mase"] = d["resultat_test"].astype(float)
    d = d.sort_values("mase")

    fig, ax = plt.subplots(figsize=(9, 7.5))
    couleurs = [COULEUR_CLASSE[c] for c in d["classe"]]
    ax.barh(d["produit"], d["mase"], color=couleurs, height=0.62)
    ax.axvline(1.0, color=ENCRE, linewidth=1.2, linestyle="--", zorder=1)
    _style(ax)

    # Les étiquettes proches de 1,0 chevaucheraient le repère du naïf saisonnier :
    # on les décale au-delà de la ligne pour garder les deux lisibles.
    for produit, mase in zip(d["produit"], d["mase"]):
        x = mase + 0.045
        if 0.80 <= mase <= 1.0:
            x = 1.045
        ax.text(x, produit, f"{mase:.3f}", va="center", fontsize=8.5, color=GRIS_TEXTE, zorder=3)

    ax.set_xlim(0, max(d["mase"]) * 1.18)
    ax.text(
        1.02,
        -0.9,
        "MASE = 1 : le naïf saisonnier",
        fontsize=8.5,
        color=GRIS_TEXTE,
        style="italic",
    )
    ax.set_xlabel("MASE sur le test final (plus bas = meilleur)", color=GRIS_TEXTE, fontsize=9.5)
    ax.set_title(
        "Performance finale par produit (MASE)\n"
        "Bleu : LGBM 15 min · Vert : LGBM horaire · Orange : règles Classe 2",
        color=ENCRE,
        fontsize=11.5,
        loc="left",
        pad=14,
    )
    return _figure("02_mase_par_produit.png", fig)


def figure_modele_vs_baselines(res: dict[str, pd.DataFrame]) -> Path:
    """Modèle final contre chaque baseline du projet, aux deux mailles ML."""
    a = res["a_baselines"].set_index("modele")
    c = res["c_baselines"].set_index("modele")
    ordre = ["zero", "naif_saisonnier", "moyenne_mobile_4s", "persistance"]
    etiquettes = ["Zéro", "Naïf saisonnier", "Moyenne mobile 4 sem.", "Persistance"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (source, modele, titre, couleur) in zip(
        axes,
        [
            (a, "lightgbm_final", "Modèle A — 15 min (13 produits)", BLEU),
            (c, "modele_C", "Modèle C — heure (5 produits)", AQUA),
        ],
    ):
        valeurs = [source.loc[b, "mase"] for b in ordre] + [source.loc[modele, "mase"]]
        noms = etiquettes + ["Modèle retenu"]
        couleurs = ["#c9c8c4"] * 4 + [couleur]
        ax.bar(noms, valeurs, color=couleurs, width=0.6)
        ax.axhline(1.0, color=ENCRE, linewidth=1.0, linestyle="--", zorder=1)
        _style(ax)
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", color=GRIS_GRILLE, linewidth=0.6, alpha=0.7)
        ax.set_ylim(0, max(valeurs) * 1.16)
        for i, v in enumerate(valeurs):
            # Une étiquette juste sous 1,0 croiserait le repère du naïf saisonnier.
            y = v + 0.035
            if 0.90 <= v < 1.0:
                y = 1.035
            ax.text(i, y, f"{v:.3f}", ha="center", fontsize=8.5, color=GRIS_TEXTE, zorder=3)
        ax.set_xticks(range(len(noms)))
        ax.set_xticklabels(noms, rotation=22, ha="right", fontsize=8.5)
        ax.set_ylabel("MASE", color=GRIS_TEXTE, fontsize=9.5)
        ax.set_title(titre, color=ENCRE, fontsize=10.5, loc="left", pad=10)

    fig.suptitle(
        "Modèle retenu contre les baselines du projet — test final",
        color=ENCRE,
        fontsize=12,
        x=0.02,
        ha="left",
        y=1.03,
    )
    return _figure("03_modele_vs_baselines.png", fig)


def figure_repartition(tableau: pd.DataFrame) -> Path:
    """Répartition des 46 produits par classe et par traitement."""
    ordre = [
        "Classe 1 (sous-groupe A)",
        "Classe 1 (sous-groupe C)",
        "Classe 1 (sous-groupe B)",
        "Classe 2",
        "Classe 3",
        "Classe 3 (groupe G)",
    ]
    comptes = tableau["classe"].value_counts().reindex(ordre)

    fig, ax = plt.subplots(figsize=(9, 3.6))
    gauche = 0.0
    for classe, n in comptes.items():
        ax.barh([""], [n], left=gauche, color=COULEUR_CLASSE[classe], height=0.42)
        ax.text(
            gauche + n / 2,
            0,
            str(n),
            ha="center",
            va="center",
            fontsize=10,
            color="#ffffff" if classe.startswith("Classe 1 (sous-groupe A)") or classe == "Classe 2" else ENCRE,
            fontweight="bold",
        )
        gauche += n

    ax.set_xlim(0, 46)
    ax.set_yticks([])
    for cote in ("top", "right", "left"):
        ax.spines[cote].set_visible(False)
    ax.spines["bottom"].set_color(GRIS_GRILLE)
    ax.tick_params(colors=GRIS_TEXTE, labelsize=9, length=0)
    ax.set_facecolor("#fcfcfb")
    ax.set_xlabel("Nombre de produits", color=GRIS_TEXTE, fontsize=9.5)

    poignees = [
        plt.Rectangle((0, 0), 1, 1, color=COULEUR_CLASSE[c])
        for c in ordre
    ]
    libelles = [
        "Classe 1 / A — LGBM 15 min (13)",
        "Classe 1 / C — LGBM horaire (5)",
        "Classe 1 / B — règle zero_marque (2)",
        "Classe 2 — règles statistiques (3)",
        "Classe 3 — hors périmètre, étudiés (10)",
        "Classe 3 / groupe G — inévaluables (13)",
    ]
    ax.legend(
        poignees,
        libelles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.35),
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor=GRIS_TEXTE,
    )
    ax.set_title(
        "Répartition des 46 produits par classe et traitement final",
        color=ENCRE,
        fontsize=11.5,
        loc="left",
        pad=12,
    )
    return _figure("04_repartition_classes.png", fig)


def figure_par_maille(res: dict[str, pd.DataFrame], tableau: pd.DataFrame) -> Path:
    """Performance globale par maille de service, telle que publiée."""
    mailles = ["15 min\n(modèle A, 13 produits)", "Heure\n(modèle C, 5 produits)"]
    mase_modele = [
        float(res["a_global"]["mase"].iloc[0]),
        float(res["c_global"]["mase"].iloc[0]),
    ]
    mase_mm4s = [
        float(res["a_baselines"].set_index("modele").loc["moyenne_mobile_4s", "mase"]),
        float(res["c_baselines"].set_index("modele").loc["moyenne_mobile_4s", "mase"]),
    ]

    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = range(len(mailles))
    largeur = 0.34
    ax.bar([i - largeur / 2 - 0.01 for i in x], mase_mm4s, largeur, color="#c9c8c4",
           label="Baseline métier (moyenne mobile 4 sem.)")
    ax.bar([i + largeur / 2 + 0.01 for i in x], mase_modele, largeur, color=BLEU,
           label="Modèle retenu")
    ax.axhline(1.0, color=ENCRE, linewidth=1.0, linestyle="--")
    _style(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRIS_GRILLE, linewidth=0.6, alpha=0.7)

    for i, (b, m) in enumerate(zip(mase_mm4s, mase_modele)):
        ax.text(i - largeur / 2 - 0.01, b + 0.03, f"{b:.3f}", ha="center", fontsize=9, color=GRIS_TEXTE)
        ax.text(i + largeur / 2 + 0.01, m + 0.03, f"{m:.3f}", ha="center", fontsize=9, color=GRIS_TEXTE)

    ax.set_xticks(list(x))
    ax.set_xticklabels(mailles, fontsize=9.5, color=GRIS_TEXTE)
    ax.set_ylabel("MASE global (moyenne non pondérée)", color=GRIS_TEXTE, fontsize=9.5)
    ax.legend(frameon=False, fontsize=9, labelcolor=GRIS_TEXTE, loc="upper left")
    ax.set_title(
        "Performance par maille sur le test final\n"
        "La maille jour n'a pas de MASE global : ses 3 produits Classe 2 ne sont pas agrégés (voir §9)",
        color=ENCRE,
        fontsize=11,
        loc="left",
        pad=14,
    )
    return _figure("05_performance_par_maille.png", fig)


def generer_toutes() -> list[Path]:
    res = charger_resultats_test()
    tableau = construire_tableau_maitre(res)
    return [
        figure_gains(tableau),
        figure_mase(tableau),
        figure_modele_vs_baselines(res),
        figure_repartition(tableau),
        figure_par_maille(res, tableau),
    ]


if __name__ == "__main__":
    for chemin in generer_toutes():
        print(chemin)
