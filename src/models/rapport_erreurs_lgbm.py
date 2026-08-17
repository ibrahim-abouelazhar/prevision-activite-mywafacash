"""Rapport et figures de l'analyse d'erreurs LightGBM Poisson 15 min.

    python -m src.models.rapport_erreurs_lgbm

Assemble les tableaux produits par :mod:`analyse_erreurs_lgbm`, ecrit les CSV
livrables, trace les figures et redige
``reports/analyse_erreurs_lightgbm_15min.md``.

Chaque figure repond a une question posee dans le cahier des charges de la
phase ; aucune n'est la pour decorer.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config_loader import load_config
from src.models import analyse_erreurs_lgbm as ana

logger = logging.getLogger(__name__)

# Palette sobre : une couleur d'accent, un gris de fond, un rouge pour ce qui
# alerte. Lisible en noir et blanc a l'impression du memoire.
ACCENT = "#2b6cb0"
GRIS = "#a0aec0"
ALERTE = "#c53030"


def _fig(chemin: Path, titre: str) -> None:
    plt.title(titre, fontsize=11)
    plt.tight_layout()
    plt.savefig(chemin, dpi=130)
    plt.close()


def tracer(bloc: dict, dossier: Path) -> list[tuple[str, str]]:
    """Trace les figures et renvoie [(fichier, question a laquelle elle repond)]."""
    dossier.mkdir(parents=True, exist_ok=True)
    df = bloc["df"]
    figures: list[tuple[str, str]] = []

    # 1. Distribution des erreurs signees — le modele est-il centre ?
    plt.figure(figsize=(8, 4))
    borne = float(df["erreur"].abs().quantile(0.995))
    plt.hist(df["erreur"].clip(-borne, borne), bins=120, color=ACCENT)
    plt.axvline(0, color="black", lw=1)
    plt.axvline(df["erreur"].mean(), color=ALERTE, lw=1.5, ls="--",
                label=f"biais = {df['erreur'].mean():+.3f}")
    plt.xlabel("erreur signee (prevu - reel)"); plt.ylabel("nombre de creneaux")
    plt.legend()
    _fig(dossier / "01_distribution_erreurs.png",
         "Distribution des erreurs signees (tronquee au centile 99,5)")
    figures.append(("01_distribution_erreurs.png",
                    "Le modele est-il centre, ou biaise dans un sens ?"))

    # 2. Distribution des erreurs absolues, en echelle log — la queue.
    plt.figure(figsize=(8, 4))
    plt.hist(df["erreur_absolue"], bins=150, color=ACCENT, log=True)
    plt.axvline(bloc["seuil_grosse_erreur"], color=ALERTE, lw=1.5, ls="--",
                label=f"seuil grosse erreur (q99) = {bloc['seuil_grosse_erreur']:.1f}")
    plt.xlabel("erreur absolue"); plt.ylabel("nombre de creneaux (log)")
    plt.legend()
    _fig(dossier / "02_distribution_erreurs_absolues.png",
         "Distribution des erreurs absolues — poids de la queue")
    figures.append(("02_distribution_erreurs_absolues.png",
                    "L'erreur vient-elle de tout le monde ou d'une queue etroite ?"))

    # 3. Contribution de chaque produit au total d'erreur absolue.
    prod = bloc["par_produit"].sort_values("part_du_total_pct", ascending=True)
    plt.figure(figsize=(9, 5))
    plt.barh(prod["produit"], prod["part_du_total_pct"], color=ACCENT)
    plt.xlabel("part du total d'erreur absolue (%)")
    _fig(dossier / "03_contribution_produits.png",
         "Quels produits portent l'erreur totale ?")
    figures.append(("03_contribution_produits.png",
                    "Ou investir : quels produits font la majorite de l'erreur ?"))

    # 4. MAE par creneau de 15 minutes, avec le volume en second axe.
    cre = bloc["par_creneau"].sort_values("creneau")
    fig, ax1 = plt.subplots(figsize=(11, 4))
    ax1.plot(cre["creneau"], cre["mae"], color=ALERTE, lw=1.6, label="MAE")
    ax1.set_xlabel("creneau de 15 min"); ax1.set_ylabel("MAE", color=ALERTE)
    ax2 = ax1.twinx()
    ax2.fill_between(cre["creneau"], cre["volume_moyen"], color=GRIS, alpha=0.45)
    ax2.set_ylabel("volume reel moyen", color="gray")
    pas = max(1, len(cre) // 12)
    ax1.set_xticks(cre["creneau"][::pas])
    ax1.set_xticklabels(cre["creneau_libelle"][::pas], rotation=45, ha="right")
    _fig(dossier / "04_mae_par_creneau.png",
         "MAE par creneau de 15 minutes, superpose au volume moyen")
    figures.append(("04_mae_par_creneau.png",
                    "Quels creneaux sont difficiles, et est-ce juste un effet de volume ?"))

    # 5. MAE et biais par jour de la semaine.
    jour = bloc["par_jour"].set_index("jour_nom").reindex(ana.JOURS).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(jour["jour_nom"], jour["mae"], color=ACCENT, label="MAE")
    ax.set_ylabel("MAE")
    ax2 = ax.twinx()
    ax2.plot(jour["jour_nom"], jour["biais"], color=ALERTE, marker="o", label="biais")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_ylabel("biais", color=ALERTE)
    _fig(dossier / "05_mae_par_jour.png", "MAE et biais par jour de la semaine")
    figures.append(("05_mae_par_jour.png",
                    "Le modele se degrade-t-il certains jours ?"))

    # 6. MAE et biais par fenetre — derive dans le temps ?
    fen = bloc["par_fenetre"].sort_values("fenetre")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(fen["fenetre"], fen["mae"], color=ACCENT, marker="o", label="MAE")
    ax.set_xlabel("fenetre de backtesting"); ax.set_ylabel("MAE")
    ax2 = ax.twinx()
    ax2.plot(fen["fenetre"], fen["biais"], color=ALERTE, marker="s", ls="--")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_ylabel("biais", color=ALERTE)
    _fig(dossier / "06_mae_par_fenetre.png",
         "MAE et biais par fenetre — derive temporelle")
    figures.append(("06_mae_par_fenetre.png",
                    "La performance se degrade-t-elle au fil du backtesting ?"))

    # 7. Biais par produit — sens systematique.
    prodb = bloc["par_produit"].sort_values("biais")
    couleurs = [ALERTE if b < 0 else ACCENT for b in prodb["biais"]]
    plt.figure(figsize=(9, 5))
    plt.barh(prodb["produit"], prodb["biais"], color=couleurs)
    plt.axvline(0, color="black", lw=1)
    plt.xlabel("biais moyen (prevu - reel)")
    _fig(dossier / "07_biais_par_produit.png", "Biais par produit")
    figures.append(("07_biais_par_produit.png",
                    "Quels produits sont systematiquement sous- ou sur-prevus ?"))

    # 8. Biais par creneau.
    plt.figure(figsize=(11, 4))
    plt.bar(cre["creneau"], cre["biais"],
            color=[ALERTE if b < 0 else ACCENT for b in cre["biais"]])
    plt.axhline(0, color="black", lw=1)
    plt.xticks(cre["creneau"][::pas], cre["creneau_libelle"][::pas],
               rotation=45, ha="right")
    plt.ylabel("biais moyen")
    _fig(dossier / "08_biais_par_creneau.png", "Biais par creneau de 15 minutes")
    figures.append(("08_biais_par_creneau.png",
                    "Le biais se concentre-t-il sur des heures precises ?"))

    # 9. Profil moyen reel vs prevu, pour les 4 produits qui portent l'erreur.
    majeurs = bloc["par_produit"].nlargest(4, "somme_err_abs")["produit"].tolist()
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for ax, produit in zip(axes.ravel(), majeurs):
        sous = df[df["produit"] == produit].groupby("creneau", observed=True).agg(
            reel=("reel", "mean"), prevu=("prevu", "mean"))
        ax.plot(sous.index, sous["reel"], color="black", lw=1.4, label="reel")
        ax.plot(sous.index, sous["prevu"], color=ACCENT, lw=1.4, ls="--", label="prevu")
        ax.set_title(produit[:38], fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("Profil intra-journalier moyen : reel contre prevu", fontsize=11)
    plt.tight_layout()
    plt.savefig(dossier / "09_reel_vs_prevu_majeurs.png", dpi=130)
    plt.close()
    figures.append(("09_reel_vs_prevu_majeurs.png",
                    "Le modele reproduit-il la forme de la journee des gros produits ?"))

    # 10. Top erreurs : ou tombent-elles dans la journee ?
    top = bloc["top_erreurs"]
    plt.figure(figsize=(9, 4))
    plt.scatter(top["heure_du_jour"], top["erreur_absolue"],
                c=[ALERTE if s == "sous-prevision" else ACCENT for s in top["sens"]],
                s=38, alpha=0.85)
    plt.xlabel("heure du jour"); plt.ylabel("erreur absolue")
    plt.figtext(0.01, 0.01, "rouge = sous-prevision, bleu = sur-prevision", fontsize=7)
    _fig(dossier / "10_top_erreurs.png", "Les 50 plus grosses erreurs dans la journee")
    figures.append(("10_top_erreurs.png",
                    "Les pires erreurs ont-elles une heure et un sens communs ?"))

    # 11. Erreur absolue selon le niveau reel — le nerf du diagnostic.
    niv = bloc["par_niveau"]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.bar(niv["niveau"].astype(str), niv["mae"], color=ACCENT)
    ax.set_ylabel("MAE")
    ax2 = ax.twinx()
    ax2.plot(niv["niveau"].astype(str), niv["part_du_total_pct"],
             color=ALERTE, marker="o")
    ax2.set_ylabel("part du total d'erreur (%)", color=ALERTE)
    _fig(dossier / "11_erreur_par_niveau.png",
         "MAE et contribution au total, par niveau d'activite reelle")
    figures.append(("11_erreur_par_niveau.png",
                    "Le modele echoue-t-il sur les faibles volumes ou sur les pics ?"))

    # 12. Feature importance.
    imp = bloc["importances"]
    if not imp.empty and "gain" in imp.columns:
        vue = imp.sort_values("gain", ascending=True)
        plt.figure(figsize=(9, 6))
        plt.barh(vue["variable"], vue["gain_pct"], color=ACCENT)
        plt.xlabel("gain moyen sur les 11 fenetres (% du total)")
        _fig(dossier / "12_importances.png", "Top 20 des variables par gain")
        figures.append(("12_importances.png",
                        "Sur quelles variables le modele s'appuie-t-il reellement ?"))

    logger.info("%d figures ecrites dans %s", len(figures), dossier)
    return figures


def _tab(table: pd.DataFrame, colonnes: list[str], n: int | None = None,
         arrondi: int = 3) -> str:
    """Tableau markdown a partir des colonnes presentes."""
    presentes = [c for c in colonnes if c in table.columns]
    vue = table[presentes].head(n) if n else table[presentes]
    return vue.round(arrondi).to_markdown(index=False)
