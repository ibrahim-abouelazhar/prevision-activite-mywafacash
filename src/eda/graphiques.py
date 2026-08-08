"""Fonctions de trace reutilisables par les sessions d'EDA.

Toutes les figures sont enregistrees dans le dossier declare a
``eda.figures.dossier``. Aucune dimension, aucun seuil et aucun chemin n'est en
dur : tout vient de ``config/config.yaml``.

CONVERSION DE TYPE : ``nb_transactions`` est en ``Int32`` nullable, que la
plupart des fonctions de trace de matplotlib refusent. La conversion en
``float64`` est faite ICI, au moment du trace, et jamais dans le DataFrame de
travail — ou elle effacerait la distinction entre ``0`` et ``pd.NA``.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram

logger = logging.getLogger(__name__)

JOURS_SEMAINE = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]

COULEURS_REGIME = {
    "continu": "#2a9d8f",
    "mixte": "#e9c46a",
    "batch": "#e76f51",
    "indetermine": "#adb5bd",
}


def _en_float(serie: pd.Series) -> np.ndarray:
    """Convertit une serie ``Int32`` nullable en tableau flottant tracable.

    Les ``pd.NA`` deviennent des ``np.nan`` : matplotlib les laisse en trou dans
    la courbe, ce qui est exactement la representation voulue d'une valeur
    inconnue — surtout pas un zero.
    """
    return serie.astype("Float64").to_numpy(dtype="float64", na_value=np.nan)


def configurer_style() -> None:
    """Style commun a toutes les figures du projet."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
            "axes.titlesize": 10,
            "figure.autolayout": False,
        }
    )


def enregistrer(fig, nom: str, config: dict) -> Path:
    """Enregistre une figure dans ``eda.figures.dossier`` et renvoie son chemin."""
    parametres = config["eda"]["figures"]
    dossier = Path(parametres["dossier"])
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / f"{nom}.png"
    fig.savefig(chemin, dpi=parametres["dpi"], bbox_inches="tight")
    logger.info("Figure enregistree : %s", chemin)
    return chemin


def tracer_series_journalieres(
    journalier: pd.DataFrame,
    produits: list[str],
    config: dict,
    prefixe_fichier: str = "04a_series_journalieres",
    echelle_log: bool = False,
) -> list[Path]:
    """Petits multiples des series journalieres, pagines.

    ``eda.figures.produits_par_page`` fixe le nombre de vignettes par page :
    46 produits sur une seule planche seraient illisibles.
    """
    par_page = config["eda"]["figures"]["produits_par_page"]
    nb_pages = math.ceil(len(produits) / par_page)
    chemins = []

    for page in range(nb_pages):
        lot = produits[page * par_page : (page + 1) * par_page]
        colonnes = 3
        lignes = math.ceil(len(lot) / colonnes)
        fig, axes = plt.subplots(
            lignes, colonnes, figsize=(15, 2.5 * lignes), sharex=True, squeeze=False
        )

        for position, produit in enumerate(lot):
            axe = axes[position // colonnes][position % colonnes]
            serie = journalier[journalier["produit"].astype(str) == produit]
            axe.plot(serie["date"], _en_float(serie["nb_transactions"]), lw=0.7, color="#264653")
            axe.set_title(produit[:42], fontsize=8)
            if echelle_log:
                axe.set_yscale("symlog")
            axe.tick_params(labelsize=7)

        for position in range(len(lot), lignes * colonnes):
            axes[position // colonnes][position % colonnes].axis("off")

        fig.suptitle(
            f"Volume journalier par produit — page {page + 1}/{nb_pages}", fontsize=12
        )
        fig.autofmt_xdate(rotation=45)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        chemins.append(enregistrer(fig, f"{prefixe_fichier}_p{page + 1}", config))
        plt.close(fig)

    return chemins


def tracer_series_15min(
    panel: pd.DataFrame,
    produits: list[str],
    debut: str,
    fin: str,
    config: dict,
    nom_fichier: str = "04a_series_15min",
) -> Path:
    """Serie au pas de 15 minutes sur une fenetre courte, pour quelques produits.

    C'est a cette echelle que se voient la granularite reelle de l'activite et
    la signature d'un batch (pic vertical isole, quotidien).
    """
    fenetre = panel[(panel["date"] >= debut) & (panel["date"] <= fin)]
    fig, axes = plt.subplots(
        len(produits), 1, figsize=(15, 2.2 * len(produits)), sharex=True, squeeze=False
    )

    for position, produit in enumerate(produits):
        axe = axes[position][0]
        serie = fenetre[fenetre["produit"].astype(str) == produit].sort_values(
            ["date", "slot"]
        )
        horodatage = serie["date"] + pd.to_timedelta((serie["slot"] - 1) * 15, unit="m")
        axe.plot(horodatage, _en_float(serie["nb_transactions"]), lw=0.6, color="#264653")
        axe.set_title(produit, fontsize=9, loc="left")
        axe.set_ylabel("transactions")
        axe.tick_params(labelsize=7)

    fig.suptitle(f"Activite au pas de 15 minutes — {debut} au {fin}", fontsize=12)
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_journee_type(
    profil: pd.DataFrame,
    produits: list[str],
    config: dict,
    nom_fichier: str = "04a_journee_type",
) -> Path:
    """Journee type par produit : moyenne et bande interquartile, semaine vs week-end.

    La bande Q25-Q75 est essentielle sur des series intermittentes : une moyenne
    de 0,4 transaction par creneau peut recouvrir une mediane a zero.
    """
    colonnes = 2
    lignes = math.ceil(len(produits) / colonnes)
    fig, axes = plt.subplots(
        lignes, colonnes, figsize=(14, 3 * lignes), sharex=True, squeeze=False
    )

    for position, produit in enumerate(produits):
        axe = axes[position // colonnes][position % colonnes]
        for weekend, couleur, etiquette in (
            (False, "#264653", "semaine"),
            (True, "#e76f51", "week-end"),
        ):
            sous = profil[
                (profil["produit"] == produit) & (profil["est_weekend"] == weekend)
            ].sort_values("slot")
            if sous.empty:
                continue
            axe.plot(sous["slot"], sous["moyenne"].astype("float64"), lw=1.2,
                     color=couleur, label=etiquette)
            axe.fill_between(
                sous["slot"],
                sous["q25"].astype("float64"),
                sous["q75"].astype("float64"),
                color=couleur,
                alpha=0.18,
                linewidth=0,
            )

        axe.set_title(produit[:46], fontsize=9)
        axe.set_xlim(1, 96)
        axe.set_xticks([1, 24, 48, 72, 96])
        axe.set_xticklabels(["00h", "06h", "12h", "18h", "24h"])
        axe.legend(fontsize=7, frameon=False)

    for position in range(len(produits), lignes * colonnes):
        axes[position // colonnes][position % colonnes].axis("off")

    fig.suptitle(
        "Journee type : moyenne et bande interquartile par creneau de 15 min", fontsize=12
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_sparsite(
    synthese: pd.DataFrame, config: dict, nom_fichier: str = "04a_sparsite"
) -> Path:
    """Part de creneaux non nuls aux trois granularites, produits tries par volume."""
    donnees = synthese.sort_values("volume_total", ascending=True)
    positions = np.arange(len(donnees))
    hauteur = 0.26

    fig, axe = plt.subplots(figsize=(11, max(6, 0.32 * len(donnees))))
    for decalage, colonne, couleur, etiquette in (
        (-hauteur, "part_non_nuls_15min", "#264653", "15 min"),
        (0.0, "part_non_nuls_heure", "#2a9d8f", "heure"),
        (hauteur, "part_non_nuls_jour", "#e9c46a", "jour"),
    ):
        axe.barh(
            positions + decalage,
            donnees[colonne].astype("float64"),
            height=hauteur,
            color=couleur,
            label=etiquette,
        )

    axe.set_yticks(positions)
    axe.set_yticklabels([nom[:44] for nom in donnees["produit"]], fontsize=7)
    axe.set_xlabel("part de creneaux non nuls (%)")
    axe.set_title("Sparsite par produit aux trois granularites", fontsize=12)
    axe.legend(frameon=False)
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_indicateurs_batch(
    synthese: pd.DataFrame, config: dict, nom_fichier: str = "04a_indicateurs_batch"
) -> Path:
    """Nuage concentration du pic x creneaux actifs, colore par regime.

    Les seuils de decision sont traces : la classification doit se lire
    directement sur la figure, sans avoir a ouvrir la configuration.
    """
    seuils = config["eda"]["regimes"]
    fig, axe = plt.subplots(figsize=(9, 6.5))

    for regime, couleur in COULEURS_REGIME.items():
        sous = synthese[synthese["regime"] == regime]
        if sous.empty:
            continue
        axe.scatter(
            sous["creneaux_actifs_mediane"].astype("float64"),
            sous["part_volume_pic_mediane"].astype("float64"),
            s=28 + 42 * np.log10(sous["volume_total"].clip(lower=10).astype("float64")),
            color=couleur,
            alpha=0.8,
            label=f"{regime} ({len(sous)})",
            edgecolors="white",
            linewidths=0.6,
        )

    axe.axhline(seuils["part_volume_pic_batch"], color="#e76f51", ls="--", lw=0.9)
    axe.axhline(seuils["part_volume_pic_continu"], color="#2a9d8f", ls="--", lw=0.9)
    axe.axvline(seuils["creneaux_actifs_batch"], color="#e76f51", ls=":", lw=0.9)
    axe.axvline(seuils["creneaux_actifs_continu"], color="#2a9d8f", ls=":", lw=0.9)

    axe.set_xscale("log")
    axe.set_xlabel("creneaux actifs par jour (mediane, echelle log)")
    axe.set_ylabel("part du volume journalier sur le creneau de pic (mediane)")
    axe.set_title(
        "Detection des produits journalises par lots\n"
        "(taille du point proportionnelle au log du volume)",
        fontsize=11,
    )
    axe.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_heatmaps_profils(
    matrices: dict[str, pd.DataFrame],
    produits: list[str],
    config: dict,
    nom_fichier: str = "04a_heatmaps_profils",
) -> Path:
    """Heatmaps heure x jour de semaine, sur volumes normalises."""
    colonnes = 4
    lignes = math.ceil(len(produits) / colonnes)
    fig, axes = plt.subplots(lignes, colonnes, figsize=(16, 2.4 * lignes), squeeze=False)

    for position, produit in enumerate(produits):
        axe = axes[position // colonnes][position % colonnes]
        matrice = matrices[produit]
        axe.imshow(matrice.to_numpy(), aspect="auto", cmap="magma", origin="upper")
        axe.set_title(produit[:34], fontsize=7.5)
        axe.set_yticks(range(7))
        axe.set_yticklabels(JOURS_SEMAINE, fontsize=6)
        axe.set_xticks([0, 6, 12, 18, 23])
        axe.set_xticklabels(["0h", "6h", "12h", "18h", "23h"], fontsize=6)
        axe.grid(False)

    for position in range(len(produits), lignes * colonnes):
        axes[position // colonnes][position % colonnes].axis("off")

    fig.suptitle(
        "Profils normalises heure x jour de semaine (part du volume total du produit)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_dendrogramme(
    liaison: np.ndarray,
    etiquettes: list[str],
    config: dict,
    nb_groupes: int = 4,
    nom_fichier: str = "04a_dendrogramme",
) -> Path:
    """Dendrogramme de la classification des profils."""
    fig, axe = plt.subplots(figsize=(10, max(6, 0.28 * len(etiquettes))))
    dendrogram(
        liaison,
        labels=etiquettes,
        orientation="right",
        ax=axe,
        color_threshold=liaison[-(nb_groupes - 1), 2] if nb_groupes > 1 else 0,
        leaf_font_size=7,
    )
    axe.set_title(
        f"Classification ascendante hierarchique des profils ({nb_groupes} groupes)",
        fontsize=11,
    )
    axe.set_xlabel("distance de correlation")
    axe.grid(False)
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_decomposition(
    decomposition: dict,
    config: dict,
    fenetre: tuple[str, str] | None = None,
    nom_fichier: str | None = None,
) -> Path:
    """Composantes d'une decomposition MSTL : observe, tendance, saisonnalites, residu.

    Sur 55 008 points, tracer la serie entiere donne un aplat illisible : la
    fenetre permet de zoomer sur quelques semaines pour que les cycles soient
    visibles. La tendance, elle, est tracee sur toute la periode.
    """
    mesures = decomposition["mesures"]
    saisonnieres = decomposition["seasonal"]
    composantes = [
        ("observe", decomposition["observed"], "#264653"),
        ("tendance", decomposition["trend"], "#e76f51"),
    ]
    for colonne in saisonnieres.columns:
        composantes.append((colonne, saisonnieres[colonne], "#2a9d8f"))
    composantes.append(("residu", decomposition["resid"], "#8d99ae"))

    fig, axes = plt.subplots(
        len(composantes), 1, figsize=(14, 1.9 * len(composantes)), sharex=True, squeeze=False
    )
    for position, (nom, serie, couleur) in enumerate(composantes):
        axe = axes[position][0]
        a_tracer = serie if (fenetre is None or nom == "tendance") else serie.loc[fenetre[0]:fenetre[1]]
        axe.plot(a_tracer.index, a_tracer.to_numpy(), lw=0.6, color=couleur)
        axe.set_ylabel(nom, fontsize=8)
        axe.tick_params(labelsize=7)

    fig.suptitle(
        f"Decomposition MSTL — {mesures['produit']} (maille {mesures['maille']}, "
        f"periodes {mesures['periodes']})",
        fontsize=11,
    )
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    nom_fichier = nom_fichier or f"04b_decomposition_{_ardoise(mesures['produit'])}"
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_forces(tableau: pd.DataFrame, config: dict, nom_fichier: str = "04b_forces") -> Path:
    """Forces de tendance et de saisonnalite par produit (mesure de Hyndman)."""
    colonnes = [c for c in tableau.columns if c.startswith("force_")]
    donnees = tableau.set_index("produit")[colonnes].sort_values(colonnes[0])
    positions = np.arange(len(donnees))
    hauteur = 0.8 / len(colonnes)

    fig, axe = plt.subplots(figsize=(11, max(4, 0.55 * len(donnees))))
    palette = ["#e76f51", "#2a9d8f", "#264653", "#e9c46a"]
    for index, colonne in enumerate(colonnes):
        axe.barh(
            positions + index * hauteur,
            donnees[colonne].astype("float64").fillna(0),
            height=hauteur,
            color=palette[index % len(palette)],
            label=colonne.replace("force_", ""),
        )

    axe.set_yticks(positions + hauteur * (len(colonnes) - 1) / 2)
    axe.set_yticklabels([nom[:40] for nom in donnees.index], fontsize=8)
    axe.set_xlim(0, 1)
    axe.set_xlabel("force de la composante (0 = absente, 1 = domine la serie)")
    axe.set_title("Force des composantes par produit (Hyndman & Athanasopoulos)", fontsize=11)
    axe.legend(frameon=False)
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_acf_pacf(
    analyse: dict, config: dict, decalage_max: int | None = None, nom_fichier: str | None = None
) -> Path:
    """ACF et PACF, serie brute contre residu desaisonnalise.

    La comparaison est le point de la figure : sur la serie brute l'ACF est
    ecrasee par le cycle journalier et masque tout le reste ; c'est sur le
    residu que se lisent les decalages reellement utiles.
    """
    lignes = 2 if "table_residu" in analyse else 1
    fig, axes = plt.subplots(lignes, 2, figsize=(14, 3.2 * lignes), squeeze=False)

    tables = [("serie brute", analyse["table_brute"])]
    if "table_residu" in analyse:
        tables.append(("residu MSTL", analyse["table_residu"]))

    for position, (etiquette, table) in enumerate(tables):
        sous = table if decalage_max is None else table[table["decalage"] <= decalage_max]
        for colonne_index, colonne in enumerate(("acf", "pacf")):
            axe = axes[position][colonne_index]
            axe.vlines(sous["decalage"], 0, sous[colonne], lw=0.6, color="#264653")
            axe.axhline(0, color="black", lw=0.6)
            axe.axhline(sous["seuil_ic"].iloc[0], color="#e76f51", ls="--", lw=0.8)
            axe.axhline(-sous["seuil_ic"].iloc[0], color="#e76f51", ls="--", lw=0.8)
            axe.set_title(f"{colonne.upper()} — {etiquette}", fontsize=9)
            axe.set_xlabel("decalage")
            axe.tick_params(labelsize=7)

    fig.suptitle(
        f"Autocorrelation — {analyse['produit']} (maille {analyse['maille']})", fontsize=11
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    nom_fichier = nom_fichier or f"04b_acf_{_ardoise(analyse['produit'])}"
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_derive(
    volumes: pd.DataFrame,
    produits: list[str],
    derive: pd.DataFrame,
    ruptures: dict[str, pd.DataFrame],
    config: dict,
    nom_fichier: str = "04b_derive",
) -> Path:
    """Volume journalier, droite de tendance robuste et ruptures de niveau."""
    colonnes = 2
    lignes = math.ceil(len(produits) / colonnes)
    fig, axes = plt.subplots(lignes, colonnes, figsize=(14, 2.6 * lignes), squeeze=False)
    parametres = derive.set_index("produit")

    for position, produit in enumerate(produits):
        axe = axes[position // colonnes][position % colonnes]
        serie = volumes[produit].dropna()
        axe.plot(serie.index, serie.to_numpy(), lw=0.6, color="#264653", alpha=0.75)

        if produit in parametres.index:
            ligne = parametres.loc[produit]
            if pd.notna(ligne.get("pente_par_jour")):
                jours = (serie.index - serie.index[0]).days.to_numpy(dtype="float64")
                axe.plot(
                    serie.index,
                    ligne["ordonnee_origine"] + ligne["pente_par_jour"] * jours,
                    color="#e76f51",
                    lw=1.6,
                    label=f"{ligne['derive_pct_par_mois']:+.1f} %/mois",
                )

        for _, rupture in ruptures.get(produit, pd.DataFrame()).iterrows():
            axe.axvline(rupture["date"], color="#9b2226", ls="--", lw=1.0)

        axe.set_title(produit[:44], fontsize=9)
        axe.tick_params(labelsize=7)
        axe.legend(fontsize=7, frameon=False)

    for position in range(len(produits), lignes * colonnes):
        axes[position // colonnes][position % colonnes].axis("off")

    fig.suptitle(
        "Derive de niveau : volume journalier, tendance robuste (Theil-Sen) "
        "et ruptures detectees",
        fontsize=11,
    )
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_matrice_correlation(
    correlation: pd.DataFrame,
    config: dict,
    ordre: list[str] | None = None,
    nom_fichier: str = "04b_correlations",
) -> Path:
    """Heatmap de la matrice de correlation inter-produits."""
    matrice = correlation if ordre is None else correlation.loc[ordre, ordre]
    taille = max(7, 0.34 * len(matrice))

    fig, axe = plt.subplots(figsize=(taille, taille))
    image = axe.imshow(matrice.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    axe.set_xticks(range(len(matrice)))
    axe.set_yticks(range(len(matrice)))
    axe.set_xticklabels([n[:32] for n in matrice.columns], rotation=90, fontsize=6.5)
    axe.set_yticklabels([n[:32] for n in matrice.index], fontsize=6.5)
    axe.grid(False)
    fig.colorbar(image, ax=axe, shrink=0.7, label="correlation de Spearman")
    axe.set_title("Correlation inter-produits sur volumes journaliers", fontsize=11)
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_correlation_croisee(
    courbes: dict[str, pd.DataFrame],
    cible: str,
    config: dict,
    nom_fichier: str | None = None,
) -> Path:
    """Correlation croisee entre une cible et plusieurs produits amont candidats.

    Un batch engendre mecaniquement par un produit amont produirait un PIC NET a
    un decalage donne. Une courbe plate ou diffuse infirme l'hypothese.
    """
    fig, axe = plt.subplots(figsize=(11, 5))
    for nom, courbe in courbes.items():
        axe.plot(
            courbe["decalage"],
            courbe["correlation"].astype("float64"),
            marker="o",
            ms=3,
            lw=1.1,
            label=nom[:40],
        )
    axe.axhline(0, color="black", lw=0.7)
    axe.axvline(0, color="#adb5bd", ls=":", lw=1.0)
    axe.set_xlabel("decalage en jours (positif = le produit amont precede la cible)")
    axe.set_ylabel("correlation de Spearman")
    axe.set_title(f"Correlation croisee — cible : {cible}", fontsize=11)
    axe.legend(fontsize=7, frameon=False, ncols=2)
    fig.tight_layout()
    nom_fichier = nom_fichier or f"04b_croisee_{_ardoise(cible)}"
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_effets_calendaires(
    resume: pd.DataFrame, config: dict, nom_fichier: str = "04c_effets_calendaires"
) -> Path:
    """Ratio median de chaque evenement calendaire, avec son intervalle interquartile.

    Les evenements ne sont surtout pas moyennes entre eux : la figure montre
    justement l'ecart considerable entre le plus marque et le plus neutre.
    """
    donnees = resume.sort_values("ratio_median")
    etiquettes = [
        f"{ligne['evenement']}" + (f" (J{int(ligne['rang_dans_evenement'])})"
                                   if ligne["rang_dans_evenement"] > 1 else "")
        for _, ligne in donnees.iterrows()
    ]
    positions = np.arange(len(donnees))

    fig, axe = plt.subplots(figsize=(10, max(4, 0.42 * len(donnees))))
    axe.barh(positions, donnees["ratio_median"], color="#264653", height=0.6)
    axe.hlines(
        positions,
        donnees["ratio_q25"],
        donnees["ratio_q75"],
        color="#e76f51",
        lw=2.2,
        alpha=0.85,
    )
    axe.axvline(1.0, color="#2a9d8f", ls="--", lw=1.2, label="activite normale")

    axe.set_yticks(positions)
    axe.set_yticklabels(etiquettes, fontsize=8)
    axe.set_xlabel("ratio au meme jour de semaine ordinaire")
    axe.set_title(
        "Effet de chaque evenement calendaire\n(barre = mediane, trait = intervalle interquartile)",
        fontsize=11,
    )
    axe.legend(frameon=False)
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_profils_ramadan(
    comparaison: pd.DataFrame,
    produits: list[str],
    config: dict,
    slots_ftour: tuple[int, int] | None = None,
    nom_fichier: str = "04c_profils_ramadan",
) -> Path:
    """Profil intra-journalier normalise, Ramadan contre hors Ramadan."""
    colonnes = 2
    lignes = math.ceil(len(produits) / colonnes)
    fig, axes = plt.subplots(lignes, colonnes, figsize=(14, 2.8 * lignes),
                             sharex=True, squeeze=False)

    for position, produit in enumerate(produits):
        axe = axes[position // colonnes][position % colonnes]
        sous = comparaison[comparaison["produit"] == produit].sort_values("slot")
        axe.plot(sous["slot"], sous["part_hors"], lw=1.3, color="#264653", label="hors Ramadan")
        axe.plot(sous["slot"], sous["part_ramadan"], lw=1.3, color="#e76f51", label="Ramadan")
        if slots_ftour:
            axe.axvspan(slots_ftour[0], slots_ftour[1], color="#e9c46a", alpha=0.35,
                        label="ftour")
        axe.set_title(produit[:44], fontsize=9)
        axe.set_xlim(1, 96)
        axe.set_xticks([1, 24, 48, 72, 96])
        axe.set_xticklabels(["00h", "06h", "12h", "18h", "24h"])
        axe.legend(fontsize=7, frameon=False)

    for position in range(len(produits), lignes * colonnes):
        axes[position // colonnes][position % colonnes].axis("off")

    fig.suptitle("Deformation du profil intra-journalier pendant le Ramadan", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_incidents(
    plateforme: pd.DataFrame,
    produit: pd.DataFrame,
    config: dict,
    nom_fichier: str = "04c_incidents",
) -> Path:
    """Calendrier des incidents retenus : date en abscisse, plage horaire en ordonnee."""
    fig, axe = plt.subplots(figsize=(13, 5))

    for _, ligne in plateforme.iterrows():
        axe.vlines(pd.Timestamp(ligne["date"]), ligne["slot_debut"], ligne["slot_fin"],
                   color="#9b2226", lw=4, alpha=0.85)
    for _, ligne in produit.iterrows():
        axe.vlines(pd.Timestamp(ligne["date"]), ligne["slot_debut"], ligne["slot_fin"],
                   color="#e9c46a", lw=2.2, alpha=0.9)

    axe.set_ylim(0, 97)
    axe.set_yticks([1, 24, 48, 72, 96])
    axe.set_yticklabels(["00h", "06h", "12h", "18h", "24h"])
    axe.set_ylabel("creneau de la journee")
    axe.set_title(
        "Incidents retenus — rouge : plateforme (tous produits) | jaune : produit isole",
        fontsize=11,
    )
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_comparaison_metriques(
    comparaison: pd.DataFrame, config: dict, nom_fichier: str = "04c_metriques"
) -> Path:
    """Comparaison des deux baselines sur les metriques candidates, par maille."""
    metriques = ["mae", "mase", "rmsse", "deviance_poisson", "smape",
                 "smape_part_indefinie_pct"]
    disponibles = [m for m in metriques if m in comparaison.columns]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), squeeze=False)

    for position, metrique in enumerate(disponibles):
        axe = axes[position // 3][position % 3]
        pivot = comparaison.pivot_table(
            index="maille", columns="baseline", values=metrique, aggfunc="median"
        ).reindex(["15min", "heure", "jour"])
        pivot.plot(kind="bar", ax=axe, color=["#2a9d8f", "#e76f51"], legend=(position == 0))
        axe.set_title(metrique, fontsize=9)
        axe.set_xlabel("")
        axe.tick_params(axis="x", rotation=0, labelsize=8)
        if position == 0:
            axe.legend(fontsize=7, frameon=False)

    fig.suptitle(
        "Metriques candidates par maille — medianes sur les produits\n"
        "(le MASE de la naive vaut 1 par construction)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def _ardoise(nom: str) -> str:
    """Transforme un libelle produit en fragment de nom de fichier sur."""
    import unicodedata

    sans_accent = "".join(
        c for c in unicodedata.normalize("NFKD", nom) if not unicodedata.combining(c)
    )
    return "".join(c if c.isalnum() else "_" for c in sans_accent.lower()).strip("_")[:40]


def tracer_profils_moyens_par_groupe(
    profils_moyens: dict[int, pd.DataFrame],
    effectifs: dict[int, int],
    config: dict,
    nom_fichier: str = "04a_profils_moyens_groupes",
) -> Path:
    """Profil 7x24 moyen de chaque groupe issu de la CAH."""
    groupes = sorted(profils_moyens)
    fig, axes = plt.subplots(1, len(groupes), figsize=(4 * len(groupes), 3.2), squeeze=False)

    for position, groupe in enumerate(groupes):
        axe = axes[0][position]
        axe.imshow(profils_moyens[groupe].to_numpy(), aspect="auto", cmap="magma")
        axe.set_title(f"Groupe {groupe} — {effectifs[groupe]} produits", fontsize=9)
        axe.set_yticks(range(7))
        axe.set_yticklabels(JOURS_SEMAINE, fontsize=7)
        axe.set_xticks([0, 6, 12, 18, 23])
        axe.set_xticklabels(["0h", "6h", "12h", "18h", "23h"], fontsize=7)
        axe.grid(False)

    fig.suptitle("Profil moyen normalise par groupe de la CAH", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin
