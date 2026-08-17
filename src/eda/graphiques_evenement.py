"""Figures de l'analyse exploratoire de l'evenement du 14-20 mars 2026.

Meme conventions que ``src/eda/graphiques.py`` : le style est pose par
``graphiques.configurer_style()``, les figures sont enregistrees par
``graphiques.enregistrer`` dans ``eda.figures.dossier``, et la conversion des
``Int32`` nullables en flottants est faite au trace pour que ``pd.NA`` reste un
trou dans la courbe et jamais un zero.

Regles de lecture appliquees a toutes les figures de ce module :

* une seule echelle par axe — aucun double axe y ;
* l'unite est portee par le libelle d'axe (« transactions / 15 min ») ;
* les couleurs suivent l'entite, pas son rang, et l'ordre est fixe ;
* la periode 14-20 mars est toujours signalee par la meme bande ocre.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eda import evenement_mars as ev
from src.eda.graphiques import _en_float, enregistrer

logger = logging.getLogger(__name__)

# Palette fixe : une couleur = un role, jamais un rang.
COULEUR_REEL = "#264653"
COULEUR_PREVU = "#e76f51"
COULEUR_EVENEMENT = "#e9c46a"
COULEUR_REFERENCE = "#8d99ae"
COULEUR_ACCENT = "#2a9d8f"

# Ordre fixe des periodes : la lecture avant -> pendant -> apres est chronologique.
COULEURS_PERIODE = {
    "avant": COULEUR_REFERENCE,
    "pendant": COULEUR_EVENEMENT,
    "apres": COULEUR_ACCENT,
}

UNITE = "transactions / 15 min"


def _bande_evenement(axe, avec_etiquette: bool = True) -> None:
    """Surligne la fenetre 14-20 mars sur un axe temporel."""
    debut = pd.Timestamp(ev.EVENEMENT[0])
    fin = pd.Timestamp(ev.EVENEMENT[1]) + pd.Timedelta(days=1)
    axe.axvspan(debut, fin, color=COULEUR_EVENEMENT, alpha=0.25, zorder=0)
    if avec_etiquette:
        axe.annotate(
            "14-20 mars 2026",
            xy=(debut + (fin - debut) / 2, 0.90),
            xycoords=("data", "axes fraction"),
            ha="center",
            va="top",
            fontsize=8,
            color="#7f5539",
        )


def _axe_temporel(axe, jours: int) -> None:
    """Formatage lisible de l'axe des dates selon la largeur de la fenetre."""
    if jours <= 2:
        axe.xaxis.set_major_locator(mdates.HourLocator(interval=3))
        axe.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%Hh"))
    else:
        axe.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, jours // 12)))
        axe.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    axe.tick_params(axis="x", labelsize=8)


def tracer_serie_autour_evenement(
    large: pd.DataFrame,
    pics: pd.DataFrame,
    config: dict,
    nom_fichier: str = "04d_serie_autour_evenement",
) -> Path:
    """Volume total par creneau sur la fenetre large, evenement et pics annotes.

    Une seule serie : pas de legende, le titre nomme la grandeur tracee.
    """
    fig, axe = plt.subplots(figsize=(14, 4.6))
    axe.plot(
        large["horodatage"],
        _en_float(large["nb_transactions"]),
        color=COULEUR_REEL,
        lw=1.0,
    )
    _bande_evenement(axe)

    # Marge haute reservee aux etiquettes : sans elle, elles chevauchent le titre.
    axe.set_ylim(top=float(large["nb_transactions"].max()) * 1.32)
    for rang, (_, pic) in enumerate(pics.head(3).iterrows()):
        axe.annotate(
            f"{pic['date']:%d/%m} {pic['heure']} — {int(pic['nb_transactions'])}",
            xy=(pic["horodatage"], float(pic["nb_transactions"])),
            xytext=(0, 14 + 13 * (rang % 2)),
            textcoords="offset points",
            ha="center",
            fontsize=7.5,
            color="#9b2226",
            arrowprops=dict(arrowstyle="-", color="#9b2226", lw=0.7),
        )

    jours = (large["horodatage"].max() - large["horodatage"].min()).days
    _axe_temporel(axe, jours)
    axe.set_ylabel(UNITE)
    axe.set_xlabel("date")
    axe.set_title(
        "Volume total tous produits, maille 15 minutes — 10 au 24 mars 2026\n"
        "La bande ocre marque l'episode 14-20 mars ; les trois creneaux les plus "
        "charges sont annotes",
        fontsize=11,
    )
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_zoom_evenement(
    zoom: pd.DataFrame,
    pics: pd.DataFrame,
    config: dict,
    nom_fichier: str = "04d_zoom_evenement",
) -> Path:
    """Zoom sur le 14-20 mars : le motif quotidien du pic devient visible."""
    fig, axe = plt.subplots(figsize=(14, 4.2))
    axe.plot(
        zoom["horodatage"],
        _en_float(zoom["nb_transactions"]),
        color=COULEUR_REEL,
        lw=1.1,
    )
    for _, pic in pics.iterrows():
        axe.plot(
            pic["horodatage"],
            float(pic["nb_transactions"]),
            "o",
            ms=5,
            color="#9b2226",
            zorder=3,
        )

    axe.xaxis.set_major_locator(mdates.DayLocator())
    axe.xaxis.set_major_formatter(mdates.DateFormatter("%a %d/%m"))
    axe.tick_params(axis="x", labelsize=8)
    axe.set_ylabel(UNITE)
    axe.set_xlabel("date")
    axe.set_title(
        "Zoom sur l'episode — 14 au 20 mars 2026\n"
        "Les points rouges signalent les creneaux les plus charges : un par jour, "
        "toujours au meme moment",
        fontsize=11,
    )
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_zoom_journee(
    panel_total: pd.DataFrame,
    journee: str,
    config: dict,
    nom_fichier: str = "04d_zoom_journee_pic",
) -> Path:
    """Journee entiere du pic principal, creneau par creneau."""
    bloc = panel_total[panel_total["date"] == pd.Timestamp(journee)]
    fig, axe = plt.subplots(figsize=(13, 4))
    axe.plot(
        bloc["horodatage"],
        _en_float(bloc["nb_transactions"]),
        color=COULEUR_REEL,
        lw=1.3,
        marker="o",
        ms=3,
    )
    sommet = bloc.loc[bloc["nb_transactions"].idxmax()]
    axe.annotate(
        f"{ev.libelle_creneau(sommet['slot'])} — {int(sommet['nb_transactions'])}",
        xy=(sommet["horodatage"], float(sommet["nb_transactions"])),
        xytext=(24, -6),
        textcoords="offset points",
        fontsize=9,
        color="#9b2226",
        arrowprops=dict(arrowstyle="->", color="#9b2226", lw=0.8),
    )
    axe.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    axe.xaxis.set_major_formatter(mdates.DateFormatter("%Hh"))
    axe.set_ylabel(UNITE)
    axe.set_xlabel("heure de la journee")
    axe.set_title(
        f"Journee du {pd.Timestamp(journee):%d/%m/%Y} creneau par creneau — "
        "le pic est etroit et isole",
        fontsize=11,
    )
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_distributions(
    panel,
    reference: tuple[str, str],
    config: dict,
    nom_fichier: str = "04d_distributions",
) -> Path:
    """Distribution des volumes par creneau : reference contre evenement.

    Echelle logarithmique en ordonnee : sans elle, les quelques creneaux a 1 800
    ecrasent visuellement toute la masse de la distribution.
    """
    blocs = {
        "reference": ev.serie_totale(panel, *reference),
        "evenement": ev.serie_totale(panel, *ev.EVENEMENT),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))

    bornes = np.histogram_bin_edges(
        np.concatenate(
            [b["nb_transactions"].astype("Float64").dropna().to_numpy() for b in blocs.values()]
        ),
        bins=60,
    )
    for nom, bloc in blocs.items():
        valeurs = bloc["nb_transactions"].astype("Float64").dropna()
        couleur = COULEUR_EVENEMENT if nom == "evenement" else COULEUR_REFERENCE
        axes[0].hist(valeurs, bins=bornes, color=couleur, alpha=0.65, label=nom)
    axes[0].set_yscale("log")
    axes[0].set_xlabel(UNITE)
    axes[0].set_ylabel("nombre de creneaux (echelle log)")
    axes[0].set_title("Distribution des volumes par creneau", fontsize=10)
    axes[0].legend(fontsize=8, frameon=False)

    donnees = [
        blocs["reference"]["nb_transactions"].astype("Float64").dropna(),
        blocs["evenement"]["nb_transactions"].astype("Float64").dropna(),
    ]
    boite = axes[1].boxplot(donnees, patch_artist=True, widths=0.5)
    axes[1].set_xticklabels(["reference", "14-20 mars"])
    for corps, couleur in zip(boite["boxes"], [COULEUR_REFERENCE, COULEUR_EVENEMENT]):
        corps.set_facecolor(couleur)
        corps.set_alpha(0.7)
    axes[1].set_yscale("log")
    axes[1].set_ylabel(f"{UNITE} (echelle log)")
    axes[1].set_title("Dispersion comparee", fontsize=10)

    fig.suptitle(
        "L'episode deplace-t-il toute la distribution, ou seulement sa queue ?",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_produits(
    amplification: pd.DataFrame,
    config: dict,
    n: int = 12,
    nom_fichier: str = "04d_produits",
) -> Path:
    """Volume par produit pendant l'evenement, et ecart au regime de reference.

    Deux barres horizontales plutot que treize series superposees : le classement
    est la question, pas la forme temporelle de chaque produit.
    """
    tete = amplification.head(n).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    axes[0].barh(
        tete.index,
        tete["volume_total_evenement"].astype(float),
        color=COULEUR_REFERENCE,
        height=0.68,
    )
    axes[0].set_xlabel("transactions cumulees sur les 7 jours")
    axes[0].set_title("Volume total pendant l'episode", fontsize=10)

    ecarts = tete["ecart_jour"].astype(float)
    axes[1].barh(
        tete.index,
        ecarts,
        color=[COULEUR_EVENEMENT if e > 0 else COULEUR_ACCENT for e in ecarts],
        height=0.68,
    )
    axes[1].axvline(0, color="#495057", lw=0.8)
    axes[1].set_xlabel("transactions / jour gagnees (ocre) ou perdues (vert)")
    axes[1].set_title("Ecart au regime de reference", fontsize=10)

    for axe in axes:
        axe.tick_params(axis="y", labelsize=8)
    fig.suptitle(
        f"Les {n} produits les plus concernes par l'episode du 14-20 mars 2026\n"
        "Classement par ecart de volume quotidien face a la periode de reference",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_profils_horaires(
    profils: dict[str, pd.Series],
    config: dict,
    titre: str,
    nom_fichier: str = "04d_profils_horaires",
) -> Path:
    """Profil moyen par creneau de la journee, une courbe par periode."""
    fig, axe = plt.subplots(figsize=(13, 4.2))
    for nom, profil in profils.items():
        axe.plot(
            profil.index,
            profil.to_numpy(dtype=float),
            label=nom,
            color=COULEURS_PERIODE.get(nom, COULEUR_REEL),
            lw=1.6,
        )
    axe.set_xticks([1, 25, 49, 73, 96])
    axe.set_xticklabels(["00:00", "06:00", "12:00", "18:00", "23:45"])
    axe.set_xlabel("creneau de la journee")
    axe.set_ylabel(f"{UNITE} (moyenne sur les jours de la periode)")
    axe.set_title(titre, fontsize=11)
    axe.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_heatmap(
    matrice: pd.DataFrame,
    config: dict,
    titre: str,
    nom_fichier: str,
) -> Path:
    """Heatmap jours x creneaux — magnitude, donc une seule teinte clair -> fonce."""
    fig, axe = plt.subplots(figsize=(14, max(3.0, 0.30 * len(matrice) + 1.6)))
    image = axe.imshow(
        matrice.to_numpy(dtype=float),
        aspect="auto",
        cmap="YlOrBr",
        interpolation="nearest",
    )
    axe.set_yticks(range(len(matrice)))
    axe.set_yticklabels([d.strftime("%a %d/%m") for d in matrice.index], fontsize=8)
    creneaux = [1, 25, 49, 73, 96]
    positions = [matrice.columns.get_loc(c) for c in creneaux if c in matrice.columns]
    axe.set_xticks(positions)
    axe.set_xticklabels(["00:00", "06:00", "12:00", "18:00", "23:45"][: len(positions)])
    axe.set_xlabel("creneau de la journee")
    axe.set_title(titre, fontsize=11)
    barre = fig.colorbar(image, ax=axe, pad=0.01)
    barre.set_label(UNITE, fontsize=8)
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_regularite(
    profils: dict[str, pd.DataFrame],
    config: dict,
    titre: str,
    nom_fichier: str = "04d_regularite",
) -> Path:
    """Serie quotidienne d'un creneau sur tout l'historique, un panneau par produit.

    Petits multiples plutot qu'une superposition : les deux produits n'ont pas du
    tout la meme amplitude, et les superposer masquerait le plus petit.
    """
    fig, axes = plt.subplots(
        len(profils), 1, figsize=(14, 2.6 * len(profils) + 1.0), sharex=True, squeeze=False
    )
    for position, (nom, profil) in enumerate(profils.items()):
        axe = axes[position][0]
        axe.plot(
            profil["date"],
            _en_float(profil["nb_transactions"]),
            color=COULEUR_REEL,
            lw=0.9,
        )
        _bande_evenement(axe, avec_etiquette=(position == 0))
        axe.set_ylabel(nom, fontsize=8)
    axes[-1][0].set_xlabel("date")
    axes[-1][0].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1][0].xaxis.set_major_formatter(mdates.DateFormatter("%m/%y"))
    fig.suptitle(titre, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_features_autour_pic(
    bloc: pd.DataFrame,
    colonnes: list[str],
    config: dict,
    titre: str,
    nom_fichier: str = "04d_features_autour_pic",
) -> Path:
    """Reel et variables d'historique sur une fenetre autour du pic.

    Toutes les series sont dans la meme unite (des transactions) : un seul axe y,
    jamais deux echelles.
    """
    styles = {
        "nb_transactions": dict(color=COULEUR_REEL, lw=1.8, zorder=5),
        "lag_1": dict(color=COULEUR_PREVU, lw=1.1, ls="--"),
        "lag_2": dict(color="#f4a261", lw=1.0, ls=":"),
        "moy_4": dict(color=COULEUR_ACCENT, lw=1.2),
        "lag_96": dict(color="#8338ec", lw=1.0, ls="-."),
        "lag_672": dict(color="#6c757d", lw=1.0, ls=(0, (3, 2))),
    }
    etiquettes = {
        "nb_transactions": "reel (t)",
        "lag_1": "lag_1 (t-15 min)",
        "lag_2": "lag_2 (t-30 min)",
        "moy_4": "moy_4 (derniere heure)",
        "lag_96": "lag_96 (meme creneau, veille)",
        "lag_672": "lag_672 (meme creneau, 7 j avant)",
    }
    fig, axe = plt.subplots(figsize=(14, 4.4))
    for colonne in colonnes:
        if colonne not in bloc.columns:
            continue
        axe.plot(
            bloc["horodatage"],
            bloc[colonne].astype("Float64").to_numpy(dtype=float, na_value=np.nan),
            label=etiquettes.get(colonne, colonne),
            **styles.get(colonne, dict(lw=1.0)),
        )
    axe.xaxis.set_major_locator(mdates.HourLocator(interval=6))
    axe.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%Hh"))
    axe.tick_params(axis="x", labelsize=8)
    axe.set_ylabel(UNITE)
    axe.set_xlabel("date et heure")
    axe.set_title(titre, fontsize=11)
    axe.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_reel_vs_prevu(
    bloc: pd.DataFrame,
    config: dict,
    titre: str,
    nom_fichier: str = "04d_reel_vs_prevu",
) -> Path:
    """Reel contre prevu B0 et erreur signee, sur deux panneaux empiles.

    Deux panneaux plutot qu'un double axe : les deux grandeurs partagent l'unite
    mais pas l'amplitude, et un axe unique par panneau reste lisible.
    """
    fig, axes = plt.subplots(
        2, 1, figsize=(14, 6.4), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    axes[0].plot(
        bloc["horodatage"], bloc["reel"].astype(float), color=COULEUR_REEL,
        lw=1.4, label="reel",
    )
    axes[0].plot(
        bloc["horodatage"], bloc["prevu"].astype(float), color=COULEUR_PREVU,
        lw=1.2, label="prevu (B0 LightGBM Poisson)",
    )
    axes[0].set_ylabel(UNITE)
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].set_title(titre, fontsize=11)

    erreur = bloc["erreur"].astype(float)
    axes[1].fill_between(
        bloc["horodatage"], erreur, 0,
        where=(erreur >= 0), color=COULEUR_PREVU, alpha=0.65, label="surestimation",
    )
    axes[1].fill_between(
        bloc["horodatage"], erreur, 0,
        where=(erreur < 0), color=COULEUR_ACCENT, alpha=0.65, label="sous-estimation",
    )
    axes[1].axhline(0, color="#495057", lw=0.8)
    axes[1].set_ylabel("erreur = prevu - reel")
    axes[1].set_xlabel("date et heure")
    axes[1].legend(fontsize=8, frameon=False, ncol=2)
    axes[1].xaxis.set_major_locator(mdates.DayLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    axes[1].tick_params(axis="x", labelsize=8)

    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin


def tracer_erreur_par_axe(
    par_jour: pd.DataFrame,
    par_creneau: pd.DataFrame,
    config: dict,
    nom_fichier: str = "04d_erreur_par_axe",
) -> Path:
    """MAE et biais par jour, puis MAE par creneau de la journee."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.4))

    dates = [d.strftime("%d/%m") for d in par_jour.index]
    largeur = 0.4
    positions = np.arange(len(par_jour))
    axes[0].bar(
        positions - largeur / 2, par_jour["mae"].astype(float), largeur,
        color=COULEUR_REFERENCE, label="MAE",
    )
    axes[0].bar(
        positions + largeur / 2, par_jour["biais"].astype(float), largeur,
        color=COULEUR_EVENEMENT, label="biais moyen",
    )
    axes[0].axhline(0, color="#495057", lw=0.8)
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(dates, fontsize=8)
    axes[0].set_ylabel("transactions / 15 min")
    axes[0].set_title(
        "Erreur du modele de reference par journee (10 au 24 mars 2026)", fontsize=10
    )
    axes[0].legend(fontsize=8, frameon=False)

    for nom, groupe in par_creneau.groupby("dans_evenement"):
        etiquette = "14-20 mars" if nom else "hors episode"
        couleur = COULEUR_EVENEMENT if nom else COULEUR_REFERENCE
        serie = groupe.reset_index().set_index("slot")["mae"]
        axes[1].plot(serie.index, serie.to_numpy(dtype=float),
                     label=etiquette, color=couleur, lw=1.5)
    axes[1].set_xticks([1, 25, 49, 73, 96])
    axes[1].set_xticklabels(["00:00", "06:00", "12:00", "18:00", "23:45"])
    axes[1].set_xlabel("creneau de la journee")
    axes[1].set_ylabel("MAE")
    axes[1].set_title("MAE par creneau de la journee", fontsize=10)
    axes[1].legend(fontsize=8, frameon=False)

    fig.tight_layout()
    chemin = enregistrer(fig, nom_fichier, config)
    plt.close(fig)
    return chemin
