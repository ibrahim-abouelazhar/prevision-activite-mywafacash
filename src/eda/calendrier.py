"""Effets calendaires (plan de travail 4.7).

Mesure l'effet de chaque evenement du referentiel `data/calendar/` sur le volume
d'activite, **sur toutes ses occurrences** de l'historique.

Principe de mesure
------------------
Tout est exprime en **RATIO** au volume median du meme jour de semaine sur une
fenetre de reference proche, jamais en difference : les produits vont de 1 a
2,1 millions de transactions, une difference absolue n'aurait aucun sens
comparable d'un produit a l'autre.

La fenetre de reference exclut les journees elles-memes calendaires (feries,
Aids, Ramadan, bascules horaires) : comparer un jour ferie a une moyenne qui
contient d'autres jours feries diluerait l'effet mesure.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

JOURS_SEMAINE = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]

# Coordonnees de Casablanca, place de reference pour l'heure du ftour.
LATITUDE_CASABLANCA = 33.5731
LONGITUDE_CASABLANCA = -7.5898


# --- Referentiel : mise a plat jour par jour --------------------------------


def jours_du_referentiel(referentiel: pd.DataFrame) -> pd.DataFrame:
    """Deplie le referentiel (intervalles) en une ligne par JOUR concerne.

    Chaque ligne porte le nom de l'evenement, son type, son origine, et le rang
    du jour dans l'evenement (1 pour le premier jour d'un Aid, 2 pour le second).
    """
    lignes = []
    for _, evenement in referentiel.iterrows():
        dates = pd.date_range(evenement["date_debut"], evenement["date_fin"], freq="D")
        for rang, date in enumerate(dates, start=1):
            lignes.append(
                {
                    "date": date,
                    "nom": evenement["nom"],
                    "type": evenement["type"],
                    "origine": evenement["origine"],
                    "rang_dans_evenement": rang,
                    "duree_evenement": len(dates),
                    "annee": date.year,
                }
            )
    # Les colonnes sont declarees explicitement : sans cela, un referentiel vide
    # produirait un DataFrame sans schema, et tout filtre en aval leverait un
    # KeyError plutot que de renvoyer un resultat vide.
    colonnes = ["date", "nom", "type", "origine", "rang_dans_evenement",
                "duree_evenement", "annee"]
    table = pd.DataFrame(lignes, columns=colonnes)
    table["date"] = pd.to_datetime(table["date"])
    return table


def marquer_contexte_calendaire(
    volumes_jour: pd.Series | pd.DataFrame,
    referentiel: pd.DataFrame,
    journees_bascule: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Table date x contexte calendaire, base de tous les calculs de la 4.7.

    Colonnes produites : ``jour_semaine``, ``est_ferie``, ``est_ramadan``,
    ``est_veille_ferie``, ``est_lendemain_ferie``, ``est_bascule``,
    ``nom_evenement``, et ``est_reference`` (journee « ordinaire », utilisable
    comme reference).
    """
    # Series et DataFrame exposent tous deux `.index` : la fonction accepte donc
    # indifferemment un volume total ou une table produit par produit.
    contexte = pd.DataFrame(index=pd.DatetimeIndex(volumes_jour.index).sort_values())
    contexte.index.name = "date"

    deplie = jours_du_referentiel(referentiel)
    feries = set(deplie.loc[deplie["type"] == "ferie_chome", "date"])
    periodes = set(deplie.loc[deplie["type"] == "periode", "date"])

    noms = (
        deplie[deplie["type"] == "ferie_chome"]
        .drop_duplicates("date")
        .set_index("date")["nom"]
    )

    contexte["jour_semaine"] = contexte.index.dayofweek
    contexte["est_ferie"] = contexte.index.isin(feries)
    contexte["est_ramadan"] = contexte.index.isin(periodes)
    contexte["nom_evenement"] = contexte.index.map(noms).astype("object")

    veilles = {d - pd.Timedelta(days=1) for d in feries}
    lendemains = {d + pd.Timedelta(days=1) for d in feries}
    contexte["est_veille_ferie"] = contexte.index.isin(veilles) & ~contexte["est_ferie"]
    contexte["est_lendemain_ferie"] = contexte.index.isin(lendemains) & ~contexte["est_ferie"]

    bascules = pd.DatetimeIndex([]) if journees_bascule is None else journees_bascule
    contexte["est_bascule"] = contexte.index.isin(bascules)

    # Une journee de reference est ordinaire a tout point de vue : ni feriee, ni
    # sa veille, ni son lendemain, ni en Ramadan, ni en bascule horaire.
    contexte["est_reference"] = ~(
        contexte["est_ferie"]
        | contexte["est_ramadan"]
        | contexte["est_veille_ferie"]
        | contexte["est_lendemain_ferie"]
        | contexte["est_bascule"]
    )

    logger.info(
        "Contexte calendaire : %d jours dont %d feries, %d en Ramadan, %d de reference",
        len(contexte),
        int(contexte["est_ferie"].sum()),
        int(contexte["est_ramadan"].sum()),
        int(contexte["est_reference"].sum()),
    )
    return contexte


# --- Effet jour de semaine ---------------------------------------------------


def effet_jour_semaine(
    volumes_jour: pd.DataFrame, contexte: pd.DataFrame, produits: list[str] | None = None
) -> pd.DataFrame:
    """Ratio du volume median de chaque jour de semaine a la mediane globale.

    C'est la REFERENCE a laquelle tous les autres effets se comparent : un
    ferie qui tombe un dimanche doit etre juge par rapport aux autres dimanches,
    pas par rapport a la semaine entiere.

    Calcule sur les seules journees de reference (hors ferie, Ramadan, veille,
    lendemain et bascule).
    """
    produits = produits or list(volumes_jour.columns)
    ordinaires = contexte[contexte["est_reference"]].index
    base = volumes_jour.loc[volumes_jour.index.isin(ordinaires), produits]
    jours = contexte.loc[base.index, "jour_semaine"]

    lignes = []
    for produit in produits:
        serie = base[produit]
        mediane_globale = float(serie.median())
        for numero, libelle in enumerate(JOURS_SEMAINE):
            valeurs = serie[jours == numero]
            lignes.append(
                {
                    "produit": produit,
                    "jour_semaine": numero,
                    "libelle": libelle,
                    "volume_median": float(valeurs.median()) if len(valeurs) else np.nan,
                    "nb_jours": len(valeurs),
                    "ratio": (
                        round(float(valeurs.median()) / mediane_globale, 4)
                        if mediane_globale > 0 and len(valeurs)
                        else np.nan
                    ),
                }
            )
    return pd.DataFrame(lignes)


# --- Effet d'un jour particulier ---------------------------------------------


def ratio_au_meme_jour_semaine(
    serie: pd.Series,
    date: pd.Timestamp,
    contexte: pd.DataFrame,
    nb_references: int = 8,
    fenetre_semaines: int = 6,
) -> dict:
    """Ratio du volume d'une date au volume median des memes jours de semaine voisins.

    Les references sont prises parmi les journees ORDINAIRES uniquement, dans une
    fenetre de +/- ``fenetre_semaines`` semaines autour de la date, et limitees
    aux ``nb_references`` plus proches.
    """
    if date not in serie.index:
        return {"volume": np.nan, "reference": np.nan, "ratio": np.nan, "nb_references": 0}

    jour = date.dayofweek
    candidats = contexte[
        contexte["est_reference"]
        & (contexte["jour_semaine"] == jour)
        & (contexte.index >= date - pd.Timedelta(weeks=fenetre_semaines))
        & (contexte.index <= date + pd.Timedelta(weeks=fenetre_semaines))
    ].index
    candidats = [d for d in candidats if d in serie.index and d != date]
    if not candidats:
        return {"volume": float(serie[date]), "reference": np.nan, "ratio": np.nan,
                "nb_references": 0}

    proches = sorted(candidats, key=lambda d: abs((d - date).days))[:nb_references]
    reference = float(serie.loc[proches].median())
    volume = float(serie[date])
    return {
        "volume": volume,
        "reference": reference,
        "ratio": round(volume / reference, 4) if reference > 0 else np.nan,
        "nb_references": len(proches),
    }


def effet_par_evenement(
    volumes_jour: pd.DataFrame,
    contexte: pd.DataFrame,
    referentiel: pd.DataFrame,
    produits: list[str] | None = None,
    types: tuple[str, ...] = ("ferie_chome",),
) -> pd.DataFrame:
    """Effet de CHAQUE evenement, occurrence par occurrence et jour par jour.

    Les evenements ne sont surtout pas moyennes entre eux : la Fete du Trone et
    le Nouvel An n'ont aucune raison de produire le meme effet.
    """
    produits = produits or list(volumes_jour.columns)
    deplie = jours_du_referentiel(referentiel)
    deplie = deplie[deplie["type"].isin(types)]
    deplie = deplie[deplie["date"].isin(volumes_jour.index)]

    lignes = []
    for _, jour in deplie.iterrows():
        for produit in produits:
            mesure = ratio_au_meme_jour_semaine(volumes_jour[produit], jour["date"], contexte)
            lignes.append(
                {
                    "produit": produit,
                    "evenement": jour["nom"],
                    "date": jour["date"],
                    "annee": jour["annee"],
                    "jour_semaine": JOURS_SEMAINE[jour["date"].dayofweek],
                    "rang_dans_evenement": jour["rang_dans_evenement"],
                    **mesure,
                }
            )
    return pd.DataFrame(lignes)


def resume_par_evenement(effets: pd.DataFrame, min_references: int = 3) -> pd.DataFrame:
    """Agrege les effets par evenement et rang, sur toutes les occurrences.

    La mediane des ratios est preferee a leur moyenne : un seul produit au
    comportement extreme ne doit pas dicter l'effet mesure.
    """
    exploitables = effets[effets["nb_references"] >= min_references].dropna(subset=["ratio"])
    resume = (
        exploitables.groupby(["evenement", "rang_dans_evenement"], as_index=False)
        .agg(
            ratio_median=("ratio", "median"),
            ratio_q25=("ratio", lambda s: s.quantile(0.25)),
            ratio_q75=("ratio", lambda s: s.quantile(0.75)),
            nb_mesures=("ratio", "size"),
            nb_occurrences=("date", "nunique"),
        )
        .sort_values("ratio_median")
    )
    for colonne in ("ratio_median", "ratio_q25", "ratio_q75"):
        resume[colonne] = resume[colonne].round(4)
    return resume


def effet_veilles_et_lendemains(
    volumes_jour: pd.DataFrame,
    contexte: pd.DataFrame,
    produits: list[str] | None = None,
) -> pd.DataFrame:
    """Effet des veilles et lendemains de ferie, et detection des ponts.

    Un ferie accole au week-end (vendredi ou lundi) cree un « pont » dont
    l'effet est souvent plus marque que le ferie lui-meme.
    """
    produits = produits or list(volumes_jour.columns)
    lignes = []
    for categorie, masque in (
        ("veille", contexte["est_veille_ferie"]),
        ("lendemain", contexte["est_lendemain_ferie"]),
    ):
        for date in contexte[masque].index:
            # Un pont : le ferie voisin tombe un vendredi ou un lundi, donc
            # accole au week-end.
            voisin = (
                date + pd.Timedelta(days=1) if categorie == "veille"
                else date - pd.Timedelta(days=1)
            )
            est_pont = voisin.dayofweek in (0, 4)
            for produit in produits:
                mesure = ratio_au_meme_jour_semaine(volumes_jour[produit], date, contexte)
                lignes.append(
                    {
                        "produit": produit,
                        "categorie": categorie,
                        "date": date,
                        "jour_semaine": JOURS_SEMAINE[date.dayofweek],
                        "ferie_voisin": contexte.loc[voisin, "nom_evenement"]
                        if voisin in contexte.index else None,
                        "est_pont": est_pont,
                        **mesure,
                    }
                )
    return pd.DataFrame(lignes)


# --- Ramadan : niveau et forme ------------------------------------------------


def effet_ramadan_niveau(
    volumes_jour: pd.DataFrame,
    contexte: pd.DataFrame,
    referentiel: pd.DataFrame,
    produits: list[str] | None = None,
) -> pd.DataFrame:
    """Effet de NIVEAU du Ramadan, jour par jour et par semaine du mois.

    Deux questions distinctes : le volume monte-t-il ou baisse-t-il pendant le
    mois, et cet effet evolue-t-il au fil des semaines (la derniere semaine
    avant l'Aid etant traditionnellement la plus active) ?
    """
    produits = produits or list(volumes_jour.columns)
    ramadans = referentiel[
        (referentiel["nom"] == "Ramadan") & (referentiel["type"] == "periode")
    ]

    lignes = []
    for _, periode in ramadans.iterrows():
        dates = pd.date_range(periode["date_debut"], periode["date_fin"], freq="D")
        for rang, date in enumerate(dates, start=1):
            if date not in volumes_jour.index:
                continue
            semaine = min((rang - 1) // 7 + 1, 5)
            for produit in produits:
                mesure = ratio_au_meme_jour_semaine(volumes_jour[produit], date, contexte)
                lignes.append(
                    {
                        "produit": produit,
                        "annee": date.year,
                        "date": date,
                        "jour_de_ramadan": rang,
                        "semaine_de_ramadan": semaine,
                        "jour_semaine": JOURS_SEMAINE[date.dayofweek],
                        **mesure,
                    }
                )
    return pd.DataFrame(lignes)


def profil_intra_journalier(
    panel: pd.DataFrame, dates: pd.DatetimeIndex, produits: list[str], normaliser: bool = True
) -> pd.DataFrame:
    """Profil moyen par creneau (1 a 96) sur un ensemble de dates donne.

    ``normaliser`` divise chaque profil par son total : la FORME devient alors
    comparable entre deux periodes de niveaux differents, ce qui est exactement
    ce qu'on veut pour opposer Ramadan et hors Ramadan.
    """
    sous = panel[panel["date"].isin(dates) & panel["produit"].astype(str).isin(produits)]
    profil = (
        sous.groupby([sous["produit"].astype(str), "slot"], observed=True)["nb_transactions"]
        .mean()
        .rename("volume_moyen")
        .reset_index()
    )
    profil.columns = ["produit", "slot", "volume_moyen"]
    if normaliser:
        totaux = profil.groupby("produit")["volume_moyen"].transform("sum")
        profil["part"] = profil["volume_moyen"] / totaux.replace(0, np.nan)
    return profil


def comparer_profils_ramadan(
    panel: pd.DataFrame, contexte: pd.DataFrame, produits: list[str]
) -> pd.DataFrame:
    """Compare la FORME du profil intra-journalier, Ramadan contre hors Ramadan."""
    dates_ramadan = contexte[contexte["est_ramadan"]].index
    dates_ordinaires = contexte[contexte["est_reference"]].index

    pendant = profil_intra_journalier(panel, dates_ramadan, produits).rename(
        columns={"volume_moyen": "volume_ramadan", "part": "part_ramadan"}
    )
    hors = profil_intra_journalier(panel, dates_ordinaires, produits).rename(
        columns={"volume_moyen": "volume_hors", "part": "part_hors"}
    )
    fusion = pendant.merge(hors, on=["produit", "slot"])
    fusion["ecart_part"] = fusion["part_ramadan"] - fusion["part_hors"]
    fusion["heure"] = (fusion["slot"] - 1) * 15 // 60
    return fusion


def deformation_du_profil(comparaison: pd.DataFrame) -> pd.DataFrame:
    """Quantifie la deformation du profil par produit.

    ``distance_l1`` est la moitie de la somme des ecarts absolus de parts : elle
    s'interprete directement comme **la part du volume qui a change de creneau**
    entre les deux periodes. 0 = profil identique, 1 = profils disjoints.
    """
    lignes = []
    for produit, groupe in comparaison.groupby("produit"):
        ecarts = groupe["ecart_part"].fillna(0)
        lignes.append(
            {
                "produit": produit,
                "distance_l1": round(float(ecarts.abs().sum()) / 2, 4),
                "correlation_profils": round(
                    float(groupe["part_ramadan"].corr(groupe["part_hors"])), 4
                ),
                "creneau_gain_max": int(groupe.loc[ecarts.idxmax(), "slot"]),
                "creneau_perte_max": int(groupe.loc[ecarts.idxmin(), "slot"]),
            }
        )
    return pd.DataFrame(lignes).sort_values("distance_l1", ascending=False)


# --- Alignement sur le ftour --------------------------------------------------


def heure_coucher_soleil(
    date: pd.Timestamp,
    latitude: float = LATITUDE_CASABLANCA,
    longitude: float = LONGITUDE_CASABLANCA,
) -> float:
    """Heure UTC du coucher du soleil, en heures decimales (algorithme NOAA).

    Le ftour (rupture du jeune) intervient au coucher du soleil. Cette heure se
    decale d'environ une minute par jour au fil du mois de Ramadan — un simple
    indicateur binaire « Ramadan » ne peut donc pas capter un comportement qui
    s'y aligne.

    Le Maroc etant a **GMT+0 pendant le Ramadan**, l'heure UTC renvoyee ici est
    directement l'heure murale des donnees sur cette periode.
    """
    jour_annee = date.dayofyear
    gamma = 2 * np.pi / 365 * (jour_annee - 1 + 0.5)

    # Equation du temps (minutes) et declinaison solaire (radians).
    equation = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.040849 * np.sin(2 * gamma)
    )
    declinaison = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.00148 * np.sin(3 * gamma)
    )

    lat = np.radians(latitude)
    # Zenith de 90,833 degres : inclut la refraction atmospherique et le rayon
    # apparent du disque solaire, convention standard pour le coucher.
    cos_angle = (
        np.cos(np.radians(90.833)) / (np.cos(lat) * np.cos(declinaison))
        - np.tan(lat) * np.tan(declinaison)
    )
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle_horaire = np.degrees(np.arccos(cos_angle))

    # Convention NOAA, longitude positive vers l'EST :
    #   lever   = 720 - 4 * (longitude + angle_horaire) - equation
    #   coucher = 720 - 4 * (longitude - angle_horaire) - equation
    # Le signe de l'angle horaire est ce qui distingue les deux : l'inverser
    # renverrait l'heure du lever, soit environ 12 heures d'erreur.
    minutes_utc = 720 - 4 * (longitude - angle_horaire) - equation
    return float(minutes_utc) / 60.0


def table_ftour(dates: pd.DatetimeIndex, slots_par_jour: int = 96) -> pd.DataFrame:
    """Heure et creneau du ftour pour chaque date."""
    lignes = []
    for date in dates:
        heure = heure_coucher_soleil(date)
        lignes.append(
            {
                "date": date,
                "heure_ftour": round(heure, 4),
                "slot_ftour": int(heure * slots_par_jour / 24) + 1,
            }
        )
    return pd.DataFrame(lignes)


def profils_ramadan_alignes(
    panel: pd.DataFrame, dates_ramadan: pd.DatetimeIndex, produit: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Profils journaliers du Ramadan, indexes sur l'heure murale puis sur le ftour.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        Deux matrices ``jour x position``, normalisees par jour (chaque ligne
        somme a 1) pour que seule la FORME soit comparee.
    """
    sous = panel[
        panel["date"].isin(dates_ramadan) & (panel["produit"].astype(str) == produit)
    ][["date", "slot", "nb_transactions"]].copy()
    sous["valeur"] = sous["nb_transactions"].astype("Float64").astype("float64")

    ftour = table_ftour(pd.DatetimeIndex(sorted(sous["date"].unique())))
    sous = sous.merge(ftour, on="date")
    # Position relative au ftour, en creneaux de 15 minutes.
    sous["decalage_ftour"] = sous["slot"] - sous["slot_ftour"]

    mural = sous.pivot_table(index="date", columns="slot", values="valeur", aggfunc="sum")
    aligne = sous.pivot_table(
        index="date", columns="decalage_ftour", values="valeur", aggfunc="sum"
    )

    def _normaliser(matrice: pd.DataFrame) -> pd.DataFrame:
        totaux = matrice.sum(axis=1).replace(0, np.nan)
        return matrice.div(totaux, axis=0)

    return _normaliser(mural), _normaliser(aligne)


def dispersion_du_profil(matrice: pd.DataFrame) -> dict:
    """Dispersion des profils journaliers autour de leur profil moyen.

    Mesure : somme des variances inter-journalieres, position par position. Plus
    elle est faible, plus les journees se ressemblent une fois alignees — donc
    plus l'indexation choisie « resserre » le profil.

    Seules les positions couvertes par au moins la moitie des journees sont
    retenues : l'alignement sur le ftour decale les bords, et comparer des
    positions vides fausserait le total.
    """
    couverture = matrice.notna().sum(axis=0)
    retenues = couverture[couverture >= len(matrice) / 2].index
    restreinte = matrice[retenues]

    variances = restreinte.var(axis=0, ddof=1)
    return {
        "positions_retenues": len(retenues),
        "variance_totale": float(variances.sum()),
        "variance_moyenne": float(variances.mean()),
        "nb_jours": len(matrice),
    }


def test_alignement_ftour(
    panel: pd.DataFrame, contexte: pd.DataFrame, produits: list[str]
) -> pd.DataFrame:
    """Compare l'indexation sur l'heure murale a l'indexation sur le ftour.

    Si l'alignement sur le ftour reduit nettement la dispersion inter-journaliere
    du profil, c'est qu'une variable « heures avant/apres le ftour » capte un
    comportement qu'un indicateur binaire « Ramadan » ne peut pas capter — et
    qu'elle merite d'etre construite a l'etape 5.4.
    """
    dates_ramadan = contexte[contexte["est_ramadan"]].index
    lignes = []
    for produit in produits:
        mural, aligne = profils_ramadan_alignes(panel, dates_ramadan, produit)
        mesure_murale = dispersion_du_profil(mural)
        mesure_alignee = dispersion_du_profil(aligne)
        gain = (
            100 * (1 - mesure_alignee["variance_totale"] / mesure_murale["variance_totale"])
            if mesure_murale["variance_totale"] > 0
            else np.nan
        )
        lignes.append(
            {
                "produit": produit,
                "nb_jours_ramadan": mesure_murale["nb_jours"],
                "variance_heure_murale": round(mesure_murale["variance_totale"], 8),
                "variance_alignee_ftour": round(mesure_alignee["variance_totale"], 8),
                "positions_murale": mesure_murale["positions_retenues"],
                "positions_alignee": mesure_alignee["positions_retenues"],
                "gain_pct": round(float(gain), 2) if np.isfinite(gain) else np.nan,
            }
        )

    resultat = pd.DataFrame(lignes).sort_values("gain_pct", ascending=False)
    logger.info(
        "Test d'alignement sur le ftour : gain median de %.1f %% sur %d produits",
        resultat["gain_pct"].median(),
        len(resultat),
    )
    return resultat
