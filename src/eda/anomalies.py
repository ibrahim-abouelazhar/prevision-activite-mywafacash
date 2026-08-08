"""Identification des periodes suspectes (plan de travail 4.9).

Produit les entrees de ``anomalies.periodes_suspectes``, aujourd'hui vide dans
``config/config.yaml``.

Principe : travailler sur le **RESIDU**
---------------------------------------
La detection porte sur l'ecart au profil attendu (intra-journalier x jour de
semaine), pas sur la serie brute. Une chute de volume un jour d'Aid n'est pas
une anomalie : c'est du signal deja explique par le calendrier, et c'est
precisement ce que le modele doit apprendre.

Trois regles imperatives
------------------------
1. **La fenetre la plus etroite possible.** Un masque declare a la journee pour
   un incident de deux heures detruit 88 creneaux exploitables.
2. **Ne jamais masquer un phenomene metier reel** — jour ferie creux, produit en
   fin de vie, produit naissant, effet Ramadan. Le masque est reserve aux
   incidents TECHNIQUES.
3. **Rapporter la part de creneaux masques.** Le CDC section 4.3 prevoit que les
   creneaux masques sont exclus du calcul d'erreur : un masque trop large
   embellit donc mecaniquement les metriques en retirant du denominateur les
   periodes difficiles.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def profil_attendu(
    panel: pd.DataFrame, contexte: pd.DataFrame, produits: list[str] | None = None
) -> pd.DataFrame:
    """Volume median attendu par (produit, jour de semaine, creneau, Ramadan).

    Le Ramadan a son PROPRE profil attendu, distinct du profil ordinaire. Sans
    cette distinction, l'effondrement d'activite a l'heure du ftour — un
    comportement metier parfaitement normal, observe chaque soir du mois — serait
    detecte comme une panne. Le Ramadan compte 58 journees dans l'historique,
    assez pour estimer un profil propre.

    Les jours FERIES sont en revanche exclus du calcul et traites par un simple
    drapeau (:func:`verifier_non_calendaire`) : avec 25 journees reparties sur
    16 evenements distincts, il n'y a pas de quoi estimer un profil par ferie.

    La mediane est preferee a la moyenne : elle resiste aux pics de batch et aux
    journees d'incident deja presentes dans l'historique.
    """
    utilisables = contexte[contexte["est_reference"] | contexte["est_ramadan"]].index
    sous = panel[panel["date"].isin(utilisables)].copy()
    if produits is not None:
        sous = sous[sous["produit"].astype(str).isin(produits)]
    sous["est_ramadan"] = sous["date"].isin(contexte[contexte["est_ramadan"]].index)

    attendu = (
        sous.groupby(
            [sous["produit"].astype(str), "jour_semaine", "slot", "est_ramadan"],
            observed=True,
        )["nb_transactions"]
        .median()
        .rename("attendu")
        .reset_index()
    )
    attendu.columns = ["produit", "jour_semaine", "slot", "est_ramadan", "attendu"]
    attendu["attendu"] = attendu["attendu"].astype("Float64").astype("float64")
    logger.info(
        "Profil attendu : %d combinaisons sur %d journees (dont %d de Ramadan)",
        len(attendu),
        len(utilisables),
        int(contexte["est_ramadan"].sum()),
    )
    return attendu


def detecter_journees_blanches(
    panel: pd.DataFrame,
    attendu: pd.DataFrame,
    contexte: pd.DataFrame,
    seuil_ratio: float = 0.15,
) -> pd.DataFrame:
    """Journees dont le volume total s'effondre par rapport a l'attendu.

    Complement indispensable a la detection par creneau : lors d'une coupure de
    24 heures, les creneaux nocturnes ne comptent pas assez de produits
    « detectables » pour declencher la detection fine, et l'incident ne serait
    masque que partiellement. Pour une panne d'une journee entiere, la fenetre
    la plus etroite EST la journee.

    Les journees a explication calendaire (ferie, veille, lendemain) sont
    exclues : leur creux est du signal.
    """
    travail = panel[["produit", "date", "slot", "jour_semaine", "nb_transactions"]].copy()
    travail["produit"] = travail["produit"].astype(str)
    travail["est_ramadan"] = travail["date"].isin(contexte[contexte["est_ramadan"]].index)
    travail["observe"] = travail["nb_transactions"].astype("Float64").astype("float64")
    travail = travail.merge(
        attendu, on=["produit", "jour_semaine", "slot", "est_ramadan"], how="left"
    )

    par_jour = travail.groupby("date").agg(
        observe=("observe", "sum"), attendu=("attendu", "sum")
    )
    par_jour["ratio"] = (par_jour["observe"] / par_jour["attendu"].replace(0, np.nan)).round(4)

    infos = contexte.reindex(par_jour.index)
    calendaire = (
        infos["est_ferie"] | infos["est_veille_ferie"] | infos["est_lendemain_ferie"]
    ).fillna(False)

    blanches = par_jour[(par_jour["ratio"] < seuil_ratio) & ~calendaire.to_numpy()]
    logger.info(
        "%d journee(s) blanche(s) (volume < %.0f %% de l'attendu)",
        len(blanches),
        100 * seuil_ratio,
    )
    return blanches.reset_index()


def creneaux_eteints(
    panel: pd.DataFrame,
    attendu: pd.DataFrame,
    seuil_attendu: float = 5.0,
    seuil_effondrement: float = 0.0,
    contexte: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Creneaux dont le volume s'effondre par rapport a ce qui etait attendu.

    Parameters
    ----------
    seuil_attendu : float
        Volume attendu minimal pour qu'un creneau soit DETECTABLE. En dessous,
        un zero observe est indiscernable du fonctionnement normal d'un produit
        creux — le detecter serait du bruit.
    seuil_effondrement : float
        Volume observe au-dela duquel le creneau n'est plus considere comme
        eteint. ``0.0`` ne retient que les creneaux strictement vides.
    """
    travail = panel[["produit", "date", "slot", "jour_semaine", "nb_transactions"]].copy()
    travail["produit"] = travail["produit"].astype(str)
    travail["observe"] = travail["nb_transactions"].astype("Float64").astype("float64")
    if "est_ramadan" in attendu.columns:
        if contexte is None:
            raise ValueError(
                "Le profil attendu distingue le Ramadan : passez `contexte` pour "
                "que chaque journee soit comparee au bon profil."
            )
        travail["est_ramadan"] = travail["date"].isin(
            contexte[contexte["est_ramadan"]].index
        )
        cles = ["produit", "jour_semaine", "slot", "est_ramadan"]
    else:
        cles = ["produit", "jour_semaine", "slot"]
    travail = travail.merge(attendu, on=cles, how="left")

    travail["detectable"] = travail["attendu"] >= seuil_attendu
    travail["eteint"] = travail["detectable"] & (travail["observe"] <= seuil_effondrement)

    logger.info(
        "Creneaux detectables : %d (%.1f %% du panel) | creneaux eteints : %d",
        int(travail["detectable"].sum()),
        100 * travail["detectable"].mean(),
        int(travail["eteint"].sum()),
    )
    return travail


def plages_contigues(
    creneaux: pd.DataFrame, duree_min: int = 4
) -> pd.DataFrame:
    """Regroupe les creneaux eteints en plages CONTIGUES par (produit, journee).

    ``duree_min`` en nombre de creneaux : en deca, il s'agit d'une fluctuation
    ordinaire et non d'un incident. La valeur par defaut de 4 correspond a une
    heure pleine.
    """
    eteints = creneaux[creneaux["eteint"]].sort_values(["produit", "date", "slot"])
    if eteints.empty:
        return pd.DataFrame(
            columns=["produit", "date", "slot_debut", "slot_fin", "duree_creneaux",
                     "volume_attendu", "volume_observe"]
        )

    # Un changement de produit, de date, ou un saut de creneau ouvre une plage.
    rupture = (
        (eteints["produit"] != eteints["produit"].shift())
        | (eteints["date"] != eteints["date"].shift())
        | (eteints["slot"] != eteints["slot"].shift() + 1)
    )
    eteints = eteints.assign(_plage=rupture.cumsum())

    plages = (
        eteints.groupby("_plage")
        .agg(
            produit=("produit", "first"),
            date=("date", "first"),
            slot_debut=("slot", "min"),
            slot_fin=("slot", "max"),
            duree_creneaux=("slot", "size"),
            volume_attendu=("attendu", "sum"),
            volume_observe=("observe", "sum"),
        )
        .reset_index(drop=True)
    )
    plages = plages[plages["duree_creneaux"] >= duree_min]
    logger.info(
        "%d plage(s) contigue(s) d'au moins %d creneaux",
        len(plages),
        duree_min,
    )
    return plages.sort_values(["date", "slot_debut", "produit"]).reset_index(drop=True)


def etat_par_creneau(creneaux: pd.DataFrame) -> pd.DataFrame:
    """Etat de la plateforme creneau par creneau, tous produits confondus.

    Le denominateur est le nombre de produits **DETECTABLES** a ce creneau
    (volume attendu suffisant), et non le nombre total de produits. La nuance
    est decisive : a 4 h du matin, trois produits seulement ont une activite
    attendue non negligeable ; exiger que « la majorite des 46 produits » soit
    eteinte ne detecterait jamais un incident nocturne.
    """
    groupes = creneaux.groupby(["date", "slot"], observed=True)
    etat = groupes.agg(
        nb_detectables=("detectable", "sum"),
        nb_eteints=("eteint", "sum"),
        volume_attendu=("attendu", "sum"),
        volume_observe=("observe", "sum"),
    ).reset_index()
    etat["part_eteints"] = (
        etat["nb_eteints"] / etat["nb_detectables"].replace(0, np.nan)
    ).round(4)
    return etat


def detecter_incidents_plateforme(
    etat: pd.DataFrame,
    part_min: float = 0.80,
    duree_min: int = 4,
    detectables_min: int = 3,
    volume_min: float = 50.0,
) -> pd.DataFrame:
    """Plages ou la QUASI-TOTALITE des produits detectables est eteinte.

    Seul cas justifiant un masque « tous produits ». Quatre garde-fous :
    une part de produits eteints d'au moins ``part_min``, une duree d'au moins
    ``duree_min`` creneaux, au moins ``detectables_min`` produits reellement
    observables (sinon la part n'a aucun sens statistique), et un volume attendu
    perdu d'au moins ``volume_min`` transactions.
    """
    suspects = etat[
        (etat["part_eteints"] >= part_min) & (etat["nb_detectables"] >= detectables_min)
    ].sort_values(["date", "slot"])
    if suspects.empty:
        return pd.DataFrame(
            columns=["date", "slot_debut", "slot_fin", "duree_creneaux",
                     "volume_attendu", "produits_detectables_median"]
        )

    rupture = (suspects["date"] != suspects["date"].shift()) | (
        suspects["slot"] != suspects["slot"].shift() + 1
    )
    suspects = suspects.assign(_plage=rupture.cumsum())

    plages = (
        suspects.groupby("_plage")
        .agg(
            date=("date", "first"),
            slot_debut=("slot", "min"),
            slot_fin=("slot", "max"),
            duree_creneaux=("slot", "size"),
            volume_attendu=("volume_attendu", "sum"),
            produits_detectables_median=("nb_detectables", "median"),
        )
        .reset_index(drop=True)
    )
    plages = plages[
        (plages["duree_creneaux"] >= duree_min) & (plages["volume_attendu"] >= volume_min)
    ]
    logger.info("%d incident(s) plateforme detecte(s)", len(plages))
    return plages.sort_values("date").reset_index(drop=True)


def detecter_incidents_produit(
    plages_produit: pd.DataFrame,
    incidents_plateforme: pd.DataFrame,
    volume_min: float = 200.0,
    duree_min: int = 8,
) -> pd.DataFrame:
    """Plages propres a un seul produit, hors periodes deja couvertes plateforme.

    Seuils volontairement plus exigeants que pour la plateforme : un produit
    isole qui s'eteint une heure est indiscernable d'une fluctuation ordinaire
    sur une cible de comptage surdispersee. On ne retient donc que les
    effondrements longs (``duree_min`` creneaux) et couteux (``volume_min``
    transactions attendues perdues).
    """
    if plages_produit.empty:
        return plages_produit

    retenues = plages_produit[
        (plages_produit["duree_creneaux"] >= duree_min)
        & (plages_produit["volume_attendu"] >= volume_min)
    ].copy()

    if not incidents_plateforme.empty and not retenues.empty:
        deja_couvert = []
        for _, plage in retenues.iterrows():
            meme_jour = incidents_plateforme[incidents_plateforme["date"] == plage["date"]]
            couvert = any(
                (ligne["slot_debut"] <= plage["slot_fin"])
                and (ligne["slot_fin"] >= plage["slot_debut"])
                for _, ligne in meme_jour.iterrows()
            )
            deja_couvert.append(couvert)
        retenues = retenues[~pd.Series(deja_couvert, index=retenues.index)]

    logger.info("%d incident(s) produit retenu(s)", len(retenues))
    return retenues.sort_values("volume_attendu", ascending=False).reset_index(drop=True)


# --- Consolidation des incidents avant ecriture en configuration ------------


def grouper_jambes(incidents: pd.DataFrame) -> pd.DataFrame:
    """Fusionne les incidents identiques portant sur plusieurs produits.

    Les jambes emission et reception d'un meme transfert apparaissent
    systematiquement par paires — meme date, memes creneaux, meme volume
    attendu au chiffre pres. C'est mecanique : la regle de comptage fait de
    chaque transfert une ligne d'emission et une ligne de reception (CDC 4.1).
    Les declarer separement dupliquerait chaque entree sans rien apporter.
    """
    if incidents.empty:
        return incidents.assign(produits=[])

    groupes = (
        incidents.groupby(["date", "slot_debut", "slot_fin"], as_index=False)
        .agg(
            produits=("produit", lambda s: sorted(set(s))),
            volume_attendu=("volume_attendu", "max"),
            duree_creneaux=("duree_creneaux", "first"),
        )
        .sort_values("volume_attendu", ascending=False)
        .reset_index(drop=True)
    )
    logger.info(
        "Groupement des jambes : %d entrees -> %d incidents distincts",
        len(incidents),
        len(groupes),
    )
    return groupes


def fusionner_frontiere_journee(incidents: pd.DataFrame, slots_par_jour: int = 96) -> tuple[pd.DataFrame, list[dict]]:
    """Fusionne les incidents scindes par la frontiere de minuit.

    La detection travaille journee par journee : un incident commence en soiree
    et se poursuivant le lendemain matin apparait comme deux plages distinctes,
    la nuit intermediaire n'ayant pas assez d'activite attendue pour etre
    detectable. On raccorde donc toute plage se terminant au dernier creneau
    d'une journee avec une plage du lendemain portant sur les MEMES produits.

    Returns
    -------
    tuple[pandas.DataFrame, list[dict]]
        Les incidents consolides, et le journal des fusions effectuees — a
        soumettre a validation, la fusion elargissant la fenetre masquee.
    """
    if incidents.empty:
        return incidents, []

    table = incidents.copy().sort_values(["date", "slot_debut"]).reset_index(drop=True)
    table["cle_produits"] = table["produits"].map(lambda p: tuple(sorted(p)))
    table["date_debut"] = table["date"]
    table["date_fin"] = table["date"]

    fusions: list[dict] = []
    absorbees: set[int] = set()

    for i, ligne in table.iterrows():
        if i in absorbees or ligne["slot_fin"] != slots_par_jour:
            continue
        lendemain = pd.Timestamp(ligne["date_fin"]) + pd.Timedelta(days=1)
        candidats = table[
            (table["date"] == lendemain)
            & (table["cle_produits"] == ligne["cle_produits"])
            & (~table.index.isin(absorbees))
        ]
        if candidats.empty:
            continue
        suite = candidats.iloc[0]
        fusions.append({
            "produits": list(ligne["produits"]),
            "soir": f"{pd.Timestamp(ligne['date']).date()} creneaux {int(ligne['slot_debut'])}-{slots_par_jour}",
            "lendemain": f"{lendemain.date()} creneaux {int(suite['slot_debut'])}-{int(suite['slot_fin'])}",
            "volume_attendu_cumule": float(ligne["volume_attendu"] + suite["volume_attendu"]),
        })
        table.at[i, "date_fin"] = lendemain
        table.at[i, "slot_fin"] = int(suite["slot_fin"])
        table.at[i, "volume_attendu"] = ligne["volume_attendu"] + suite["volume_attendu"]
        absorbees.add(candidats.index[0])

    consolide = table[~table.index.isin(absorbees)].drop(columns=["cle_produits"])
    logger.info(
        "Frontiere de journee : %d fusion(s), %d entrees -> %d",
        len(fusions),
        len(incidents),
        len(consolide),
    )
    return consolide.reset_index(drop=True), fusions


def ratio_autres_produits(
    panel: pd.DataFrame,
    attendu: pd.DataFrame,
    contexte: pd.DataFrame,
    date_debut: pd.Timestamp,
    date_fin: pd.Timestamp,
    slot_debut: int,
    slot_fin: int,
    produits_touches: list[str],
    produits_exclus: list[str] | None = None,
) -> dict:
    """Ratio observe/attendu des AUTRES produits sur la fenetre d'un incident.

    Sert a rattraper les incidents plateforme mal classes : la detection de la
    4c exigeait une chute sur la majorite des produits DETECTABLES, un critere
    qu'un incident reel peut manquer de peu. Si les autres produits ont eux
    aussi chute — ratio sous le seuil — l'incident est en realite plateforme.

    ``produits_exclus`` doit contenir les produits traites par LOTS. Leur
    attendu est structurellement nul — la mediane par (jour de semaine, creneau)
    d'un batch vaut zero partout, puisqu'il ne s'active qu'un creneau par jour —
    alors que leur volume observe se compte en dizaines de milliers. Un seul
    passage de batch dans la fenetre suffit a faire exploser le ratio et a
    masquer une chute reelle des autres produits. Mesure sur le 2025-03-03 :
    ``Virement recu`` y apporte 19 626 transactions observees contre 0 attendues,
    a lui seul plus des deux tiers du total.
    """
    masque_temps = (panel["date"] >= date_debut) & (panel["date"] <= date_fin)
    if date_debut == date_fin:
        masque_temps &= panel["slot"].between(slot_debut, slot_fin)
    else:
        premier = (panel["date"] == date_debut) & (panel["slot"] >= slot_debut)
        dernier = (panel["date"] == date_fin) & (panel["slot"] <= slot_fin)
        entre = (panel["date"] > date_debut) & (panel["date"] < date_fin)
        masque_temps = premier | dernier | entre

    fenetre = panel[masque_temps].copy()
    fenetre["produit"] = fenetre["produit"].astype(str)
    a_ecarter = set(produits_touches) | set(produits_exclus or [])
    autres = fenetre[~fenetre["produit"].isin(a_ecarter)].copy()
    if autres.empty:
        return {"ratio_autres": np.nan, "attendu_autres": 0.0, "observe_autres": 0.0}

    autres["est_ramadan"] = autres["date"].isin(contexte[contexte["est_ramadan"]].index)
    autres["observe"] = autres["nb_transactions"].astype("Float64").astype("float64")
    autres = autres.merge(
        attendu, on=["produit", "jour_semaine", "slot", "est_ramadan"], how="left"
    )

    total_attendu = float(autres["attendu"].sum())
    total_observe = float(autres["observe"].sum())
    return {
        "ratio_autres": round(total_observe / total_attendu, 4) if total_attendu > 0 else np.nan,
        "attendu_autres": round(total_attendu, 1),
        "observe_autres": round(total_observe, 1),
    }


def part_creneaux_masques(
    panel: pd.DataFrame,
    entrees_plateforme: pd.DataFrame,
    entrees_produit: pd.DataFrame,
    creneaux_bascule: list[int],
    dates_bascule: pd.DatetimeIndex,
) -> dict:
    """Part de creneaux que le masque propose retirerait, globale et par produit.

    Chiffre a citer systematiquement : le CDC section 4.3 exclut les creneaux
    masques du calcul d'erreur, donc un masque trop large **embellit
    mecaniquement les metriques** en retirant du denominateur les periodes
    difficiles. Au-dela de 1 %, il faut le justifier explicitement.
    """
    nb_produits = panel["produit"].nunique()
    total = len(panel)

    # Les bornes de creneau sont en int16 : sommer quelques centaines de plages
    # depasserait 32 767 et repasserait en negatif. La conversion en int64 est
    # indispensable, pas cosmetique.
    def _cellules(table: pd.DataFrame) -> pd.Series:
        return (
            table["slot_fin"].astype("int64") - table["slot_debut"].astype("int64") + 1
        )

    cellules_plateforme = (
        int(_cellules(entrees_plateforme).sum()) * nb_produits
        if not entrees_plateforme.empty
        else 0
    )
    cellules_produit = (
        int(_cellules(entrees_produit).sum()) if not entrees_produit.empty else 0
    )
    cellules_bascule = len(creneaux_bascule) * len(dates_bascule) * nb_produits

    masquees = cellules_plateforme + cellules_produit + cellules_bascule
    detail_produit = (
        entrees_produit.assign(cellules=_cellules(entrees_produit))
        .groupby("produit")["cellules"]
        .sum()
        .sort_values(ascending=False)
        if not entrees_produit.empty
        else pd.Series(dtype="int64")
    )

    creneaux_par_produit = total / nb_produits
    return {
        "cellules_totales": total,
        "cellules_masquees": masquees,
        "part_globale_pct": round(100 * masquees / total, 4),
        "detail": {
            "incidents_plateforme": cellules_plateforme,
            "incidents_produit": cellules_produit,
            "bascules_horaires": cellules_bascule,
        },
        "part_par_produit_pct": (
            (100 * detail_produit / creneaux_par_produit).round(4).to_dict()
            if len(detail_produit)
            else {}
        ),
    }


def bloc_yaml(
    entrees_plateforme: pd.DataFrame,
    entrees_produit: pd.DataFrame,
    creneaux_bascule: list[int],
    dates_bascule: pd.DatetimeIndex,
    motifs_plateforme: dict[str, str] | None = None,
) -> str:
    """Compose le bloc ``anomalies.periodes_suspectes`` pret a coller.

    LIMITE DU SCHEMA ACTUEL
    -----------------------
    ``appliquer_masque_anomalies`` applique ``anomalies.produits_concernes`` a
    TOUTES les periodes a la fois : le schema ne permet donc pas d'exprimer
    « masquer le produit X le jour D, et tous les produits le jour E ».

    Les incidents plateforme et les bascules horaires s'expriment sans probleme
    dans le format actuel. Les incidents PRODUIT sont donc rendus ici en
    commentaire, avec la forme etendue proposee — leur application suppose une
    evolution du schema, qui est une decision a valider.
    """
    motifs_plateforme = motifs_plateforme or {}
    lignes = ["anomalies:", "  periodes_suspectes:"]

    lignes.append("    # --- Bascules horaires marocaines (decision 3.7, option A) ---")
    lignes.append(
        f"    # {len(creneaux_bascule)} creneaux x {len(dates_bascule)} transitions "
        f"= {len(creneaux_bascule) * len(dates_bascule)} creneaux."
    )
    lignes.append("    # Au printemps l'heure n'a pas existe, en hiver elle compte double :")
    lignes.append("    # dans les deux cas la valeur reelle est indeterminee.")
    for date in dates_bascule:
        lignes.append(
            f'    - ["{date.date()}", {creneaux_bascule[0]}, {creneaux_bascule[-1]}]'
            f"   # bascule horaire 02h00-03h00"
        )

    if not entrees_plateforme.empty:
        lignes.append("")
        lignes.append("    # --- Incidents plateforme (chute simultanee sur la majorite des produits) ---")
        for _, ligne in entrees_plateforme.iterrows():
            date = pd.Timestamp(ligne["date"]).date()
            duree = int(ligne["slot_fin"]) - int(ligne["slot_debut"]) + 1
            defaut = (
                f"{duree} creneaux eteints sur la majorite des produits detectables, "
                f"{int(ligne['volume_attendu'])} transactions attendues"
            )
            motif = motifs_plateforme.get(str(date), defaut)
            lignes.append(
                f'    - ["{date}", {int(ligne["slot_debut"])}, {int(ligne["slot_fin"])}]'
                f"   # {motif}"
            )

    if not entrees_produit.empty:
        lignes.append("")
        lignes.append("    # --- Incidents PRODUIT : non exprimables dans le schema actuel ---")
        lignes.append("    # `anomalies.produits_concernes` s'applique a TOUTES les periodes ;")
        lignes.append("    # il faudrait un champ `produits` par entree. Forme etendue proposee :")
        for _, ligne in entrees_produit.iterrows():
            date = pd.Timestamp(ligne["date"]).date()
            lignes.append(
                f'    # - {{date: "{date}", slot_debut: {int(ligne["slot_debut"])}, '
                f'slot_fin: {int(ligne["slot_fin"])}, '
                f'produits: ["{ligne["produit"]}"], '
                f'motif: "{int(ligne["volume_attendu"])} transactions attendues, 0 observee"}}'
            )

    lignes.append("")
    lignes.append("  produits_concernes: []   # vide = les periodes ci-dessus valent pour tous")
    return "\n".join(lignes)


def verifier_non_calendaire(
    plages: pd.DataFrame, contexte: pd.DataFrame
) -> pd.DataFrame:
    """Marque les plages tombant un jour a explication calendaire.

    Garde-fou de la regle 2 : un jour ferie creux n'est pas un incident. Toute
    plage marquee ``True`` doit etre ecartee du masque, ou justifiee autrement.
    """
    resultat = plages.copy()
    if resultat.empty:
        return resultat.assign(explication_calendaire=[])

    infos = contexte.reindex(pd.DatetimeIndex(resultat["date"]))
    resultat["est_ferie"] = infos["est_ferie"].to_numpy()
    resultat["est_ramadan"] = infos["est_ramadan"].to_numpy()
    resultat["est_veille_ferie"] = infos["est_veille_ferie"].to_numpy()
    resultat["est_lendemain_ferie"] = infos["est_lendemain_ferie"].to_numpy()
    # Le Ramadan n'entre PAS dans cette exclusion : il est deja neutralise en
    # amont par un profil attendu qui lui est propre (voir `profil_attendu`).
    # L'exclure ici en plus masquerait les vraies pannes survenues pendant le
    # mois — il y en a.
    resultat["explication_calendaire"] = (
        resultat["est_ferie"]
        | resultat["est_veille_ferie"]
        | resultat["est_lendemain_ferie"]
    )
    return resultat


def resume_par_journee(plages: pd.DataFrame) -> pd.DataFrame:
    """Vue par journee : combien de produits, quelle amplitude horaire."""
    if plages.empty:
        return plages
    return (
        plages.groupby("date")
        .agg(
            nb_plages=("produit", "size"),
            nb_produits=("produit", "nunique"),
            slot_min=("slot_debut", "min"),
            slot_max=("slot_fin", "max"),
            volume_attendu=("volume_attendu", "sum"),
            nature=("nature", lambda s: s.mode().iloc[0] if len(s) else None),
        )
        .sort_values("volume_attendu", ascending=False)
        .reset_index()
    )
