"""Contrat structurel de la table agregee d'inference (etape P5-A).

Ce module ne calcule AUCUNE feature et n'appelle AUCUN modele. Il repond a une
seule question, en amont de tout :

    « la table agregee qu'on me donne a-t-elle la forme exacte que le feature
      engineering de l'entrainement suppose ? »

Pourquoi un controle separe
---------------------------
Les trois modules de `src/features` ne verifient presque rien de leur entree :
`ajouter_decalages` appelle bien `verifier_tri`, mais rien ne controle que la
grille temporelle est COMPLETE. Or c'est l'hypothese la plus lourde et la plus
silencieuse de toute la chaine : `shift(96)` ne remonte d'un jour que si les 96
creneaux du jour precedent sont PRESENTS, y compris ceux a zero. Une table
agregee issue d'un `GROUP BY` SQL ne contient, elle, que les creneaux ou une
transaction a eu lieu — les creneaux vides n'y existent tout simplement pas.

Sur une telle table, `lag_96` ne designe plus « hier a la meme heure » mais
« 96 creneaux ACTIFS en arriere », soit plusieurs jours plus tot pour un produit
creux. Aucune exception n'est levee, les nombres restent plausibles, et le
modele predit sur des variables qui ne veulent plus rien dire. C'est le mode de
defaillance que ce module existe pour rendre bruyant.

Ce que ce module NE fait PAS
-----------------------------
Il ne COMPLETE pas la grille et ne trie pas : il constate et refuse. Reparer
silencieusement une entree malformee masquerait le defaut de la source, qui est
justement l'information utile. La completion est une operation du futur module
de preparation (P5-B), pas du controle.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.inference.exceptions import DonneesInvalides

#: Nom des colonnes de la table agregee, tel que P5-B devra le recevoir.
#: `slot_start` est le nom du CONTRAT (celui de `DemandePrevision.instant`) ;
#: il ne coincide pas avec les colonnes internes du panel d'entrainement
#: (`date` + `slot`/`heure`), que P5-B devra en deriver.
COLONNE_PRODUIT = "produit"
COLONNE_INSTANT = "slot_start"
COLONNE_CIBLE = "nbre_transaction"

COLONNES_OBLIGATOIRES = (COLONNE_PRODUIT, COLONNE_INSTANT, COLONNE_CIBLE)

#: Pas temporel et nombre de creneaux par jour, par maille servie par un LGBM.
#: La maille `jour` n'y figure pas : elle est servie par les regles de Classe 2,
#: qui n'utilisent pas ce contrat.
PAS_PAR_MAILLE = {"15min": pd.Timedelta(minutes=15), "heure": pd.Timedelta(hours=1)}
CRENEAUX_PAR_JOUR = {"15min": 96, "heure": 24}

#: Profondeur d'historique, en jours, par maille. Voir `docs/contrat_donnees_ml.md`.
#: `jours_calculables` : en deca, au moins une feature est NaN par construction.
#: `jours_contractuels` : profondeur exigee avant de servir une prevision ML.
#: `jours_recommandes` : profondeur a charger depuis la base, avec marge.
HISTORIQUE_ML = {
    "15min": {"jours_calculables": 14, "jours_contractuels": 28, "jours_recommandes": 90},
    "heure": {"jours_calculables": 7, "jours_contractuels": 28, "jours_recommandes": 90},
}


@dataclass(frozen=True)
class RapportContrat:
    """Resultat d'un controle structurel.

    Attributes
    ----------
    conforme : bool
        Vrai si aucune anomalie bloquante n'a ete relevee.
    anomalies : list[str]
        Anomalies bloquantes, dans l'ordre de detection.
    avertissements : list[str]
        Constats non bloquants (profondeur d'historique courte, par exemple).
    """

    conforme: bool
    anomalies: list[str] = field(default_factory=list)
    avertissements: list[str] = field(default_factory=list)


def _controler_colonnes(table: pd.DataFrame) -> list[str]:
    """Presence et type des trois colonnes du contrat."""
    manquantes = [c for c in COLONNES_OBLIGATOIRES if c not in table.columns]
    if manquantes:
        return [f"colonnes absentes : {manquantes}"]

    anomalies: list[str] = []
    instants = table[COLONNE_INSTANT]
    if not pd.api.types.is_datetime64_any_dtype(instants):
        anomalies.append(
            f"{COLONNE_INSTANT} doit etre datetime64, recu {instants.dtype}"
        )
    else:
        if instants.dt.tz is not None:
            # L'entrainement s'est fait en heure locale NAIVE : le panel porte
            # `datetime64[ns]` sans fuseau, et les deux bascules horaires
            # annuelles sont neutralisees par le masque d'anomalies, pas par un
            # fuseau.
            anomalies.append(
                f"{COLONNE_INSTANT} est timezone-aware ({instants.dt.tz}) alors "
                "que l'entrainement utilise des horodatages naifs en heure locale"
            )
        if instants.isna().any():
            anomalies.append(
                f"{int(instants.isna().sum())} {COLONNE_INSTANT} invalide(s) (NaT)"
            )

    cible = table[COLONNE_CIBLE]
    if not (
        pd.api.types.is_integer_dtype(cible) or pd.api.types.is_float_dtype(cible)
    ):
        anomalies.append(f"{COLONNE_CIBLE} doit etre numerique, recu {cible.dtype}")
    elif (cible.dropna() < 0).any():
        anomalies.append(f"{COLONNE_CIBLE} contient des valeurs negatives")
    return anomalies


def _controler_unicite(table: pd.DataFrame) -> list[str]:
    """Unicite de la cle logique (produit, slot_start)."""
    doublons = int(table.duplicated([COLONNE_PRODUIT, COLONNE_INSTANT]).sum())
    if not doublons:
        return []
    return [
        f"{doublons} doublon(s) sur la cle ({COLONNE_PRODUIT}, {COLONNE_INSTANT}). "
        "Un doublon fausse les decalages sans lever d'erreur."
    ]


def _controler_grille(table: pd.DataFrame, maille: str) -> list[str]:
    """Completude et regularite de la grille, PAR PRODUIT.

    C'est le controle central. Il verifie que chaque produit couvre son
    intervalle sans aucun trou : entre son premier et son dernier creneau, tous
    les creneaux du pas de la maille doivent etre presents, y compris ceux a
    zero.
    """
    pas = PAS_PAR_MAILLE[maille]
    anomalies: list[str] = []

    for produit, groupe in table.groupby(COLONNE_PRODUIT, observed=True):
        instants = pd.DatetimeIndex(groupe[COLONNE_INSTANT].sort_values())

        # Alignement sur la grille : un creneau doit tomber sur un multiple
        # exact du pas depuis minuit, sinon la table n'est pas a la maille.
        depuis_minuit = instants - instants.normalize()
        desalignes = int((depuis_minuit % pas != pd.Timedelta(0)).sum())
        if desalignes:
            anomalies.append(
                f"{produit} : {desalignes} creneau(x) non alignes sur le pas "
                f"{pas} (maille {maille})"
            )

        attendus = pd.date_range(instants.min(), instants.max(), freq=pas)
        manquants = attendus.difference(instants)
        if len(manquants):
            anomalies.append(
                f"{produit} : {len(manquants)} creneau(x) manquant(s) sur "
                f"[{instants.min()}, {instants.max()}] — la grille doit etre "
                f"COMPLETE, les creneaux sans transaction valant 0 et non "
                f"l'absence de ligne (premier manquant : {manquants[0]})"
            )
    return anomalies


def _controler_profondeur(
    table: pd.DataFrame, maille: str
) -> tuple[list[str], list[str]]:
    """Profondeur d'historique disponible, par produit."""
    seuils = HISTORIQUE_ML[maille]
    anomalies: list[str] = []
    avertissements: list[str] = []

    for produit, groupe in table.groupby(COLONNE_PRODUIT, observed=True):
        instants = groupe[COLONNE_INSTANT]
        jours = (instants.max() - instants.min()) / pd.Timedelta(days=1)
        if jours < seuils["jours_calculables"]:
            anomalies.append(
                f"{produit} : {jours:.1f} jours d'historique, moins que les "
                f"{seuils['jours_calculables']} jours en deca desquels les "
                f"decalages les plus longs sont NaN par construction"
            )
        elif jours < seuils["jours_contractuels"]:
            avertissements.append(
                f"{produit} : {jours:.1f} jours d'historique, sous le seuil "
                f"contractuel de {seuils['jours_contractuels']} jours "
                f"(moy_meme_creneau_28j serait calculee sur une fenetre partielle)"
            )
    return anomalies, avertissements


def _controler_fraicheur(
    table: pd.DataFrame, maille: str, instant_prevu: pd.Timestamp
) -> list[str]:
    """Fraicheur : le dernier creneau observe doit preceder `instant_prevu` d'un pas.

    A l'horizon 1, la derniere observation autorisee — et exigee — est
    ``instant_prevu - un pas``. Un creneau plus ancien signifie que la table
    agregee est en retard ; un creneau egal ou posterieur signifie qu'on
    s'apprete a lire la valeur meme qu'on veut predire.
    """
    pas = PAS_PAR_MAILLE[maille]
    attendu = instant_prevu - pas
    anomalies: list[str] = []

    for produit, groupe in table.groupby(COLONNE_PRODUIT, observed=True):
        dernier = groupe[COLONNE_INSTANT].max()
        if dernier > attendu:
            anomalies.append(
                f"{produit} : la table contient {dernier}, au-dela de la derniere "
                f"observation autorisee {attendu} pour une prevision de "
                f"{instant_prevu}. Predire en lisant la cible est une fuite."
            )
        elif dernier < attendu:
            retard = (attendu - dernier) / pas
            anomalies.append(
                f"{produit} : derniere observation {dernier}, soit {retard:.0f} "
                f"creneau(x) de retard sur l'attendu {attendu}. Les decalages "
                f"courts (lag_1) seraient decales d'autant."
            )
    return anomalies


def controler_table_agregee(
    table: pd.DataFrame,
    maille: str,
    instant_prevu: pd.Timestamp | None = None,
    lever: bool = False,
) -> RapportContrat:
    """Controle STRUCTUREL d'une table agregee, sans rien calculer ni modifier.

    Parameters
    ----------
    table : pandas.DataFrame
        Table agregee, colonnes ``produit``, ``slot_start``, ``nbre_transaction``.
    maille : str
        ``"15min"`` ou ``"heure"``.
    instant_prevu : pandas.Timestamp, optional
        Creneau que l'on s'apprete a prevoir. Fourni, il declenche le controle
        de fraicheur ; omis, celui-ci est saute.
    lever : bool, default False
        Leve :class:`DonneesInvalides` au lieu de rendre un rapport non conforme.

    Returns
    -------
    RapportContrat
        Le detail des anomalies et avertissements.
    """
    if maille not in PAS_PAR_MAILLE:
        raise ValueError(
            f"maille {maille!r} inconnue de ce contrat. Attendu : "
            f"{sorted(PAS_PAR_MAILLE)} — la maille 'jour' releve des regles "
            "de Classe 2."
        )

    anomalies = _controler_colonnes(table)
    avertissements: list[str] = []

    # Les controles suivants supposent les colonnes presentes et bien typees :
    # les enchainer sur une table malformee produirait des erreurs parasites
    # qui masqueraient la cause reelle.
    if not anomalies:
        if table.empty:
            anomalies.append("table agregee vide")
        else:
            anomalies += _controler_unicite(table)
            anomalies += _controler_grille(table, maille)
            manque, avertit = _controler_profondeur(table, maille)
            anomalies += manque
            avertissements += avertit
            if instant_prevu is not None:
                anomalies += _controler_fraicheur(table, maille, instant_prevu)

    rapport = RapportContrat(
        conforme=not anomalies, anomalies=anomalies, avertissements=avertissements
    )
    if lever and not rapport.conforme:
        raise DonneesInvalides(
            "Table agregee non conforme au contrat d'inference ML :\n  - "
            + "\n  - ".join(rapport.anomalies)
        )
    return rapport
