"""Orchestration de l'historique d'inference : source -> grille -> anomalies -> controles (P5-D).

Ce module est le CHEF D'ORCHESTRE de l'amont du moteur d'inference. Il ne
construit ni grille ni masque : il ordonne deux composants deja valides, et
rend un historique dont on peut dire, avec preuve, qu'il est servable.

    source (BD)
        |
        v
    [P5-B] construire_historique        grille temporelle complete
        |
        v
    [P5-C2] appliquer_masque_anomalies  observations declarees non fiables -> pd.NA
        |
        v
    [P5-D] controle de fraicheur        retard_creneaux == 0 ?
        |
        v
    [P5-D] controle de profondeur       28 jours OBSERVABLES ?
        |
        v
    [P5-C] construire_features

Pourquoi un module de plus
--------------------------
`historique.py` sait construire une grille et `src.data.anomalies` sait poser
un masque, mais ni l'un ni l'autre ne peut porter la responsabilite de
l'ORDRE — et l'ordre est ici une propriete de correction, pas une commodite.

Le masque doit passer APRES la completion. C'est la meme regle qu'a
l'entrainement (`src.data.aggregation.appliquer_masque_anomalies` : « A APPELER
APRES completer_grille, jamais avant »), et pour la meme raison : la completion
applique `fillna(0)` sur la cible. Masquer d'abord ferait ecraser par des zeros
les `pd.NA` que le masque vient de poser — le referentiel serait lu, applique,
puis silencieusement annule.

Les controles doivent passer APRES le masque. Un incident confirme sur les
derniers creneaux de l'historique ne se voit pas sur une grille non masquee :
la fraicheur y parait nominale alors que les valeurs de bord sont declarees
non fiables. Controler avant le masque repondrait a la mauvaise question.

Une valeur n'est pas anormale parce qu'elle est grande
------------------------------------------------------
Aucune detection automatique n'existe ici, et il ne doit jamais y en avoir. Une
observation est masquee SI ET SEULEMENT SI elle est couverte par une entree
active de `data/referentiel/anomalies.csv`. Une valeur elevee, faible ou
inhabituelle reste telle quelle : c'est du signal, et le modele a ete entraine
dessus.

Les changements d'heure suivent exactement la meme regle. Ils sont declares
dans le referentiel comme n'importe quelle autre anomalie ; aucune date n'est
recalculee a partir d'une regle calendaire. Si une annee ne porte aucune entree
`changement_heure`, aucun creneau n'est masque pour cette annee — le module
n'invente rien pour combler ce qu'il croirait etre un oubli.

La politique de masquage depend de la MAILLE, pas du produit
------------------------------------------------------------
Par defaut, `statuts_actifs` n'est PAS une constante : il est deduit de la
maille par :func:`src.data.anomalies.politique_pour_maille`. La raison est une
contrainte de correction, pas une preference : l'inference doit voir le meme
historique que celui sur lequel le modele gele a appris.

    maille    entrainement observe (audit P5)        inference
    15min     masque config.yaml, 58 lignes, sans    {"confirme", "provisoire"}
              distinction de statut
    heure     AUCUN masque (0 cible masquee dans     frozenset()
              features_horaire.parquet)

Le cas horaire surprend et doit etre lu attentivement : meme un
`changement_heure` de statut `confirme` n'y est PAS masque. Ce n'est pas un
oubli. Le modele `final_heure` a appris sur ces creneaux ; y poser des `pd.NA`
a l'inference fabriquerait des lags et des rolling qu'il n'a jamais vus.

La politique reste surchargeable explicitement (`statuts_actifs`) pour l'audit
et l'exploration, mais toute surcharge en service rompt cette coherence.

Ce module n'appelle AUCUN modele
--------------------------------
Ni LightGBM, ni regle gelee, ni feature. Il prepare l'entree de P5-C et
s'arrete la.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.data.anomalies import (
    CHEMIN_DEFAUT,
    appliquer_masque_anomalies,
    charger_anomalies,
    politique_pour_maille,
)
from src.inference.contrat_donnees import (
    COLONNE_INSTANT,
    COLONNE_PRODUIT,
    CRENEAUX_PAR_JOUR,
    HISTORIQUE_ML,
    PAS_PAR_MAILLE,
)
from src.inference.exceptions import DonneesInvalides, HistoriqueInsuffisant
from src.inference.historique import (
    COLONNE_CIBLE_PANEL,
    RapportHistorique,
    construire_historique,
)

logger = logging.getLogger(__name__)

#: Colonne-trace posee par le masque. Elle documente POURQUOI une valeur est NA
#: (anomalie declaree) plutot que par retard de la source. P5-C ne la lit pas —
#: `_assembler` selectionne ses cinq colonnes — mais elle est conservee dans la
#: grille rendue pour l'audit et le diagnostic.
COLONNE_TRACE = "donnee_suspecte"


@dataclass(frozen=True)
class RapportPreparation:
    """Constat de bout en bout de la preparation.

    Le rapport de P5-B (`historique`) est CONSERVE tel quel : il decrit la
    grille AVANT masque. Les champs ajoutes ici decrivent ce que le masque a
    change et ce que les controles ont conclu.

    Attributes
    ----------
    historique : RapportHistorique
        Constat de P5-B, mesure sur la grille non masquee.
    creneaux_masques : dict[str, int]
        Nombre d'observations mises a ``pd.NA`` par le masque, par produit.
        Ne compte QUE le masque : les inconnus deja presents en entree
        (retard de la source) sont dans `EtatProduit.creneaux_inconnus`.
    anomalies_actives : int
        Nombre d'entrees du referentiel effectivement appliquees.
    statuts_actifs : tuple[str, ...]
        Politique retenue, tracee pour que le rapport soit auto-suffisant.
    profondeur_observable : dict[str, float]
        Profondeur en jours EFFECTIVEMENT observable par produit, NA deduits.
        Voir :func:`_profondeur_observable` : ce n'est pas l'etendue
        ``max(date) - min(date)``.
    avertissements : list[str]
        Constats non bloquants, dans l'ordre de detection.
    """

    maille: str
    instant_prevu: pd.Timestamp | None
    historique: RapportHistorique
    creneaux_masques: dict[str, int] = field(default_factory=dict)
    anomalies_actives: int = 0
    statuts_actifs: tuple[str, ...] = ()
    profondeur_observable: dict[str, float] = field(default_factory=dict)
    avertissements: list[str] = field(default_factory=list)

    @property
    def total_masque(self) -> int:
        """Nombre total d'observations mises a NA par le referentiel."""
        return sum(self.creneaux_masques.values())

    def produits_trop_courts(self, seuil_jours: float) -> list[str]:
        """Produits dont la profondeur OBSERVABLE est sous le seuil."""
        return sorted(
            nom
            for nom, jours in self.profondeur_observable.items()
            if jours < seuil_jours
        )


def _profondeur_observable(
    groupe: pd.DataFrame, maille: str, densifies: int = 0
) -> float:
    """Profondeur en jours reellement OBSERVABLE, les NA ne comptant pas.

    Pourquoi pas l'etendue
    ----------------------
    ``max(date) - min(date)`` mesure la LARGEUR de la fenetre, pas la matiere
    qu'elle contient. Un produit dont l'historique s'etend sur 40 jours mais
    dont 20 sont masques par un incident confirme afficherait 40 jours et
    passerait le seuil contractuel de 28 — alors que `moy_meme_creneau_28j`
    serait calculee sur une fenetre a moitie vide. Le masque de P5-D CREE
    precisement cette situation, donc la mesure doit en tenir compte.

    On compte donc les creneaux RENSEIGNES (ni NA de masque, ni NA de source)
    et on les convertit en jours-equivalents au prorata des creneaux d'une
    journee pleine. Un zero est renseigne : c'est une observation, la plus
    frequente de toutes.

    Les zeros de DENSIFICATION sont la seule exception, et `densifies` les
    retranche (garde-fou du seuil contractuel)
    ------------------------------------------------------------------------
    Un zero pose par la couverture du batch est une mesure juste — la periode a
    bien ete traitee, ce produit n'y a rien enregistre — mais ce n'est pas de
    la PROFONDEUR D'HISTORIQUE. Sans cette deduction, un produit jeune gagnerait
    des jours en restant silencieux : 25 jours d'activite reelle suivis de 4
    jours de silence couvert afficheraient 29 jours et franchiraient le seuil
    contractuel de 28 sur des zeros fabriques.

    La profondeur rendue ici est donc celle de la MATIERE observee, exactement
    comme avant la densification. Le seuil de 28 jours n'est ni abaisse ni
    contourne : il mesure toujours la meme chose.
    """
    renseignes = int(groupe[COLONNE_CIBLE_PANEL].notna().sum())
    return max(renseignes - int(densifies), 0) / CRENEAUX_PAR_JOUR[maille]


def _controler_fraicheur(
    rapport: RapportHistorique, grille: pd.DataFrame, maille: str
) -> list[str]:
    """Verifie la fraicheur APRES masque, sans rien fabriquer.

    La politique n'est pas redefinie ici : elle est celle de P5-B
    (`EtatProduit.retard_creneaux`, tolerance ZERO creneau). Ce qui est ajoute,
    c'est la relecture APRES masquage — un incident confirme couvrant le bord
    droit rend NA des creneaux qui existaient : la derniere observation FIABLE
    recule, alors que `max(slot_start)` n'a pas bouge.

    Les creneaux manquants ne sont jamais completes a zero et les creneaux
    masques ne sont jamais restaures : un retard de collecte n'est pas une
    absence d'activite, et une valeur declaree non fiable ne redevient pas
    fiable parce qu'elle serait commode.
    """
    if rapport.instant_prevu is None:
        return []

    pas = PAS_PAR_MAILLE[maille]
    attendu = rapport.instant_prevu - pas
    messages: list[str] = []

    for produit, groupe in grille.groupby(COLONNE_PRODUIT, observed=True):
        fiables = groupe.loc[groupe[COLONNE_CIBLE_PANEL].notna(), COLONNE_INSTANT]
        if fiables.empty:
            messages.append(
                f"{produit} : aucune observation fiable apres masque — "
                f"l'integralite de l'historique est declaree non fiable."
            )
            continue
        retard_fiable = int(round((attendu - fiables.max()) / pas))
        if retard_fiable > 0:
            messages.append(
                f"{produit} : derniere observation FIABLE a {fiables.max()}, soit "
                f"{retard_fiable} creneau(x) avant l'attendu {attendu}. La "
                f"tolerance est de ZERO creneau ; les creneaux concernes n'ont "
                f"ete ni completes a zero ni demasques."
            )
    return messages


def preparer_historique(
    table: pd.DataFrame,
    maille: str,
    instant_prevu: pd.Timestamp | None = None,
    *,
    anomalies: pd.DataFrame | None = None,
    chemin_anomalies: str | Path = CHEMIN_DEFAUT,
    statuts_actifs: frozenset[str] | set[str] | tuple[str, ...] | None = None,
    controler_entree: bool = True,
    couverture: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, RapportPreparation]:
    """Prepare l'historique servable : grille, masque, puis controles.

    C'est le point d'entree unique de P5-D. Le resultat est directement
    consommable par :func:`src.inference.features_inference.construire_features`,
    dont aucune formule n'est modifiee.

    Ce qu'elle NE fait PAS
    ----------------------
    Elle ne LEVE pas sur un historique court ou en retard : elle CONSTATE, comme
    P5-B. Le refus est une decision de service, rendue par
    :func:`exiger_historique_servable` ou par P5-E, qui disposent du contexte
    d'appel. Ce partage evite de figer la politique dans la couche de donnees.

    Parameters
    ----------
    table : pandas.DataFrame
        Table agregee du contrat P5-A (``produit``, ``slot_start``,
        ``nbre_transaction``), telle que remontee par la source. Peut etre creuse.
    maille : {"15min", "heure"}
    instant_prevu : pandas.Timestamp, optional
        Creneau que l'on s'apprete a prevoir. Il n'appartient PAS a
        l'historique et n'est jamais masque : le referentiel decrit le passe.
        Fourni, il alimente les controles de fraicheur.
    anomalies : pandas.DataFrame, optional
        Referentiel deja charge. ``None`` declenche :func:`charger_anomalies`
        sur `chemin_anomalies`. Passer le referentiel evite de relire le CSV a
        chaque produit dans un batch.
    statuts_actifs : optional
        Politique de masquage. ``None`` (defaut) selectionne la politique de la
        MAILLE via :func:`src.data.anomalies.politique_pour_maille`, seule
        valeur coherente avec le modele gele correspondant. Une valeur
        explicite surcharge cette politique : reserve a l'audit, car elle
        desaligne l'inference de l'entrainement.
    controler_entree : bool, default True
        Transmis a :func:`construire_historique`.
    couverture : pandas.Timestamp, optional
        PASSE-PLAT vers :func:`construire_historique`, ou toute la semantique
        est documentee. Ce module n'en fait rien d'autre : il ne la lit pas, ne
        la corrige pas et n'en deduit aucune politique. ``None`` (defaut) =
        comportement anterieur a l'identique.

    Returns
    -------
    tuple[pandas.DataFrame, RapportPreparation]
        La grille masquee — memes lignes, meme ordre, colonne `donnee_suspecte`
        en plus — et le constat de bout en bout.

    Raises
    ------
    DonneesInvalides
        Table inexploitable (P5-B), ou invariant de masquage rompu.
    """
    grille, rapport_historique = construire_historique(
        table,
        maille,
        instant_prevu=instant_prevu,
        controler_entree=controler_entree,
        couverture=couverture,
    )

    if anomalies is None:
        anomalies = charger_anomalies(chemin_anomalies)

    # La politique suit la maille du modele gele, jamais le produit : deux
    # produits servis par le meme modele partagent la meme convention.
    if statuts_actifs is None:
        statuts_actifs = politique_pour_maille(maille)
    statuts = tuple(sorted(frozenset(statuts_actifs)))
    actives = anomalies[anomalies["statut"].isin(statuts)]

    # La grille de P5-B porte `slot` (15 min) ou `heure` (horaire) ; le masque
    # raisonne en convention de slot 1-96. A la maille horaire on lui presente
    # donc `heure + 1` le temps de l'appel, exactement la meme translation que
    # `_completer_un_produit` fait pour reutiliser `completer_grille`.
    a_masquer = grille
    horaire = maille == "heure"
    if horaire:
        a_masquer = grille.copy()
        a_masquer["slot"] = (a_masquer["heure"] + 1).astype("int16")

    avant = int(a_masquer[COLONNE_CIBLE_PANEL].isna().sum())
    masquee = appliquer_masque_anomalies(
        a_masquer,
        anomalies,
        statuts_actifs=statuts,
        slots_par_jour=CRENEAUX_PAR_JOUR[maille],
        colonne_cible=COLONNE_CIBLE_PANEL,
    )
    if horaire:
        masquee = masquee.drop(columns="slot")

    # Invariants du contrat zero/NaN. Le masque ne doit ni supprimer une ligne,
    # ni ressusciter un NA en valeur : le seul mouvement admis est valeur -> NA.
    if len(masquee) != len(grille):
        raise DonneesInvalides(
            f"Le masque d'anomalies a change le nombre de lignes : {len(grille)} "
            f"avant, {len(masquee)} apres. Aucune ligne ne doit etre supprimee."
        )
    apres = int(masquee[COLONNE_CIBLE_PANEL].isna().sum())
    if apres < avant:
        raise DonneesInvalides(
            f"Le masque d'anomalies a fait DISPARAITRE des valeurs inconnues : "
            f"{avant} avant, {apres} apres. Un pd.NA a ete remplace par une "
            f"valeur — le contrat zero/NaN est rompu."
        )

    masques_par_produit = (
        masquee.loc[masquee[COLONNE_TRACE], COLONNE_PRODUIT]
        .astype(str)
        .value_counts()
        .to_dict()
    )
    # Les creneaux densifies sont retranches de la profondeur : voir le
    # garde-fou documente dans `_profondeur_observable`. Sans couverture,
    # `creneaux_densifies` vaut 0 partout et la mesure est inchangee.
    profondeurs = {
        str(produit): _profondeur_observable(
            groupe,
            maille,
            densifies=(
                rapport_historique.produits[str(produit)].creneaux_densifies
                if str(produit) in rapport_historique.produits
                else 0
            ),
        )
        for produit, groupe in masquee.groupby(COLONNE_PRODUIT, observed=True)
    }

    avertissements = list(rapport_historique.avertissements)
    avertissements.extend(_controler_fraicheur(rapport_historique, masquee, maille))

    seuil = HISTORIQUE_ML[maille]["jours_contractuels"]
    for produit, jours in sorted(profondeurs.items()):
        if jours < seuil:
            avertissements.append(
                f"{produit} : {jours:.2f} jours OBSERVABLES apres masque, sous le "
                f"seuil contractuel de {seuil} jours (maille {maille}). Les NA du "
                f"referentiel ne comptent pas comme des jours disponibles."
            )

    rapport = RapportPreparation(
        maille=maille,
        instant_prevu=instant_prevu,
        historique=rapport_historique,
        creneaux_masques={k: int(v) for k, v in masques_par_produit.items()},
        anomalies_actives=len(actives),
        statuts_actifs=statuts,
        profondeur_observable=profondeurs,
        avertissements=avertissements,
    )

    logger.info(
        "Historique prepare (maille %s) : %d lignes | %d produits | %d observation(s) "
        "masquee(s) par %d entree(s) active(s) (statuts %s)",
        maille,
        len(masquee),
        masquee[COLONNE_PRODUIT].nunique(),
        rapport.total_masque,
        rapport.anomalies_actives,
        list(statuts),
    )
    return masquee, rapport


def exiger_historique_servable(
    rapport: RapportPreparation,
    produit: str,
    *,
    seuil: str = "jours_contractuels",
    exiger_fraicheur: bool = True,
) -> None:
    """Transforme le constat en VERDICT pour un produit, ou leve.

    Fonction separee de :func:`preparer_historique` a dessein : preparer et
    refuser sont deux responsabilites. Un batch veut traverser un produit en
    defaut sans s'arreter (il lira le rapport) ; un appel unitaire veut un echec
    franc (il appellera cette fonction).

    Raises
    ------
    HistoriqueInsuffisant
        Profondeur OBSERVABLE sous le seuil demande, ou produit absent de la
        grille preparee.
    DonneesInvalides
        Fraicheur non nominale : historique en retard, ou en avance sur `t` —
        ce dernier cas etant une fuite.
    """
    etat = rapport.historique.produits.get(produit)
    if etat is None:
        raise HistoriqueInsuffisant(
            f"{produit!r} : absent de l'historique prepare. Aucune feature de "
            f"decalage ne peut etre calculee."
        )

    if exiger_fraicheur and etat.retard_creneaux is not None:
        if etat.retard_creneaux < 0:
            raise DonneesInvalides(
                f"{produit!r} : l'historique depasse {rapport.instant_prevu} d'un "
                f"pas ou plus (retard_creneaux={etat.retard_creneaux}). Predire en "
                f"lisant la cible serait une fuite."
            )
        if etat.retard_creneaux > 0:
            raise DonneesInvalides(
                f"{produit!r} : {etat.retard_creneaux} creneau(x) de retard sur "
                f"l'attendu. La tolerance est de ZERO creneau ; les creneaux "
                f"manquants ne sont pas fabriques."
            )

    seuil_jours = HISTORIQUE_ML[rapport.maille][seuil]
    jours = rapport.profondeur_observable.get(produit, 0.0)
    if jours < seuil_jours:
        raise HistoriqueInsuffisant(
            f"{produit!r} : {jours:.2f} jours d'historique OBSERVABLE (NA du "
            f"referentiel d'anomalies deduits), sous le seuil {seuil} de "
            f"{seuil_jours} jours (maille {rapport.maille}). Aucune valeur n'est "
            f"fabriquee pour combler la fenetre."
        )


__all__ = [
    "COLONNE_TRACE",
    "RapportPreparation",
    "exiger_historique_servable",
    "preparer_historique",
]
