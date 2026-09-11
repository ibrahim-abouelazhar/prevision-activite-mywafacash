"""Preparation de l'historique d'inference : table agregee -> grille complete (P5-B).

Ce module est la CHARNIERE entre la source de donnees et le feature engineering.
Il recoit la table agregee du contrat P5-A — ``produit``, ``slot_start``,
``nbre_transaction`` — et rend la grille temporelle complete que
`src.features` suppose sans jamais la verifier.

    table agregee (creuse)  ->  [P5-B]  ->  grille complete  ->  [P5-C] features

Il ne calcule AUCUNE feature : ni decalage, ni fenetre glissante, ni variable
temporelle ou calendaire. Ces trois familles appartiennent a P5-C.

Reutilisation, pas reimplementation
-----------------------------------
La grille est construite par :func:`src.data.aggregation.completer_grille`,
c'est-a-dire par LA FONCTION D'ENTRAINEMENT elle-meme. Ce module ne refait pas
son travail : il l'ADAPTE, parce que ses deux extremites ne collent pas au
contrat d'inference.

+----------------------------------+---------------------------------------------+
| Ce que `completer_grille` attend | Ce que l'inference apporte                  |
+==================================+=============================================+
| colonnes ``date`` + ``slot``     | une seule colonne ``slot_start``            |
| (convention 1-96)                |                                             |
+----------------------------------+---------------------------------------------+
| dates par defaut =               | une fenetre glissante de N jours avant `t`, |
| ``donnees.date_debut/date_fin``  | qui n'a aucune raison de coincider          |
+----------------------------------+---------------------------------------------+
| MEMES dates pour TOUS les        | des produits nes a des dates differentes    |
| produits (produit cartesien      | (mesure : 2025-01-01 a 2026-06-19 sur les   |
| global)                          | 46 produits du panel) — cf. `_bornes_produit`|
+----------------------------------+---------------------------------------------+

L'adaptation se limite donc a trois choses : traduire ``slot_start`` en
``(date, slot)``, choisir les bornes PAR PRODUIT, et retraduire en
``slot_start``. Le remplissage a zero, le controle de cardinalite et le typage
``Int32`` restent ceux de l'entrainement, bit pour bit.

La distinction zero / inconnu / hors-historique
-----------------------------------------------
C'est la raison d'etre du module. Trois absences differentes, qui ne doivent
jamais etre confondues (contrat zero/NaN, `src.data.aggregation`) :

+---+--------------------------------+---------------------------------------------+
| A | creneau sans transaction       | ``0`` — la grille le CREE                   |
+---+--------------------------------+---------------------------------------------+
| B | valeur inconnue (incident,     | ``pd.NA`` — la grille le PRESERVE, il entre |
|   | retard de la source)           | en ``NA`` et ressort en ``NA``              |
+---+--------------------------------+---------------------------------------------+
| C | avant le debut de l'historique | rien — la grille ne descend PAS sous la     |
|   | reel du produit                | premiere observation du produit             |
+---+--------------------------------+---------------------------------------------+

Le cas B est le plus perfide : un retard de collecte remonte comme une absence
de ligne, exactement comme le cas A. Rien, DANS UNE LIGNE, ne les distingue. La
seule defense est TEMPORELLE — le retard se voit au BORD, pas au milieu — et
c'est pourquoi le remplissage a zero est borne au dernier creneau observe et
jamais au-dela (:func:`_tronquer_au_dernier_observe`).

Le cas C est celui que `completer_grille` traiterait mal si on l'appelait avec
des bornes globales : elle inventerait des zeros sur des mois ou le produit
n'existait pas encore. L'entrainement s'en protege APRES coup, par
``_tronquer_cycle_de_vie``. En inference on s'en protege AVANT, en ne
fabriquant jamais ces lignes.

Ce module ne DECIDE pas de servir ou non
----------------------------------------
Il constate et rapporte (:class:`RapportHistorique`). Refuser une prevision
pour cause d'historique court ou en retard est une decision de P5-E, qui
dispose du contexte d'appel. Rendre un statut ici forcerait la politique dans
la couche de preparation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from src.data.aggregation import CLE_PANEL, completer_grille
from src.inference.contrat_donnees import (
    COLONNE_CIBLE,
    COLONNE_INSTANT,
    COLONNE_PRODUIT,
    CRENEAUX_PAR_JOUR,
    HISTORIQUE_ML,
    PAS_PAR_MAILLE,
    controler_table_agregee,
)
from src.inference.exceptions import DonneesInvalides

logger = logging.getLogger(__name__)

#: Nom de la cible dans le panel d'entrainement. La table agregee la nomme
#: `nbre_transaction` (contrat P5-A) ; `src.features` attend `nb_transactions`.
#: La traduction se fait ici, une fois, et pas dans chaque appelant.
COLONNE_CIBLE_PANEL = "nb_transactions"

#: Colonnes de la grille rendue, dans l'ordre. `slot_start` est CONSERVE en plus
#: de (`date`, `slot`/`heure`) : c'est la cle du contrat d'inference, et P5-C en
#: aura besoin pour se raccorder a `DemandePrevision.instant`.
COLONNES_SORTIE = {
    "15min": [COLONNE_PRODUIT, COLONNE_INSTANT, "date", "slot", COLONNE_CIBLE_PANEL],
    "heure": [COLONNE_PRODUIT, COLONNE_INSTANT, "date", "heure", COLONNE_CIBLE_PANEL],
}


@dataclass(frozen=True)
class EtatProduit:
    """Ce que l'on sait de l'historique d'UN produit, apres construction.

    Aucun de ces champs n'est un verdict : ce sont les mesures qui permettront
    a P5-E d'en rendre un.

    Attributes
    ----------
    premiere_observation, derniere_observation : pandas.Timestamp
        Bornes REELLES de l'historique du produit, apres completion. La grille
        ne sort jamais de cet intervalle (cas C ci-dessus).
    creneaux : int
        Nombre de lignes de la grille pour ce produit.
    creneaux_observes : int
        Nombre de creneaux presents dans la table d'ENTREE, avant completion.
        L'ecart avec `creneaux` est le nombre de zeros fabriques.
    creneaux_inconnus : int
        Nombre de creneaux a ``pd.NA`` — valeurs inconnues PRESERVEES, jamais
        transformees en zero.
    creneaux_densifies : int
        Nombre de creneaux de bord droit fabriques a zero parce que le batch a
        PROUVE avoir couvert la periode (voir `couverture` dans
        :func:`construire_historique`). Vaut ``0`` sans couverture fournie,
        c'est-a-dire dans tout le comportement anterieur.

        Ils sont comptes SEPAREMENT parce qu'ils ne sont pas de la meme nature
        que les zeros de `creneaux_completes` : ceux-la comblent l'INTERIEUR
        d'un historique deja borne par deux observations reelles, ceux-ci
        ETENDENT son bord droit. La profondeur d'historique d'un produit ne
        doit pas grandir parce qu'il est reste silencieux : c'est ce que
        `src.inference.preparation._profondeur_observable` deduit pour que le
        seuil contractuel de 28 jours ne puisse pas etre franchi sur des zeros
        fabriques.
    jours : float
        Profondeur de l'historique, en jours, bornes incluses.
    retard_creneaux : int | None
        Ecart de fraicheur, en creneaux, par rapport a la derniere observation
        exigee (``instant_prevu - un pas``). ``0`` = nominal, ``> 0`` = retard,
        ``< 0`` = la table depasse `t - 1 pas`, donc fuite. ``None`` si aucun
        `instant_prevu` n'a ete fourni.
    """

    produit: str
    premiere_observation: pd.Timestamp
    derniere_observation: pd.Timestamp
    creneaux: int
    creneaux_observes: int
    creneaux_inconnus: int
    jours: float
    retard_creneaux: int | None = None
    creneaux_densifies: int = 0

    @property
    def creneaux_completes(self) -> int:
        """Nombre de creneaux fabriques a zero par la completion (cas A)."""
        return self.creneaux - self.creneaux_observes

    def profondeur_suffisante(
        self, maille: str, niveau: str = "jours_contractuels"
    ) -> bool:
        """Compare la profondeur disponible a l'un des trois seuils de P5-A.

        `niveau` vaut ``jours_calculables``, ``jours_contractuels`` ou
        ``jours_recommandes``. Voir :data:`HISTORIQUE_ML`.
        """
        return self.jours >= HISTORIQUE_ML[maille][niveau]

    @property
    def est_a_jour(self) -> bool:
        """Vrai si la fraicheur est nominale (zero creneau d'ecart)."""
        return self.retard_creneaux == 0


@dataclass(frozen=True)
class RapportHistorique:
    """Constat global de la preparation, un :class:`EtatProduit` par produit."""

    maille: str
    instant_prevu: pd.Timestamp | None
    produits: dict[str, EtatProduit] = field(default_factory=dict)
    avertissements: list[str] = field(default_factory=list)

    @property
    def produits_en_retard(self) -> list[str]:
        """Produits dont la derniere observation precede l'attendu (cas B au bord)."""
        return sorted(
            nom
            for nom, etat in self.produits.items()
            if etat.retard_creneaux is not None and etat.retard_creneaux > 0
        )

    @property
    def produits_en_avance(self) -> list[str]:
        """Produits dont la table depasse ``t - 1 pas`` : risque de fuite."""
        return sorted(
            nom
            for nom, etat in self.produits.items()
            if etat.retard_creneaux is not None and etat.retard_creneaux < 0
        )

    def produits_trop_courts(self, niveau: str = "jours_contractuels") -> list[str]:
        """Produits sous le seuil de profondeur demande."""
        return sorted(
            nom
            for nom, etat in self.produits.items()
            if not etat.profondeur_suffisante(self.maille, niveau)
        )


def _verifier_maille(maille: str) -> None:
    if maille not in PAS_PAR_MAILLE:
        raise ValueError(
            f"maille {maille!r} inconnue. Attendu : {sorted(PAS_PAR_MAILLE)} — "
            "la maille 'jour' releve des regles gelees de Classe 2, qui "
            "n'utilisent pas ce composant."
        )


def _decouper_instant(instants: pd.Series, maille: str) -> pd.DataFrame:
    """Traduit `slot_start` vers les colonnes internes du panel.

    Conventions reprises de `src.data.aggregation.calculer_slot` et de
    `src.data.reaggregation` — elles ne sont pas redefinies ici :

        date  = slot_start.dt.normalize()
        slot  = (heure * 60 + minute) // 15 + 1     convention 1-96
        heure = slot_start.dt.hour                  convention 0-23
    """
    date = instants.dt.normalize()
    if maille == "15min":
        pas_minutes = 1440 // CRENEAUX_PAR_JOUR["15min"]
        minutes = instants.dt.hour * 60 + instants.dt.minute
        return pd.DataFrame(
            {"date": date, "slot": (minutes // pas_minutes + 1).astype("int16")}
        )
    return pd.DataFrame({"date": date, "heure": instants.dt.hour.astype("int8")})


def _recomposer_instant(grille: pd.DataFrame, maille: str) -> pd.Series:
    """Reconstruit `slot_start` depuis (`date`, `slot`/`heure`).

    Inverse exact de :func:`_decouper_instant`, et identique a
    `src.data.reaggregation.horodatage` — reproduite ici plutot qu'importee
    parce que cette derniere exige un `config` complet pour retrouver
    `slots_par_jour`, information que la maille donne deja.
    """
    if maille == "15min":
        pas_minutes = 1440 // CRENEAUX_PAR_JOUR["15min"]
        return grille["date"] + pd.to_timedelta(
            (grille["slot"] - 1) * pas_minutes, unit="m"
        )
    return grille["date"] + pd.to_timedelta(grille["heure"], unit="h")


def _bornes_produit(instants: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Bornes de la grille d'UN produit : ses propres premiere et derniere observations.

    **Ce sont des bornes locales, pas les extremes globaux du lot.** Deux
    raisons, dans cet ordre d'importance :

    1. *Ne pas inventer de zeros avant la naissance du produit* (cas C). Sur le
       panel reel, les dates de premiere activite s'etalent de 2025-01-01 a
       2026-06-19. Aligner tous les produits sur le min global fabriquerait des
       mois d'inactivite fictive pour les plus jeunes — precisement ce que
       `_tronquer_cycle_de_vie` retire a l'entrainement.
    2. *Ne pas masquer un retard de la source* (cas B). Etendre un produit en
       retard jusqu'au max global le remplirait de zeros et rendrait son retard
       invisible au controle de fraicheur.

    Les bornes sont ensuite NORMALISEES A LA JOURNEE par
    :func:`_completer_un_produit` : `completer_grille` construit un produit
    cartesien dates x creneaux, donc toute journee presente l'est avec ses 96
    (resp. 24) creneaux. C'est le comportement voulu au bord GAUCHE — la journee
    de naissance existe en entier, le produit n'a simplement rien enregistre
    avant sa premiere transaction — mais il faut le defaire au bord DROIT, ce que
    fait :func:`_tronquer_au_dernier_observe`.
    """
    return instants.min(), instants.max()


def _dernier_creneau_couvert(
    couverture: pd.Timestamp, instant_prevu: pd.Timestamp | None, maille: str
) -> pd.Timestamp | None:
    """Debut du dernier creneau que le batch a PROUVE avoir traite entierement.

    C'est la seule traduction, dans ce module, de la notion de couverture. Elle
    reprend a l'identique le critere deja pose par
    :func:`src.api.service_activite.est_traitee` — « une periode est traitee si
    et seulement si sa borne de FIN est atteinte par le watermark » :

        creneau [s, s + pas[  couvert  <=>  s + pas <= couverture

    d'ou le dernier debut couvert : ``floor(couverture - pas)``. La soustraction
    du pas AVANT l'arrondi n'est pas un detail. Un watermark a 09:10 (le cas
    reel du flux `demo_p8_6a`) laisse le creneau [09:00, 09:15[ INCOMPLET :
    arrondir 09:10 a 09:00 le declarerait couvert et fabriquerait un zero sur
    un comptage partiel. En retranchant d'abord le pas, on obtient 08:45, dont
    la fin — 09:00 — est bien atteinte.

    Le resultat est ensuite PLAFONNE a ``instant_prevu - pas``. Ce plafond est
    la barriere anti-fuite structurelle de la densification : meme une
    couverture aberrante, posterieure a l'instant a prevoir, ne peut pas faire
    naitre une ligne a `t` ni au-dela.

    Returns
    -------
    pandas.Timestamp | None
        ``None`` si aucun creneau ne peut etre declare couvert, ou si
        `instant_prevu` est absent : sans instant cible, il n'y a pas de plafond
        anti-fuite a appliquer, et on ne densifie donc pas.
    """
    if instant_prevu is None:
        return None

    pas = PAS_PAR_MAILLE[maille]
    dernier = (pd.Timestamp(couverture) - pas).floor(pas)
    plafond = instant_prevu - pas
    return plafond if dernier > plafond else dernier


def _tronquer_au_dernier_observe(
    grille: pd.DataFrame, derniers: dict[str, pd.Timestamp]
) -> pd.DataFrame:
    """Retire les creneaux fabriques APRES la derniere observation d'un produit.

    `completer_grille` raisonne en JOURNEES entieres. Si la derniere observation
    d'un produit tombe a 10:15, elle fabrique quand meme les creneaux 10:30 a
    23:45 de cette journee, a zero.

    Ces zeros seraient FAUX au sens du contrat : rien ne dit qu'il n'y a pas eu
    de transaction apres 10:15 — la source n'est simplement pas allee plus loin.
    Les garder ferait pire que mentir : ils rendraient le controle de fraicheur
    AVEUGLE, puisque `max(slot_start)` remonterait a 23:45 quelle que soit la
    realite de la collecte.
    """
    dernier_attendu = grille[COLONNE_PRODUIT].map(derniers)
    garde = grille[COLONNE_INSTANT] <= dernier_attendu
    retirees = int((~garde).sum())
    if retirees:
        logger.info(
            "Bord droit : %d creneau(x) fabrique(s) au-dela de la derniere "
            "observation ont ete retire(s) (ils masqueraient un retard de source).",
            retirees,
        )
    return grille[garde]


def _controler_forme_entree(table: pd.DataFrame, maille: str) -> None:
    """Controles de FORME, via le validateur de P5-A. Jamais contourne.

    :func:`controler_table_agregee` est appele tel quel, puis ses anomalies sont
    TRIEES : celles de forme sont bloquantes, celles de completude et de
    profondeur ne le sont pas ici.

    Le tri n'est pas une indulgence, c'est une question de place dans la chaine.
    Le validateur repond a « cette table est-elle deja conforme ? » ; ce module
    repond a « comment la rendre conforme ? ». Lui exiger une grille complete en
    ENTREE le rendrait inutile : il n'aurait plus rien a completer. Les memes
    controles redeviennent bloquants en SORTIE, ou ils doivent tous passer —
    c'est ce que verifie :func:`verifier_grille_conforme`.
    """
    rapport = controler_table_agregee(table, maille, instant_prevu=None)

    # Une anomalie de completude ou de profondeur decrit ce que ce module vient
    # reparer ou mesurer ; toutes les autres decrivent une table qu'aucune
    # completion ne sauvera.
    reparables = ("creneau(x) manquant(s)", "jours d'historique")
    bloquantes = [
        a for a in rapport.anomalies if not any(motif in a for motif in reparables)
    ]
    if bloquantes:
        raise DonneesInvalides(
            "Table agregee inexploitable par la preparation d'historique :\n  - "
            + "\n  - ".join(bloquantes)
        )


def _completer_un_produit(
    groupe: pd.DataFrame,
    produit: str,
    debut: pd.Timestamp,
    fin: pd.Timestamp,
    maille: str,
) -> pd.DataFrame:
    """Delegue la completion d'un produit a `completer_grille`.

    Toute la logique de grille — produit cartesien, `reindex`, `fillna(0)`,
    typage `Int32`, controle de cardinalite — est celle de l'entrainement.
    Cette fonction ne fait que preparer ses arguments et defaire le codage
    horaire quand la maille est `heure`.
    """
    creneaux = CRENEAUX_PAR_JOUR[maille]
    dates = pd.date_range(debut.normalize(), fin.normalize(), freq="D")
    config_grille = {"grille": {"slots_par_jour": creneaux}}

    agregat = groupe.copy()
    if maille == "heure":
        # `completer_grille` ne connait que `slot`. A la maille horaire on lui
        # presente `heure + 1` comme un slot de convention 1-24, et on defait la
        # translation en sortie. C'est la SEULE gymnastique de ce module : elle
        # evite d'ecrire une deuxieme fonction de grille pour 24 creneaux.
        agregat = agregat.rename(columns={"heure": "slot"})
        agregat["slot"] = (agregat["slot"] + 1).astype("int16")

    # `completer_grille` applique `fillna(0)` sur la cible : elle ne fait PAS la
    # difference entre une ligne absente (a completer a zero) et une ligne
    # presente dont la valeur est declaree INCONNUE. A l'entrainement la question
    # ne se pose pas — le masque d'anomalies passe APRES elle, jamais avant.
    # En inference, la table peut deja porter des `pd.NA`. On memorise donc les
    # creneaux inconnus AVANT l'appel, et on les restaure APRES : la fonction
    # d'entrainement reste utilisee telle quelle, sans etre modifiee ni copiee.
    inconnus = agregat.loc[
        agregat[COLONNE_CIBLE_PANEL].isna(), ["date", "slot"]
    ]

    complet = completer_grille(
        agregat[CLE_PANEL + [COLONNE_CIBLE_PANEL]],
        config_grille,
        produits=[produit],
        dates=dates,
    )
    if len(inconnus):
        a_restaurer = pd.MultiIndex.from_frame(inconnus)
        masque = pd.MultiIndex.from_frame(complet[["date", "slot"]]).isin(a_restaurer)
        complet.loc[masque, COLONNE_CIBLE_PANEL] = pd.NA
    # `completer_grille` rend `produit` en `category` a un seul niveau. Le
    # reconcatener tel quel melangerait des categories disjointes ; on revient
    # au `str`, et P5-C reappliquera les niveaux GELES de l'artefact (P5-A §12).
    complet[COLONNE_PRODUIT] = complet[COLONNE_PRODUIT].astype(str)

    if maille == "heure":
        complet["heure"] = (complet["slot"] - 1).astype("int8")
        complet = complet.drop(columns="slot")
    return complet


def construire_historique(
    table: pd.DataFrame,
    maille: str,
    instant_prevu: pd.Timestamp | None = None,
    controler_entree: bool = True,
    couverture: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, RapportHistorique]:
    """Transforme la table agregee en grille temporelle complete.

    C'est le point d'entree unique de P5-B.

    Parameters
    ----------
    table : pandas.DataFrame
        Table agregee du contrat P5-A : ``produit``, ``slot_start``,
        ``nbre_transaction``. Peut etre CREUSE — c'est le cas nominal, un
        ``GROUP BY`` SQL ne remonte pas les creneaux vides.
    maille : {"15min", "heure"}
        Maille de service. La maille ``jour`` releve des regles de Classe 2.
    instant_prevu : pandas.Timestamp, optional
        Creneau que l'on s'apprete a prevoir. Fourni, il alimente le calcul de
        fraicheur (`EtatProduit.retard_creneaux`) ; omis, celui-ci vaut ``None``.

        **Il n'est PAS impose comme borne de la grille.** Un ecart de fraicheur
        est CONSTATE, jamais comble : combler serait poser « pas de ligne
        remontee = pas de transaction », l'hypothese metier que le contrat
        zero/NaN interdit, et la decision revient a l'encadrant (P5-A §14.3).
    controler_entree : bool, default True
        Passe la table par :func:`controler_table_agregee` avant transformation.
        Voir :func:`_controler_forme_entree` pour le partage entre anomalies
        bloquantes et anomalies reparables.
    couverture : pandas.Timestamp, optional
        Instant jusqu'auquel le batch a PROUVE avoir traite toutes les
        transactions — la borne rendue par
        :func:`src.api.service_activite.watermark_batch`, et elle seule. Ce
        n'est PAS le watermark de DONNEES : celui-ci avance des qu'un seul
        produit a une transaction et n'affirme rien sur les autres.

        ``None`` (defaut) rend le comportement anterieur A L'IDENTIQUE : la
        borne droite de chaque produit reste sa derniere observation reelle, et
        aucun zero n'est fabrique. C'est le cas nominal partout ou la couverture
        est inconnue — flux absent, watermark `NULL`, source en memoire — et
        l'ignorance ne doit jamais se transformer en mesure.

        Fournie, elle corrige le FAUX RETARD des produits intermittents. La
        distinction est celle, deja posee en P9-3c puis en P9-4, entre les deux
        sens d'une ligne absente :

            ligne presente                     -> valeur reelle, conservee
            absente + periode COUVERTE         -> 0, l'absence est une MESURE
            absente + periode NON couverte     -> rien, l'absence est une
                                                  IGNORANCE, et le retard sera
                                                  constate puis refuse

        Seule la borne DROITE est concernee, et seulement vers l'avant :
        `max(derniere observation, dernier creneau couvert)`. La borne gauche
        n'est jamais touchee — un produit ne recoit aucun zero avant sa
        premiere transaction — et le plafond `instant_prevu - pas` interdit
        structurellement d'atteindre `t`.

    Returns
    -------
    tuple[pandas.DataFrame, RapportHistorique]
        La grille complete et le constat par produit.

    Raises
    ------
    DonneesInvalides
        Colonnes absentes ou mal typees, doublon sur ``(produit, slot_start)``,
        creneau non aligne sur le pas de la maille, table vide.
    """
    _verifier_maille(maille)
    if instant_prevu is not None and not isinstance(instant_prevu, pd.Timestamp):
        raise TypeError(
            f"instant_prevu doit etre un pandas.Timestamp, recu "
            f"{type(instant_prevu).__name__}"
        )

    if controler_entree:
        _controler_forme_entree(table, maille)

    travail = table[[COLONNE_PRODUIT, COLONNE_INSTANT, COLONNE_CIBLE]].copy()
    # `str` et non `category` : `completer_grille` trie les produits, et trier un
    # `category` suit l'ordre des CODES, pas l'ordre alphabetique (P5-A §11.5).
    travail[COLONNE_PRODUIT] = travail[COLONNE_PRODUIT].astype(str)

    # Cible en Int32 nullable DES L'ENTREE : c'est le seul type qui porte a la
    # fois les entiers et `pd.NA`. Un float64 ferait passer un NA d'entree pour
    # un NaN de calcul, et un int64 ne pourrait pas le porter du tout.
    travail = travail.rename(columns={COLONNE_CIBLE: COLONNE_CIBLE_PANEL})
    travail[COLONNE_CIBLE_PANEL] = travail[COLONNE_CIBLE_PANEL].astype("Int32")

    observes = travail.groupby(COLONNE_PRODUIT, observed=True).size().to_dict()
    inconnus_entree = int(travail[COLONNE_CIBLE_PANEL].isna().sum())

    travail = pd.concat(
        [travail, _decouper_instant(travail[COLONNE_INSTANT], maille)], axis=1
    )

    # Une grille PAR PRODUIT : les bornes different d'un produit a l'autre, et
    # un unique produit cartesien global inventerait des zeros hors cycle de vie.
    morceaux: list[pd.DataFrame] = []
    derniers: dict[str, pd.Timestamp] = {}
    densifies: dict[str, int] = {}

    # Borne de densification, calculee UNE fois : elle ne depend pas du produit.
    # `None` = aucune densification, donc comportement anterieur a l'identique.
    couvert = (
        None
        if couverture is None
        else _dernier_creneau_couvert(couverture, instant_prevu, maille)
    )

    for produit, groupe in travail.groupby(COLONNE_PRODUIT, observed=True, sort=True):
        debut, fin = _bornes_produit(groupe[COLONNE_INSTANT])
        # Extension du bord droit, et d'AUCUNE autre borne. `max` et non
        # remplacement : un produit dense, dont la derniere observation atteint
        # deja le dernier creneau couvert, garde exactement sa borne — la
        # densification est alors l'identite, ligne pour ligne.
        densifies[str(produit)] = 0
        if couvert is not None and couvert > fin:
            densifies[str(produit)] = int((couvert - fin) / PAS_PAR_MAILLE[maille])
            fin = couvert
        derniers[str(produit)] = fin
        morceaux.append(
            _completer_un_produit(
                groupe.drop(columns=COLONNE_INSTANT), str(produit), debut, fin, maille
            )
        )

    grille = pd.concat(morceaux, ignore_index=True)
    grille[COLONNE_INSTANT] = _recomposer_instant(grille, maille)
    grille = _tronquer_au_dernier_observe(grille, derniers)

    # Tri (produit, slot_start) et index a plat : preconditions de `verifier_tri`
    # et de tous les `groupby(...).shift(...)` de P5-C (P5-A §11).
    grille = grille.sort_values(
        [COLONNE_PRODUIT, COLONNE_INSTANT], kind="mergesort"
    ).reset_index(drop=True)
    grille = grille[COLONNES_SORTIE[maille]]

    inconnus_sortie = int(grille[COLONNE_CIBLE_PANEL].isna().sum())
    if inconnus_sortie != inconnus_entree:
        # Invariant du contrat zero/NaN : la completion CREE des zeros, elle ne
        # touche jamais aux valeurs inconnues deja presentes.
        raise DonneesInvalides(
            f"Valeurs inconnues alterees par la completion : {inconnus_entree} "
            f"en entree, {inconnus_sortie} en sortie. Un pd.NA a ete transforme "
            f"en zero ou inversement — le contrat zero/NaN est rompu."
        )

    rapport = _constater(grille, maille, instant_prevu, observes, densifies)
    logger.info(
        "Grille %s construite : %d lignes | %d produits | %d creneau(x) complete(s) "
        "a zero | %d inconnu(s) preserve(s)",
        maille,
        len(grille),
        grille[COLONNE_PRODUIT].nunique(),
        sum(e.creneaux_completes for e in rapport.produits.values()),
        inconnus_sortie,
    )
    return grille, rapport


def verifier_grille_conforme(
    grille: pd.DataFrame, maille: str, instant_prevu: pd.Timestamp | None = None
) -> None:
    """Repasse la grille CONSTRUITE au validateur de P5-A, en mode strict.

    C'est la boucle qui ferme P5-B : ce que ce module produit doit satisfaire
    integralement le contrat que P5-A a specifie — completude comprise, cette
    fois. Toute anomalie est bloquante.

    La grille interne porte `nb_transactions` (nom du panel) ; le validateur
    attend `nbre_transaction` (nom du contrat). La traduction se fait le temps
    du controle, sans modifier la grille.
    """
    controler_table_agregee(
        grille.rename(columns={COLONNE_CIBLE_PANEL: COLONNE_CIBLE}),
        maille,
        instant_prevu=instant_prevu,
        lever=True,
    )


def _constater(
    grille: pd.DataFrame,
    maille: str,
    instant_prevu: pd.Timestamp | None,
    observes: dict[str, int],
    densifies: dict[str, int] | None = None,
) -> RapportHistorique:
    """Mesure l'etat de chaque produit. Ne rend AUCUN verdict de service."""
    densifies = densifies or {}
    pas = PAS_PAR_MAILLE[maille]
    attendu = instant_prevu - pas if instant_prevu is not None else None
    etats: dict[str, EtatProduit] = {}

    for produit, groupe in grille.groupby(COLONNE_PRODUIT, observed=True):
        instants = groupe[COLONNE_INSTANT]
        premiere, derniere = instants.min(), instants.max()
        retard = None
        if attendu is not None:
            retard = int(round((attendu - derniere) / pas))

        etats[str(produit)] = EtatProduit(
            produit=str(produit),
            premiere_observation=premiere,
            derniere_observation=derniere,
            creneaux=len(groupe),
            creneaux_observes=int(observes.get(str(produit), 0)),
            creneaux_inconnus=int(groupe[COLONNE_CIBLE_PANEL].isna().sum()),
            # Bornes INCLUSES : du premier au dernier creneau il y a
            # `(derniere - premiere)` de duree, plus le pas du dernier creneau.
            jours=float((derniere - premiere + pas) / pd.Timedelta(days=1)),
            retard_creneaux=retard,
            creneaux_densifies=int(densifies.get(str(produit), 0)),
        )

    rapport = RapportHistorique(
        maille=maille, instant_prevu=instant_prevu, produits=etats
    )

    for nom in rapport.produits_en_avance:
        rapport.avertissements.append(
            f"{nom} : la table depasse {attendu}, derniere observation "
            f"{etats[nom].derniere_observation}. Predire en lisant la cible est "
            f"une fuite — a refuser en P5-E."
        )
    for nom in rapport.produits_en_retard:
        rapport.avertissements.append(
            f"{nom} : {etats[nom].retard_creneaux} creneau(x) de retard sur "
            f"l'attendu {attendu}. La tolerance technique est de ZERO creneau ; "
            f"les creneaux manquants n'ont PAS ete completes a zero — un retard "
            f"de collecte n'est pas une absence d'activite."
        )
    for nom in rapport.produits_trop_courts("jours_contractuels"):
        etat = etats[nom]
        seuils = HISTORIQUE_ML[maille]
        niveau = (
            "sous le seuil CALCULABLE"
            if etat.jours < seuils["jours_calculables"]
            else "sous le seuil contractuel"
        )
        rapport.avertissements.append(
            f"{nom} : {etat.jours:.2f} jours d'historique, {niveau} "
            f"({seuils['jours_calculables']} / {seuils['jours_contractuels']} "
            f"jours). moy_meme_creneau_28j serait calculee sur une fenetre "
            f"partielle — a arbitrer en P5-E."
        )
    return rapport


def profondeur_a_charger(
    instant_prevu: pd.Timestamp, maille: str, jours: int | None = None
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Fenetre d'historique a demander a la source pour prevoir `instant_prevu`.

    Rend ``(debut, fin)`` INCLUS, en `slot_start`. La borne haute est
    ``instant_prevu - un pas`` : le creneau `t` lui-meme n'est jamais charge,
    sans quoi `lag_1` designerait la cible (P5-A §7).

    `jours` par defaut vaut ``jours_recommandes`` (90), pas le strict
    necessaire : la marge absorbe les `min_periods` partiels de
    `moy_meme_creneau_28j` et un retard de plusieurs jours de la source. Rien
    n'oblige a s'y tenir — le parametre est explicite pour que le choix soit
    celui de l'appelant, pas un implicite du module.

    Cette fonction ne LIT rien : elle calcule des bornes. Le branchement a la
    base de donnees appartient a P5-D.
    """
    _verifier_maille(maille)
    if jours is None:
        jours = HISTORIQUE_ML[maille]["jours_recommandes"]
    if jours <= 0:
        raise ValueError(f"jours doit etre strictement positif, recu {jours}")

    fin = instant_prevu - PAS_PAR_MAILLE[maille]
    debut = (instant_prevu - pd.Timedelta(days=jours)).normalize()
    return debut, fin


__all__ = [
    "COLONNES_SORTIE",
    "COLONNE_CIBLE_PANEL",
    "EtatProduit",
    "RapportHistorique",
    "construire_historique",
    "profondeur_a_charger",
    "verifier_grille_conforme",
]
