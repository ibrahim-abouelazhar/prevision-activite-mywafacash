"""Construction du vecteur de features d'inference (etape P5-C).

Ce module est la troisieme charniere de la chaine :

    table agregee  ->  [P5-A] controle  ->  [P5-B] grille complete
                   ->  [P5-C] FEATURES  ->  [P5-D+] LightGBM

Il repond a une seule question :

    « comment obtenir, pour un produit et un creneau `t`, EXACTEMENT le vecteur
      de features que le modele a vu a l'entrainement ? »

AUCUNE FORMULE N'EST REECRITE ICI
---------------------------------
C'est la contrainte structurante du module, et elle est litterale : les trois
familles de variables sont produites par les fonctions de `src.features`
appelees telles quelles, dans l'ordre de `build_features.construire` :

    temporal_features.ajouter_variables_temporelles   (cyclique, position mois)
    calendar_features.ajouter_variables_calendaires   (Ramadan, Aids, feries,
                                                       + regime tarifaire)
    lag_rolling_features.ajouter_decalages            (lag_*)
    lag_rolling_features.ajouter_fenetres_glissantes  (moy_*, ect_*)
    lag_rolling_features.ajouter_fenetres_meme_creneau(moy_meme_creneau_*j)

Une divergence de formule entre entrainement et inference serait SILENCIEUSE :
le modele predirait des nombres plausibles sur des variables qui ne veulent plus
dire la meme chose. La seule defense certaine est de n'avoir qu'un seul code.

CE QUE FAIT CE MODULE, ET LUI SEUL
-----------------------------------
Quatre choses, toutes d'orchestration :

1. AJOUTER LA LIGNE FUTURE. Le feature engineering calcule des variables POUR
   les lignes qu'on lui donne. Le creneau `t` n'existe pas dans l'historique
   (par construction : P5-B le tronque a `t - 1 pas`). Sans ligne pour `t`,
   aucune feature de `t` n'est produite. On l'ajoute donc, avec
   ``nb_transactions = pd.NA`` — jamais une valeur inventee ;
2. CHOISIR LES ETAPES DE `build_features` QUI S'APPLIQUENT. Plusieurs de ses
   etapes sont propres a l'entrainement et seraient FAUSSES en inference
   (troncature du cycle de vie, retrait de la montee en charge, decoupage
   train/test) : voir :func:`_pourquoi_pas_construire`. Aucune n'est
   reimplementee, elles sont simplement NON APPELEES ;
3. ALIGNER SUR LE CONTRAT DU MODELE. Noms, ordre, dtypes et surtout MODALITES
   categorielles viennent de l'artefact (`ModeleCharge`), jamais du lot ;
4. REFUSER PLUTOT QUE COMBLER. Historique trop court, feature absente,
   calendrier non couvert : chacun leve ou se signale. Aucun remplissage a zero.

LA LIGNE FUTURE PORTE `pd.NA`, ET C'EST LOAD-BEARING
-----------------------------------------------------
`nb_transactions[t] = pd.NA` n'est pas une commodite : c'est la garantie
anti-fuite. Tous les decalages et fenetres sont calcules par `groupby.shift(k)`
avec `k >= 1` et par `shift(1).rolling(...)`. La valeur de `t` n'entre donc
JAMAIS dans une feature de `t`. Poser `pd.NA` rend en outre la fuite
IMPOSSIBLE A ECRIRE par accident : une feature qui lirait `t` ressortirait
manquante, et la validation la rejetterait bruyamment.

Le test `test_inference_features.py::test_perturber_la_cible_future_ne_change_rien`
verifie la propriete par perturbation, comme l'exige P5-C section 7.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.calendar.calendrier_maroc import (
    charger_referentiel_calendaire,
    couverture_par_origine,
    fin_couverture_prudente,
)
from src.features import calendar_features, lag_rolling_features, temporal_features
from src.features.build_features import FENETRES_MEME_CRENEAU
from src.inference.contrat_donnees import (
    COLONNE_INSTANT,
    COLONNE_PRODUIT,
    CRENEAUX_PAR_JOUR,
    HISTORIQUE_ML,
    PAS_PAR_MAILLE,
)
from src.inference.exceptions import (
    DonneesInvalides,
    FeaturesInvalides,
    HistoriqueInsuffisant,
)
from src.inference.historique import COLONNE_CIBLE_PANEL
from src.inference.modeles import ModeleCharge

logger = logging.getLogger(__name__)

#: Colonne de tri interne exigee par `lag_rolling_features.verifier_tri`.
#: Elle est produite par `src.data.reaggregation.horodatage` a l'entrainement ;
#: en inference `slot_start` la porte deja, on ne la recalcule donc pas.
COLONNE_HORODATAGE = "_horodatage"

#: Colonnes de TRAVAIL du panel, presentes sur la ligne cible parce que le
#: feature engineering en a besoin, mais qui ne sont pas des features du
#: contrat. Elles sont tolerees par :func:`aligner_sur_contrat` — et elles
#: seules : toute autre colonne hors contrat est refusee (P5-E).
#:
#: `produit` figure dans les DEUX ensembles selon la maille : c'est une feature
#: categorielle des deux artefacts. L'appartenance a cette liste ne le retire
#: pas du contrat — le controle teste d'abord `attendues`.
#: Features dont un NaN est LEGITIME et attendu, par construction du feature
#: engineering d'entrainement — pas un defaut de donnees.
#:
#: POURQUOI CETTE LISTE EXISTE (decision P5-E, prise sur mesure et non a priori)
#: -----------------------------------------------------------------------------
#: L'exigence « aucun NaN dans une feature requise » est FAUSSE telle quelle sur
#: ce pipeline. Mesure faite sur un vecteur strictement nominal (CMI TO WALLET,
#: 2026-05-01 10:15, 95 jours d'historique complet, aucune anomalie) : CINQ
#: features valent NaN. Refuser tout NaN interdirait donc toute prevision hors
#: Ramadan et hors regime tarifaire — c'est-a-dire la quasi-totalite de l'annee.
#:
#: Les cinq sont NaN par CONCEPTION, cote entrainement :
#:
#:   `jour_de_ramadan`, `part_de_ramadan`  `calendar_features` ligne 270 :
#:       valeur par defaut explicite `np.nan` hors Ramadan ;
#:   `distance_aid_fitr`, `distance_aid_adha`  NA hors de leur plage ;
#:   `jours_depuis_bascule`  NA pour tout produit absent du referentiel
#:       tarifaire (`regime_tarifaire = sans_objet`), cf. contrat sec. 12.
#:
#: LightGBM traite nativement le manquant, et il a ETE ENTRAINE avec ces NaN :
#: les combler — a zero ou autrement — presenterait au modele une valeur qu'il
#: n'a jamais associee a cette situation. Le contrat zero/NaN l'interdit.
#:
#: Le garde-fou utile est donc le SYMETRIQUE : un NaN sur une feature qui n'est
#: PAS de cette liste (un decalage, une fenetre glissante, une variable
#: temporelle) signale un historique troue ou trop court, et celui-la doit
#: faire refuser. C'est ce que `verifier_nan_features` applique.
FEATURES_NA_LEGITIMES = frozenset(
    {
        "jour_de_ramadan",
        "part_de_ramadan",
        "distance_aid_fitr",
        "distance_aid_adha",
        "jours_depuis_bascule",
    }
)

COLONNES_TECHNIQUES = frozenset(
    {
        COLONNE_PRODUIT,
        COLONNE_INSTANT,
        COLONNE_CIBLE_PANEL,
        COLONNE_HORODATAGE,
        "date",
        "slot",
        "heure",
        "donnee_suspecte",
    }
)


@dataclass(frozen=True)
class RapportFeatures:
    """Constat de la construction d'un vecteur de features.

    Aucun de ces champs n'est un verdict de service : ce sont les mesures qui
    permettent a P5-D/P5-E d'en rendre un, et la trace d'audit du vecteur.

    Attributes
    ----------
    produit, instant, maille : identite de la demande servie.
    jours_historique : float
        Profondeur reellement disponible avant `instant`, bornes incluses.
    features_manquantes : list[str]
        Features du contrat absentes du DataFrame construit. Une seule suffit a
        faire lever :class:`FeaturesInvalides` — elles sont listees pour le
        diagnostic, jamais comblees.
    features_nan : list[str]
        Features presentes mais valant NaN sur la ligne cible. Elles ne sont PAS
        une erreur en soi : `distance_aid_fitr` et `jours_depuis_bascule` valent
        NA hors de leur plage par conception (cf. `calendar_features`), et
        LightGBM gere nativement le manquant. Elles sont rapportees pour que
        l'appelant puisse distinguer un NA VOULU d'un NA d'historique court.
    calendrier_couvert : bool
        Vrai si `instant` tombe dans la plage du referentiel calendaire.
    calendrier_message : str | None
        Detail du defaut de couverture, le cas echeant.
    jours_depuis_bascule : float | None
        Valeur produite pour la ligne cible, ou ``None`` si sans objet. Tracee
        parce qu'elle peut sortir de la plage vue a l'entrainement (P5-C sec. 9).
    """

    produit: str
    instant: pd.Timestamp
    maille: str
    jours_historique: float
    features_manquantes: list[str] = field(default_factory=list)
    features_nan: list[str] = field(default_factory=list)
    calendrier_couvert: bool = True
    calendrier_message: str | None = None
    jours_depuis_bascule: float | None = None


def _pourquoi_pas_construire() -> str:
    """Pourquoi `build_features.construire` n'est PAS appelee telle quelle.

    Elle est le point d'entree de l'ENTRAINEMENT et enchaine huit etapes. Cinq
    d'entre elles sont soit impossibles, soit FAUSSES en inference. Le detail est
    ici, en un seul endroit, pour que le choix soit auditable :

    +---+-------------------------------+--------------------------------------+
    | 1 | `charger_ou_reagreger`        | lit le panel COMPLET sur disque. En  |
    |   |                               | inference la donnee vient de P5-B.   |
    +---+-------------------------------+--------------------------------------+
    | 2 | `_appliquer_masque`           | masque des incidents HISTORIQUES     |
    |   |                               | declares en config. Deja applique en |
    |   |                               | amont ; le rejouer ne change rien au |
    |   |                               | creneau futur.                       |
    +---+-------------------------------+--------------------------------------+
    | 3 | `_tronquer_cycle_de_vie`      | **FAUX en inference.** Il borne      |
    |   |                               | chaque produit a sa DERNIERE activite|
    |   |                               | observee. La ligne future, qui est   |
    |   |                               | posterieure et de cible NA, serait   |
    |   |                               | systematiquement SUPPRIMEE — il n'y  |
    |   |                               | aurait plus rien a predire.          |
    +---+-------------------------------+--------------------------------------+
    | 7 | `_retirer_montee_en_charge`   | **FAUX en inference.** Il supprime   |
    |   |                               | les lignes dont le lag le plus long  |
    |   |                               | est NA. C'est une politique          |
    |   |                               | d'entrainement (ne pas apprendre sur |
    |   |                               | des variables indefinies) ; en       |
    |   |                               | inference le refus se decide sur la  |
    |   |                               | PROFONDEUR, explicitement, et se     |
    |   |                               | rapporte — il ne s'obtient pas par   |
    |   |                               | une disparition de ligne.            |
    +---+-------------------------------+--------------------------------------+
    | 8 | `_decouper` / `_reduire_...`  | `echantillon`/`actif_en_test` n'ont  |
    |   |                               | aucun sens hors entrainement, et le  |
    |   |                               | typage `category` du lot ecraserait  |
    |   |                               | les modalites GELEES de l'artefact.  |
    +---+-------------------------------+--------------------------------------+

    Les etapes 4, 5 et 6 — tri, variables temporelles, calendaires, decalages et
    fenetres — sont celles qui produisent les features. Elles sont appelees ici
    DANS LE MEME ORDRE et avec les MEMES arguments (cf.
    :func:`_appliquer_feature_engineering`).
    """
    return _pourquoi_pas_construire.__doc__ or ""


# --- Ligne future -------------------------------------------------------------


def _colonne_creneau(maille: str) -> str:
    """Nom de la colonne de creneau interne au panel, selon la maille."""
    return "slot" if maille == "15min" else "heure"


def construire_ligne_future(
    produit: str, instant: pd.Timestamp, maille: str
) -> pd.DataFrame:
    """Fabrique la ligne du creneau a prevoir, cible INCONNUE.

    Cette ligne n'est pas une observation : c'est un SUPPORT DE CALCUL. Elle
    existe uniquement pour que le feature engineering, qui produit des variables
    pour les lignes qu'on lui donne, en produise pour `t`.

    Les colonnes derivees (`date`, `slot`/`heure`) reprennent EXACTEMENT les
    conventions de `src.inference.historique._decouper_instant`, elles-memes
    reprises de `src.data.aggregation.calculer_slot` :

        date  = instant.normalize()
        slot  = (heure * 60 + minute) // 15 + 1     convention 1-96
        heure = instant.hour                        convention 0-23

    ``nb_transactions`` vaut ``pd.NA`` et JAMAIS une valeur : la cible future
    est precisement ce qu'on cherche a predire. Voir l'en-tete du module sur le
    role anti-fuite de ce NA.
    """
    if maille not in PAS_PAR_MAILLE:
        raise ValueError(
            f"maille {maille!r} inconnue. Attendu : {sorted(PAS_PAR_MAILLE)} — "
            "la maille 'jour' releve des regles gelees de Classe 2."
        )
    if not isinstance(instant, pd.Timestamp) or pd.isna(instant):
        raise TypeError("instant doit etre un pandas.Timestamp non NaT")

    pas = PAS_PAR_MAILLE[maille]
    depuis_minuit = instant - instant.normalize()
    if depuis_minuit % pas != pd.Timedelta(0):
        raise DonneesInvalides(
            f"instant {instant} n'est pas aligne sur le pas {pas} de la maille "
            f"{maille!r}. Un creneau desaligne ne correspond a aucune ligne du "
            f"panel d'entrainement."
        )

    ligne = {
        COLONNE_PRODUIT: [str(produit)],
        COLONNE_INSTANT: [instant],
        "date": [instant.normalize()],
        COLONNE_CIBLE_PANEL: pd.array([pd.NA], dtype="Int32"),
    }
    if maille == "15min":
        pas_minutes = 1440 // CRENEAUX_PAR_JOUR["15min"]
        minutes = instant.hour * 60 + instant.minute
        ligne["slot"] = np.array([minutes // pas_minutes + 1], dtype="int16")
    else:
        ligne["heure"] = np.array([instant.hour], dtype="int8")
    return pd.DataFrame(ligne)


def _assembler(
    grille: pd.DataFrame, produit: str, instant: pd.Timestamp, maille: str
) -> pd.DataFrame:
    """Concatene l'historique du produit et sa ligne future, trie pour le shift.

    L'historique est RESTREINT au produit demande. Ce n'est pas une optimisation :
    `ajouter_fenetres_meme_creneau` regroupe par `(produit, creneau)` et
    `ajouter_decalages` par `produit`, donc d'autres produits ne pourraient pas
    contaminer le resultat — mais restreindre rend l'invariant local et le
    controle de profondeur lisible sur une seule serie.
    """
    colonne_creneau = _colonne_creneau(maille)
    attendues = [
        COLONNE_PRODUIT,
        COLONNE_INSTANT,
        "date",
        colonne_creneau,
        COLONNE_CIBLE_PANEL,
    ]
    manquantes = [c for c in attendues if c not in grille.columns]
    if manquantes:
        raise DonneesInvalides(
            f"grille d'historique non conforme a la sortie de P5-B : colonnes "
            f"absentes {manquantes}. Attendu {attendues}."
        )

    passe = grille[grille[COLONNE_PRODUIT].astype(str) == str(produit)].copy()
    if passe.empty:
        raise HistoriqueInsuffisant(
            f"{produit!r} : aucun historique dans la grille fournie. Aucune "
            f"feature de decalage ne peut etre calculee."
        )

    # Garde anti-fuite structurelle : la grille ne doit RIEN contenir a `t` ni
    # au-dela. P5-B le garantit deja (troncature au dernier observe), mais une
    # grille assemblee a la main pourrait le violer, et la fuite serait muette.
    depassement = passe[passe[COLONNE_INSTANT] >= instant]
    if not depassement.empty:
        raise DonneesInvalides(
            f"{produit!r} : la grille d'historique contient "
            f"{len(depassement)} creneau(x) a {instant} ou au-dela (premier : "
            f"{depassement[COLONNE_INSTANT].min()}). Predire {instant} en lisant "
            f"cette valeur serait une fuite."
        )

    passe = passe[attendues]
    passe[COLONNE_PRODUIT] = passe[COLONNE_PRODUIT].astype(str)
    passe[COLONNE_CIBLE_PANEL] = passe[COLONNE_CIBLE_PANEL].astype("Int32")

    future = construire_ligne_future(produit, instant, maille)
    assemble = pd.concat([passe, future[attendues]], ignore_index=True)

    # `_horodatage` est la cle de tri exigee par `verifier_tri`. En inference
    # `slot_start` la porte deja, a l'identique de ce que produit `horodatage`
    # a l'entrainement : on la recopie plutot que de la recalculer.
    assemble[COLONNE_HORODATAGE] = assemble[COLONNE_INSTANT]
    assemble = assemble.sort_values(
        [COLONNE_PRODUIT, COLONNE_HORODATAGE], kind="mergesort"
    ).reset_index(drop=True)
    return assemble


# --- Calendrier ---------------------------------------------------------------


def controler_couverture_calendaire(
    instant: pd.Timestamp, referentiel: pd.DataFrame
) -> tuple[bool, str | None]:
    """Verifie que `instant` tombe dans la plage couverte par le referentiel.

    POURQUOI CE CONTROLE EXISTE — et pourquoi il ne DECIDE rien
    -----------------------------------------------------------
    `calendar_features` construit ses indicateurs par appartenance a des
    ensembles de dates : une date hors referentiel recoit `est_ferie = 0`,
    `est_ramadan = 0`, etc. Autrement dit, **« aucune donnee » et « aucun
    evenement » produisent le meme vecteur**, et rien ne les distingue en aval.

    Sur un horizon depassant le referentiel, cela reviendrait a affirmer
    silencieusement qu'aucune fete n'a lieu — affirmation d'autant moins tenable
    que les fetes religieuses sont mobiles et que le referentiel les date a
    l'observation.

    Ce controle rend donc le defaut VISIBLE. Il ne refuse pas : la politique de
    refus n'est pas tranchee (P5-C sec. 8), et l'inventer ici serait decider a la
    place de l'encadrant. Il rapporte, et :func:`construire_features` place le
    constat dans :class:`RapportFeatures` ainsi que dans le journal.

    BORNE PRUDENTE (P5-F)
    ---------------------
    La borne haute n'est PAS ``referentiel["date_fin"].max()``. Ce maximum est
    porte par le calendrier civil, a date fixe, qui court plus loin que le
    calendrier religieux, mobile et date a l'observation. Il declarerait donc
    couverts des jours ou aucune date religieuse n'est connue — exactement le
    silence que ce controle existe pour empecher. On retient
    :func:`~src.calendar.calendrier_maroc.fin_couverture_prudente`, minimum des
    bornes hautes par origine.

    Aucune date n'est ecrite dans ce module : la borne est deduite du contenu
    des CSV, et une nouvelle annee ajoutee au referentiel etend la couverture
    sans modification de Python.

    L'option la plus sure, documentee dans le rapport P5-C et NON implementee
    par defaut : refuser de servir un instant hors couverture, la prevision
    reposant alors sur une hypothese calendaire non verifiee.
    """
    if referentiel.empty:
        return False, "referentiel calendaire vide"

    debut = referentiel["date_debut"].min()
    fin = fin_couverture_prudente(referentiel)
    jour = instant.normalize()

    if jour < debut:
        return False, (
            f"{jour.date()} precede la premiere date du referentiel calendaire "
            f"({debut.date()})."
        )
    if fin is not None and jour > fin:
        detail = ", ".join(
            f"{origine} jusqu'au {bornes[1].date()}"
            for origine, bornes in sorted(couverture_par_origine(referentiel).items())
        )
        return False, (
            f"{jour.date()} depasse la couverture du referentiel calendaire "
            f"(derniere date connue de TOUTES les origines : {fin.date()} ; "
            f"{detail}). Les variables calendaires vaudront toutes zero, ce qui "
            f"est INDISTINGUABLE de « aucun evenement ce jour-la ». La borne "
            f"retenue est la PLUS PRUDENTE des origines : au-dela, le calendrier "
            f"religieux — mobile et date a l'observation — ne dit plus rien, "
            f"meme si le calendrier civil, a date fixe, va plus loin."
        )
    return True, None


# --- Feature engineering ------------------------------------------------------


def _appliquer_feature_engineering(
    assemble: pd.DataFrame,
    maille: str,
    config: dict,
    referentiel: pd.DataFrame,
) -> pd.DataFrame:
    """Applique les etapes 5 et 6 de `build_features.construire`, dans l'ordre.

    Aucune formule n'est ecrite ici : cette fonction n'est qu'une SEQUENCE
    D'APPELS, copiee sur `build_features.construire` (etapes 5 et 6) et
    comparable ligne a ligne avec elle.

    `ajouter_variables_calendaires` inclut l'appel a `ajouter_regime_tarifaire`,
    qui doit imperativement voir la ligne future : elle borne un regime a
    `date_fin` ouverte par `df["date"].max()`. Sans la ligne future dans le
    DataFrame, le creneau cible tomberait hors regime et recevrait `sans_objet`
    — une feature fausse, et silencieuse.
    """
    decalages = config["features"]["lags_slots"][maille]
    fenetres = config["features"]["rolling_windows"][maille]

    df = temporal_features.ajouter_variables_temporelles(assemble, maille, config)
    df = calendar_features.ajouter_variables_calendaires(df, referentiel)
    df = lag_rolling_features.ajouter_decalages(df, decalages)
    df = lag_rolling_features.ajouter_fenetres_glissantes(df, fenetres)
    df = lag_rolling_features.ajouter_fenetres_meme_creneau(
        df, FENETRES_MEME_CRENEAU, maille
    )
    return df


# --- Alignement sur le contrat du modele --------------------------------------


def aligner_sur_contrat(ligne: pd.DataFrame, modele: ModeleCharge) -> pd.DataFrame:
    """Range les colonnes selon `ModeleCharge.features` et fige les categories.

    Trois garanties, dans cet ordre :

    1. **Completude** — toute feature du contrat absente fait lever
       :class:`FeaturesInvalides`. Elle n'est JAMAIS creee a zero : une colonne
       absente signale une rupture entre entrainement et inference, et la
       combler produirait des previsions fausses sans aucun signal ;
    2. **Modalites GELEES** — les colonnes categorielles sont reconstruites avec
       les niveaux que porte l'ARTEFACT (`modalites_apprises`), jamais ceux du
       lot. `df["produit"].astype("category")` sur un lot mono-produit
       fabriquerait un `dtype` a une seule modalite : LightGBM lirait le code 0,
       c'est-a-dire le PREMIER produit de l'entrainement — un autre produit,
       sans la moindre erreur. C'est le mode de defaillance le plus dangereux de
       toute l'inference ;
    3. **Ordre exact** — la selection finale se fait par `modele.features`,
       jamais par une liste reconstruite : LightGBM predit sur des POSITIONS.

    Raises
    ------
    FeaturesInvalides
        Feature du contrat absente, ou modalite inconnue de l'artefact.
    """
    attendues = modele.features
    manquantes = [c for c in attendues if c not in ligne.columns]
    if manquantes:
        raise FeaturesInvalides(
            f"{modele.strategie_code} : {len(manquantes)} feature(s) du contrat "
            f"absente(s) du vecteur construit : {manquantes}. Aucune n'est "
            f"comblee — une feature absente est une rupture entre l'entrainement "
            f"et l'inference, pas une valeur a zero."
        )

    # Symetrique du controle precedent (P5-E). Une colonne HORS contrat est
    # ignoree par la selection finale `ligne.loc[:, attendues]` : le vecteur
    # rendu serait conforme et la prevision partirait, alors que la presence
    # d'une colonne inattendue signale que l'amont n'a pas produit ce que le
    # contrat decrit — decalage de version du feature engineering, jointure
    # parasite, renommage partiel. Le cout d'un faux positif est nul (l'appelant
    # ne doit presenter que le contrat) ; le cout du silence est une prevision
    # servie sur un pipeline qui a derive. On refuse donc plutot que d'ignorer.
    #
    # Les colonnes TECHNIQUES du panel ne sont pas des features : la ligne cible
    # arrive de `_appliquer_feature_engineering` avec ses colonnes de travail
    # (`produit`, `slot_start`, `date`, `nb_transactions`, `_horodatage`, ...).
    # Les exclure ici evite d'imposer a l'appelant un menage qui ne le regarde
    # pas, sans rien relacher : toute AUTRE colonne inattendue est refusee.
    inattendues = [
        c
        for c in ligne.columns
        if c not in set(attendues) and c not in COLONNES_TECHNIQUES
    ]
    if inattendues:
        raise FeaturesInvalides(
            f"{modele.strategie_code} : {len(inattendues)} colonne(s) hors "
            f"contrat presente(s) dans le vecteur : {inattendues}. Elles seraient "
            f"silencieusement ignorees par la selection finale ; leur presence "
            f"signale une derive entre le feature engineering et l'artefact."
        )

    # Index remis a plat. La ligne cible arrive avec l'index qu'elle portait dans
    # le panel enrichi (9161e ligne, par exemple) ; le conserver ferait echouer
    # toute affectation par `pd.Series` chez l'appelant — l'alignement pandas
    # produirait des NaN SANS erreur. Le vecteur rendu est une ligne unique et
    # autonome : son index est 0.
    vecteur = ligne.loc[:, attendues].copy().reset_index(drop=True)

    modalites_par_colonne = modele.modalites_apprises()
    for colonne, modalites in modalites_par_colonne.items():
        if colonne not in vecteur.columns:
            continue
        valeurs = vecteur[colonne].astype("object")
        inconnues = sorted(
            {v for v in valeurs.dropna().unique() if v not in set(modalites)}
        )
        if inconnues:
            raise FeaturesInvalides(
                f"{modele.strategie_code} : modalite(s) {inconnues} de la colonne "
                f"{colonne!r} inconnue(s) de l'artefact. Modalites apprises : "
                f"{list(modalites)}. Presenter une modalite hors de cette liste "
                f"la ferait encoder comme manquante, sans erreur."
            )
        vecteur[colonne] = pd.Categorical(valeurs, categories=modalites)

    # Les features non categorielles doivent etre numeriques : LightGBM refuse
    # un `object`, et un `Int32` nullable ne se convertit pas seul.
    categorielles = set(modalites_par_colonne)
    for colonne in vecteur.columns:
        if colonne in categorielles:
            continue
        if not pd.api.types.is_numeric_dtype(vecteur[colonne]):
            raise FeaturesInvalides(
                f"{modele.strategie_code} : la feature {colonne!r} est de type "
                f"{vecteur[colonne].dtype}, non numerique et non declaree "
                f"categorielle."
            )
        vecteur[colonne] = vecteur[colonne].astype("float64")

    if list(vecteur.columns) != attendues:
        raise FeaturesInvalides(
            f"{modele.strategie_code} : ordre des colonnes different du contrat "
            f"apres alignement. LightGBM predit sur les positions."
        )
    return vecteur


def verifier_nan_features(
    vecteur: pd.DataFrame, modele: ModeleCharge
) -> list[str]:
    """Refuse un NaN sur une feature dont le manquant n'est PAS prevu.

    Distingue deux NaN que rien ne separe visuellement dans le vecteur :

    * NaN **legitime** — feature de :data:`FEATURES_NA_LEGITIMES`. Le modele a
      ete entraine avec, LightGBM le gere nativement. On le laisse passer TEL
      QUEL : le combler serait une invention ;
    * NaN **anormal** — toute autre feature. Un decalage ou une fenetre
      glissante ne vaut NaN que si l'historique est troue ou trop court. Servir
      dessus produirait un nombre plausible sur une variable indefinie.

    Returns
    -------
    list[str]
        Les features NaN legitimes rencontrees, pour la trace du rapport.

    Raises
    ------
    FeaturesInvalides
        NaN sur au moins une feature hors de la liste legitime. Aucune valeur
        n'est substituee — ni 0, ni moyenne, ni report.
    """
    nan = [c for c in vecteur.columns if pd.isna(vecteur[c].iloc[0])]
    anormaux = sorted(set(nan) - FEATURES_NA_LEGITIMES)
    if anormaux:
        raise FeaturesInvalides(
            f"{modele.strategie_code} : {len(anormaux)} feature(s) requise(s) "
            f"valent NaN alors que leur manquant n'est pas prevu : {anormaux}. "
            f"Un NaN sur un decalage ou une fenetre glissante signale un "
            f"historique troue ou trop court. Aucune valeur n'est substituee — "
            f"ni 0, ni moyenne. Les NaN legitimes ({sorted(FEATURES_NA_LEGITIMES)}) "
            f"sont, eux, laisses tels quels : le modele a ete entraine avec."
        )
    return nan


# --- Point d'entree -----------------------------------------------------------


def construire_features(
    grille: pd.DataFrame,
    produit: str,
    instant: pd.Timestamp,
    maille: str,
    modele: ModeleCharge,
    config: dict,
    referentiel: pd.DataFrame | None = None,
    profondeur_minimale: str | None = "jours_contractuels",
) -> tuple[pd.DataFrame, RapportFeatures]:
    """Construit LE vecteur de features du creneau `instant`, pour `produit`.

    C'est le point d'entree unique de P5-C.

    Enchainement, chaque etape etant documentee a sa fonction :

        1. controle de profondeur d'historique      -> refus si insuffisant
        2. assemblage historique + ligne future     `_assembler`
        3. controle de couverture calendaire        (constat, pas refus)
        4. feature engineering EXISTANT             `_appliquer_feature_engineering`
        5. selection de la SEULE ligne cible
        6. alignement sur le contrat du modele      `aligner_sur_contrat`

    Parameters
    ----------
    grille : pandas.DataFrame
        Sortie de :func:`src.inference.historique.construire_historique`. Elle ne
        doit RIEN contenir a `instant` ni au-dela.
    produit, instant, maille : identite de la demande.
    modele : ModeleCharge
        Artefact charge et valide (P3). Source de verite des noms, de l'ordre et
        des modalites.
    config : dict
        Configuration du projet. Seules `features.lags_slots` et
        `features.rolling_windows` sont lues — les MEMES cles qu'a
        l'entrainement, jamais des valeurs en dur.
    referentiel : pandas.DataFrame, optional
        Referentiel calendaire. ``None`` declenche
        :func:`charger_referentiel_calendaire`.
    profondeur_minimale : str | None, default "jours_contractuels"
        Seuil de :data:`HISTORIQUE_ML` a exiger. Le defaut est le garde-fou
        contractuel de 28 jours. ``"jours_calculables"`` releve le plancher
        technique, ``None`` desactive le controle (usage de test uniquement).

    Returns
    -------
    tuple[pandas.DataFrame, RapportFeatures]
        Le vecteur d'UNE ligne, pret pour `booster.predict`, et le constat.

    Raises
    ------
    HistoriqueInsuffisant
        Profondeur disponible sous le seuil demande. Aucune valeur n'est
        fabriquee, aucune feature n'est comblee a zero.
    DonneesInvalides
        Grille non conforme, instant desaligne, ou historique depassant `instant`.
    FeaturesInvalides
        Feature du contrat absente, modalite inconnue, ordre rompu.
    """
    if maille != modele.maille:
        raise DonneesInvalides(
            f"maille demandee {maille!r} != maille du modele {modele.maille!r} "
            f"({modele.strategie_code}). Servir un modele a la mauvaise maille "
            f"produirait des nombres plausibles sur les mauvaises colonnes."
        )

    pas = PAS_PAR_MAILLE[maille]
    passe = grille[grille[COLONNE_PRODUIT].astype(str) == str(produit)]
    if passe.empty:
        raise HistoriqueInsuffisant(
            f"{produit!r} : aucun historique dans la grille fournie."
        )

    # Profondeur mesuree du DEBUT de l'historique jusqu'au creneau prevu, bornes
    # incluses — meme convention que `EtatProduit.jours` (P5-B).
    premiere = passe[COLONNE_INSTANT].min()
    jours = float((instant - premiere + pas) / pd.Timedelta(days=1))

    if profondeur_minimale is not None:
        seuil = HISTORIQUE_ML[maille][profondeur_minimale]
        if jours < seuil:
            raise HistoriqueInsuffisant(
                f"{produit!r} : {jours:.2f} jours d'historique disponibles avant "
                f"{instant}, sous le seuil {profondeur_minimale} de {seuil} jours "
                f"(maille {maille}). Les fenetres longues — dont "
                f"moy_meme_creneau_28j — seraient calculees sur une fenetre "
                f"partielle. Aucune prevision n'est produite, et aucune feature "
                f"n'est comblee a zero."
            )

    referentiel = (
        charger_referentiel_calendaire(config) if referentiel is None else referentiel
    )
    couvert, message = controler_couverture_calendaire(instant, referentiel)
    if not couvert:
        logger.warning("Couverture calendaire : %s", message)

    assemble = _assembler(grille, produit, instant, maille)
    enrichi = _appliquer_feature_engineering(assemble, maille, config, referentiel)

    cible = enrichi[enrichi[COLONNE_INSTANT] == instant]
    if len(cible) != 1:
        raise DonneesInvalides(
            f"{produit!r} : {len(cible)} ligne(s) pour l'instant {instant} apres "
            f"feature engineering, une seule est attendue."
        )

    # La cible doit etre RESTEE inconnue de bout en bout. Si une etape l'avait
    # renseignee, la ligne future ne serait plus un support de calcul mais une
    # observation inventee.
    if pd.notna(cible[COLONNE_CIBLE_PANEL].iloc[0]):
        raise DonneesInvalides(
            f"{produit!r} : la cible du creneau {instant} a ete renseignee "
            f"({cible[COLONNE_CIBLE_PANEL].iloc[0]!r}) alors qu'elle doit rester "
            f"inconnue. Une cible future inventee invaliderait la prevision."
        )

    vecteur = aligner_sur_contrat(cible, modele)

    # Dernier garde-fou avant que le vecteur ne soit servable (P5-E) : un NaN
    # sur une feature dont le manquant n'est pas prevu fait REFUSER, jamais
    # combler. Les NaN de conception passent et sont traces.
    nan = verifier_nan_features(vecteur, modele)
    jdb = cible["jours_depuis_bascule"].iloc[0]
    rapport = RapportFeatures(
        produit=str(produit),
        instant=instant,
        maille=maille,
        jours_historique=jours,
        features_manquantes=[],
        features_nan=nan,
        calendrier_couvert=couvert,
        calendrier_message=message,
        jours_depuis_bascule=None if pd.isna(jdb) else float(jdb),
    )
    logger.info(
        "Features %s | %s @ %s : %d colonnes, %d NaN (%s), %.1f jours d'historique",
        maille,
        produit,
        instant,
        len(vecteur.columns),
        len(nan),
        nan,
        jours,
    )
    return vecteur, rapport


__all__ = [
    "COLONNES_TECHNIQUES",
    "COLONNE_HORODATAGE",
    "FEATURES_NA_LEGITIMES",
    "RapportFeatures",
    "aligner_sur_contrat",
    "construire_features",
    "construire_ligne_future",
    "controler_couverture_calendaire",
    "verifier_nan_features",
]
