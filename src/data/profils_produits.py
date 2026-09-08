"""Profils historiques de monitoring (etape P8-6).

Role
----
Resumer l'activite OBSERVEE en un « comportement habituel », pour que le
dashboard puisse repondre a :

    « Pour ce produit, ce jour de semaine et cette plage horaire, a quoi
      ressemble d'ordinaire l'activite ? »

    dbo.monitoring_activite_produits
              |
              v
      lire_monitoring()            (src/data/lecture_monitoring.py, P8-2)
              v
      calculer_profils()           (CE MODULE, tout le calcul)
              v
      EcrivainProfils.ecrire()     (CE MODULE, MERGE idempotent)
              v
    dbo.monitoring_profils_produits
              v
          DASHBOARD (LECTURE SEULE)

Ce que ce module N'EST PAS
--------------------------
- ce n'est PAS une feature ML : rien ici n'entre dans LightGBM, et le module
  n'importe ni `src.features`, ni `src.inference`, ni aucun modele ;
- ce n'est PAS une prevision : la prevision vit dans
  `dbo.monitoring_predictions`, ecrite par P8-4, et n'est pas lue ici ;
- ce n'est PAS une politique d'alerte : les seuils jaune/orange/rouge restent
  NULL (voir `SEUILS`).

Le calcul est ENTIEREMENT en Python et jamais dans le dashboard : c'est ce qui
permet de le tester, de le rejouer et de le porter en production sans que
l'interface ne devienne un moteur de calcul.

Le zero et l'absence
--------------------
Un zero present dans `monitoring_activite_produits` est un VRAI zero (activite
mesuree nulle) et compte dans la statistique. Une periode ABSENTE de la table
demande, elle, un arbitrage — et c'est tout l'objet de la correction P9-13.

La table est SPARSE : le batch n'y ecrit jamais de zero. Une absence y recouvre
donc DEUX realites que la table seule ne separe pas :

- le batch a couvert la periode et n'a rien compte -> c'est un VRAI zero, et
  l'ignorer SURESTIME le profil des produits intermittents ;
- le batch n'y est pas encore parvenu -> c'est une IGNORANCE, et la compter
  comme un zero ecraserait la moyenne vers le bas.

Ce qui les separe n'est pas dans la table : c'est le WATERMARK du batch. D'ou
la regle, identique a celle que `src/api/service_activite.py` applique deja
pour l'affichage, et qui n'est pas redite ici mais IMPORTEE (`est_traitee`) :

    absence + periode integralement couverte -> 0        (une MESURE)
    absence + periode non couverte           -> exclue   (une IGNORANCE)

Ce n'est donc jamais un `reindex(...).fillna(0)` : aucune grille de zeros n'est
posee sur la fenetre. Chaque zero est justifie individuellement, et le nombre
de periodes laissees absentes est rendu dans le rapport.

La deduction est OPTIONNELLE (`calculer_profils(..., watermark=...)`). Sans
watermark, le calcul reste celui d'avant : seules les lignes presentes comptent.

Conventions REUTILISEES (aucune n'est redefinie ici)
----------------------------------------------------
``produit_id``
    `data/referentiel/produits.csv`, 1..46, via
    :mod:`src.data.referentiel_produits`. Jamais un ROW_NUMBER, jamais un ordre
    SQL, jamais une correspondance statistique.
``niveau_agregation`` / perimetre
    `config/routage_produits.yaml`, via :mod:`src.models.routage`. C'est le
    registre qui dit quel produit a une maille et lequel est hors perimetre.
``plage_horaire_id``
    1-indexe (P8-1B section 3), tel quel depuis la table source. Ce module ne
    le recalcule pas : il le lit.
``jour_semaine``
    `dt.dayofweek`, 0 = lundi ... 6 = dimanche, convention de
    `src/features/temporal_features.py` et de tout l'EDA.
``type_jour``
    Derive du referentiel calendaire `data/calendar/*.csv`, avec la definition
    de `est_ferie` de `src/features/calendar_features.py` et AUCUNE autre.
    Voir :func:`type_jour_des_dates`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.referentiel_produits import charger_referentiel_produits
from src.inference.exceptions import DonneesInvalides

logger = logging.getLogger(__name__)

RACINE = Path(__file__).resolve().parents[2]

TABLE_PROFILS = "dbo.monitoring_profils_produits"

#: Profondeur de la fenetre historique, en OCCURRENCES par cle de profil.
#:
#: C'est la VALEUR UNIQUE du projet : elle n'est ecrite qu'ICI. `calculer_profils`
#: et le script d'alimentation la prennent par defaut plutot que de la redire, et
#: aucune fonction ne reintroduit un `52` litteral.
#:
#: Pourquoi « occurrences » et non « semaines »
#: --------------------------------------------
#: La cle metier (:data:`CLE_METIER`) ne porte AUCUNE date : elle croise
#: `jour_semaine` avec `plage_horaire_id`. Un profil regroupe donc exactement une
#: periode par SEMAINE — le meme jour de semaine, au meme creneau — et ce a
#: chacune des trois mailles. Une fenetre de N semaines rend ainsi exactement N
#: occurrences par profil (verifie pour N = 8, 10, 52), ce qui rend les deux
#: unites numeriquement egales et permet de nommer celle qui a un sens METIER :
#: le nombre d'observations qui fondent la moyenne de secours du dashboard.
#:
#: Passage de 8 a 52 (etape P10, une fois l'historique agrege)
#: -----------------------------------------------------------
#: Fait. Aucune logique metier n'a ete reecrite : la deduction des zeros, la
#: regle de couverture et les agregats etaient deja ecrits pour un N quelconque.
#:
#: Le prealable n'etait pas le code mais la DONNEE. Avant le backfill P10,
#: `monitoring_activite_produits` ne portait que 63 des 364 dates de la fenetre
#: annuelle. Comme une periode absente mais couverte par le watermark vaut `0`
#: (regle P9-13), demander 52 occurrences aurait fabrique ~301 jours de zeros et
#: divise les moyennes par ~5. Le backfill du 2025-05-06 au 2026-05-04 couvre
#: desormais 364/364 dates, et les zeros deduits sont de vraies mesures.
#:
#: CE QUE CETTE CONSTANTE NE PILOTE PAS
#: ------------------------------------
#: Elle ne concerne QUE le profil moyen. Elle n'est lue ni par `src.api`, ni par
#: le dashboard, ni par l'inference. En particulier elle est SANS RAPPORT avec :
#:
#:   * `SEMAINES_HISTORIQUE = 8` (`src/api/service_activite.py`), profondeur des
#:     8 observations passees affichees par le dashboard — qui reste a 8 ;
#:   * `CYCLES_MOYENNE_MOBILE = 4`, la moyenne mobile 4 semaines — inchangee.
#:
#: Les deux valeurs 8 etaient numeriquement egales, jamais liees. Elles ne le
#: sont plus, et c'est voulu : la courbe montre 8 occurrences recentes, le
#: profil resume 52 semaines. Voir `docs/p8_6_monitoring_profils.md` et
#: `docs/p10_agregation_historique.md`.
NB_OCCURRENCES_DEFAUT = 52

#: Ancien nom, en SEMAINES. Conserve parce qu'il est numeriquement identique
#: (une occurrence = une semaine, voir ci-dessus) et qu'il est importe par
#: `scripts/alimenter_profils.py` et par les tests existants. Ne pas en faire
#: une seconde valeur reglable : il SUIT `NB_OCCURRENCES_DEFAUT`.
FENETRE_SEMAINES_DEFAUT = NB_OCCURRENCES_DEFAUT

#: Types de jour. Ensemble FERME, calque sur la contrainte SQL
#: CK_profils_type_jour. Voir `type_jour_des_dates` pour la definition.
TYPE_JOUR_NORMAL = "NORMAL"
TYPE_JOUR_FERIE = "FERIE"
TYPES_JOUR = (TYPE_JOUR_NORMAL, TYPE_JOUR_FERIE)

#: Mailles pouvant porter un profil. 'jour' EST admise ici, contrairement a
#: `monitoring_predictions` : le profil resume de l'activite observee, or les
#: trois produits de Classe 2 en ont une. Ce qu'ils n'ont pas, c'est une
#: prevision ML — ce qui est une autre question.
NIVEAUX_PROFILABLES = ("15min", "heure", "jour")

SLOTS_PAR_NIVEAU = {"15min": 96, "heure": 24}

#: Colonnes de seuil. Elles EXISTENT dans la table, et restent NULL a cette
#: etape : la politique d'alerte metier n'a pas ete arbitree, et une formule
#: inventee ici produirait de fausses alertes portant l'autorite de la base.
SEUILS = ("seuil_jaune", "seuil_orange", "seuil_rouge")

#: Colonnes geographiques du schema de l'encadrant. Le projet ne travaille pas
#: avec ces dimensions : elles restent NULL et n'entrent dans AUCUN groupby.
COLONNES_GEO = ("pay_id", "region_id", "ville_id", "secteur_id")

#: Cle METIER du profil. C'est elle qui porte l'idempotence, pas `profil_id`
#: qui n'est qu'un identifiant technique. Calquee sur UX_profils_cle.
CLE_METIER = (
    "niveau_agregation",
    "produit_id",
    "jour_semaine",
    "plage_horaire_id",
    "type_jour",
)

#: Colonnes statistiques, dans l'ordre de la table.
COLONNES_STATS = (
    "nb_transactions_moyen",
    "nb_transactions_median",
    "ecart_type",
    "nb_transactions_min",
    "nb_transactions_max",
    "nb_jours_analyse",
)

COLONNES_PROFIL = CLE_METIER + COLONNES_GEO + COLONNES_STATS + SEUILS


# ---------------------------------------------------------------------------
# type_jour : DERIVE du calendrier existant, jamais redefini
# ---------------------------------------------------------------------------


def charger_feries_projet(config: dict | None = None) -> set[pd.Timestamp]:
    """Jours feries du projet, au sens EXACT de `est_ferie`.

    La definition n'est pas choisie ici : elle est recopiee de
    `src.features.calendar_features._table_generiques`, qui pose

        feries = {dates du referentiel dont `type` == 'ferie_chome'}

    en depliant les intervalles par `src.eda.calendrier.jours_du_referentiel`.
    Reprendre la MEME construction est le seul moyen de garantir qu'il n'existe
    pas deux notions de « ferie » dans le projet : celle du ML et celle du
    monitoring.

    Les periodes (`type` == 'periode', c'est-a-dire le Ramadan) ne sont
    volontairement PAS des feries : elles n'en sont pas dans le referentiel, et
    en faire un type de jour serait introduire une seconde classification.
    """
    from src.calendar.calendrier_maroc import charger_referentiel_calendaire
    from src.eda.calendrier import jours_du_referentiel

    if config is None:
        from src.config_loader import load_config

        config = load_config()

    referentiel = charger_referentiel_calendaire(config)
    deplie = jours_du_referentiel(referentiel)
    feries = deplie.loc[deplie["type"] == "ferie_chome", "date"]
    return {pd.Timestamp(j).normalize() for j in feries}


def type_jour_des_dates(
    dates: pd.Series, feries: set[pd.Timestamp] | None = None
) -> pd.Series:
    """``'FERIE'`` si la date porte un ferie chome, ``'NORMAL'`` sinon.

    Deux valeurs et pas davantage. En particulier :

    - le WEEK-END n'est pas un type de jour : l'information est deja portee,
      sans aucune perte, par `jour_semaine`, qui est une autre colonne de la
      cle metier. En faire aussi un `type_jour` fragmenterait les effectifs en
      croisant deux fois la meme information ;
    - le RAMADAN n'est pas un type de jour : le projet le traite comme une
      PERIODE orthogonale (`est_ramadan`, `jour_de_ramadan`), et le promouvoir
      ici creerait une seconde classification calendaire.

    Ces deux non-choix sont des DECISIONS EN ATTENTE d'arbitrage : ils sont
    documentes comme tels dans `docs/p8_6_monitoring_profils.md`. Aucune
    categorie n'est ajoutee tant que l'encadrant n'a pas tranche.
    """
    if feries is None:
        feries = charger_feries_projet()
    normalisees = pd.to_datetime(dates).dt.normalize()
    return pd.Series(
        np.where(normalisees.isin(feries), TYPE_JOUR_FERIE, TYPE_JOUR_NORMAL),
        index=dates.index,
        dtype=object,
    )


# ---------------------------------------------------------------------------
# Perimetre : QUI a droit a un profil, QUI a droit a une prevision
# ---------------------------------------------------------------------------
#
# DEUX perimetres DISTINCTS, et c'est tout l'objet de l'etape P9-15.
#
#     perimetre_predictions_ml()  -> 21 produits SERVIS       -> monitoring_predictions
#     perimetre_profils()         -> 46 produits du referentiel -> monitoring_profils_produits
#
# Ils etaient CONFONDUS jusqu'ici : `perimetre_profils` rendait les seuls
# produits servis, si bien que « hors perimetre » signifiait a la fois « pas de
# prevision ML » et « pas de profil ». Or le profil est une valeur de SECOURS :
# un produit qu'aucun modele ne prevoit est precisement celui pour qui le
# comportement habituel observe a le plus de valeur.
#
# `hors_perimetre` garde donc son sens ML — AUCUNE prevision — et n'en a plus
# d'autre. Rien n'est change au registre, au routage, ni a l'inference : le ML
# n'a jamais lu ces fonctions, il lit `est_servi` / `strategie_code`.


def perimetre_predictions_ml(registre=None, referentiel=None) -> dict[int, str]:
    """``produit_id -> niveau_agregation``, pour les produits SERVIS.

    C'est le perimetre de la PREVISION : un produit y figure s'il est
    ``statut == 'actif'`` au registre, donc si une prevision doit etre produite
    pour lui. Les 25 produits hors perimetre en sont ABSENTS et le RESTENT.

    C'est le corps historique de :func:`perimetre_profils`, deplace sous le nom
    qui dit son intention. Aucune regle n'y a change.

    Le perimetre n'est donc PAS decide ici : il est LU dans le registre.
    """
    if registre is None:
        from src.models.routage import charger_registre

        registre = charger_registre()
    if referentiel is None:
        referentiel = charger_referentiel_produits()

    produit_vers_id = dict(
        zip(
            referentiel["produit"].astype(str),
            referentiel["produit_id"].astype(int),
            strict=True,
        )
    )

    perimetre: dict[int, str] = {}
    for produit, entree in registre.items():
        if not entree.est_servi:
            continue
        if entree.maille not in NIVEAUX_PROFILABLES:
            raise DonneesInvalides(
                f"Registre de routage : maille {entree.maille!r} inconnue pour "
                f"{produit!r}. Mailles profilables : {list(NIVEAUX_PROFILABLES)}"
            )
        if produit not in produit_vers_id:
            raise DonneesInvalides(
                f"Produit {produit!r} du registre absent du referentiel projet. "
                "Le mapping produit_id n'est jamais reconstruit ici."
            )
        perimetre[produit_vers_id[produit]] = entree.maille
    return perimetre


def perimetre_profils(registre=None, referentiel=None) -> dict[int, str]:
    """``produit_id -> niveau_agregation``, pour TOUS les produits du referentiel.

    Le profil est une valeur de SECOURS, affichee quand la prevision manque. Le
    droit a un profil ne se confond donc pas avec le droit a une prevision :
    tous les produits du referentiel en ont un, servis ou non.

    La maille n'est pas decidee ici et n'est surtout pas redefinie :

        produit servi        -> sa maille de SERVICE  ('15min', 'heure', 'jour')
        produit non servi    -> 'jour', maille de STOCKAGE

    Cette regle existe DEJA, une seule fois, dans
    :func:`src.data.batch_agregation.construire_mapping_produits` — c'est elle
    qui a decide, a l'ecriture, que les lignes d'un produit hors perimetre
    partent a la maille 'jour' dans `monitoring_activite_produits`. On la
    REUTILISE telle quelle plutot que d'en ecrire une seconde version : profiler
    un produit a une maille ou il n'a aucune ligne rendrait un profil vide, et
    deux definitions concurrentes de la maille de stockage divergeraient tot ou
    tard. Le constat de l'audit — 17 produits hors perimetre presents en
    monitoring, TOUS a la maille 'jour' — est la verification de cette regle.

    L'import est DIFFERE pour la meme raison que celui de `src.api` plus bas :
    `batch_agregation` n'a pas a etre charge quand seul le calcul est demande.

    Ce que cette fonction NE fait PAS
    ---------------------------------
    Elle ne donne aucune prevision a personne. `monitoring_predictions` est
    alimentee depuis :func:`perimetre_predictions_ml` et depuis `est_servi`, que
    cette fonction ne touche pas. Un produit hors perimetre gagne un profil, et
    rien d'autre.
    """
    from src.data.batch_agregation import construire_mapping_produits

    identifiants, niveaux = construire_mapping_produits(
        referentiel=referentiel, entrees_registre=registre
    )

    perimetre: dict[int, str] = {}
    for libelle, produit_id in identifiants.items():
        niveau = niveaux[libelle]
        if niveau not in NIVEAUX_PROFILABLES:
            raise DonneesInvalides(
                f"Maille {niveau!r} inconnue pour {libelle!r}. "
                f"Mailles profilables : {list(NIVEAUX_PROFILABLES)}"
            )
        perimetre[int(produit_id)] = niveau
    return perimetre


# ---------------------------------------------------------------------------
# Fenetre historique
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FenetreHistorique:
    """Periode d'observation retenue, bornes INCLUSES.

    Materialisee en objet plutot que laissee implicite : la periode exacte qui
    a produit un profil fait partie du resultat, et doit pouvoir etre citee
    dans le rapport et dans la documentation.
    """

    debut: pd.Timestamp
    fin: pd.Timestamp
    semaines: int

    def __str__(self) -> str:
        return (
            f"{self.debut.date()} -> {self.fin.date()} "
            f"({self.semaines} semaines, bornes incluses)"
        )


def fenetre_historique(
    fin: pd.Timestamp | str,
    semaines: int = FENETRE_SEMAINES_DEFAUT,
) -> FenetreHistorique:
    """Fenetre de ``semaines`` semaines s'achevant a ``fin``, bornes incluses.

    `semaines * 7 - 1` jours en arriere : la borne haute etant INCLUSE, une
    fenetre de 8 semaines couvre 56 jours, pas 57.
    """
    if semaines < 1:
        raise DonneesInvalides(
            f"Fenetre historique : {semaines} semaines demandee(s), minimum 1"
        )
    fin_ts = pd.Timestamp(fin).normalize()
    debut = fin_ts - pd.Timedelta(days=semaines * 7 - 1)
    return FenetreHistorique(debut=debut, fin=fin_ts, semaines=semaines)


def fenetre_occurrences(
    fin: pd.Timestamp | str,
    nb_occurrences: int = NB_OCCURRENCES_DEFAUT,
) -> FenetreHistorique:
    """Fenetre couvrant ``nb_occurrences`` occurrences par cle de profil.

    Exprime la fenetre dans l'unite METIER — le nombre d'observations qui
    fonderont la moyenne de secours — la ou :func:`fenetre_historique` la dit en
    semaines. Les deux rendent le MEME objet : la cle metier ne portant pas de
    date, un profil retient exactement une periode par semaine, a chacune des
    trois mailles. N semaines valent donc N occurrences, et la conversion est
    l'identite.

    Ce n'est pas une seconde definition de la fenetre : la construction reste
    celle de :func:`fenetre_historique`, appelee ici. Le nombre d'occurrences
    REELLEMENT retenues peut etre INFERIEUR a ``nb_occurrences`` — c'est le
    propre de la regle de couverture : une occurrence non couverte par le
    watermark est exclue, jamais comptee comme un zero. Voir
    `RapportProfils.periodes_non_couvertes`.
    """
    return fenetre_historique(fin, semaines=nb_occurrences)


# ---------------------------------------------------------------------------
# Calcul
# ---------------------------------------------------------------------------


@dataclass
class RapportProfils:
    """Constat du calcul, destine au journal et aux controles."""

    fenetre: FenetreHistorique | None = None
    lignes_source: int = 0
    lignes_retenues: int = 0
    profils: int = 0
    profils_par_niveau: dict[str, int] = field(default_factory=dict)
    produits_profiles: int = 0
    #: Produits presents en source mais ECARTES parce que hors perimetre.
    produits_hors_perimetre_ecartes: list[int] = field(default_factory=list)
    #: Lignes ecartees parce que leur maille en source ne correspond pas a la
    #: maille de service du produit au registre.
    lignes_maille_incoherente: int = 0
    #: Zeros DEDUITS : periodes couvertes par le watermark et sans ligne en
    #: source. Ils n'existent qu'en memoire, le temps du calcul — rien n'est
    #: ecrit dans `monitoring_activite_produits`, qui reste sparse. Vaut 0
    #: lorsque `calculer_profils` est appele sans couverture.
    zeros_deduits: int = 0
    #: Periodes NON couvertes par le watermark, donc laissees ABSENTES. C'est
    #: le compteur qui distingue cette correction d'un `fillna(0)` : il est
    #: non nul des que la fenetre depasse le watermark.
    periodes_non_couvertes: int = 0
    avertissements: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Couverture : les zeros DEDUITS du watermark (correction P9-13)
# ---------------------------------------------------------------------------
#
# `monitoring_activite_produits` est SPARSE et le RESTE : le batch n'y ecrit
# jamais de zero, et rien ici ne l'y ecrit non plus. La sparsite est une
# propriete du STOCKAGE ; le vecteur complet sur lequel se calcule une
# statistique est une propriete du CALCUL. C'est la meme separation que celle
# deja posee par `src/api/service_activite.py` pour l'affichage.
#
# La regle appliquee est celle de l'API, mot pour mot :
#
#     absence de ligne + periode INTEGRALEMENT couverte par le watermark
#         -> 0 transaction (l'absence est une MESURE)
#     absence de ligne + periode NON couverte
#         -> aucune observation (l'absence est une IGNORANCE) : la periode est
#            simplement omise, elle n'entre dans AUCUNE statistique
#
# Ce n'est donc PAS un `reindex(...).fillna(0)` : une grille complete est bien
# enumeree, mais chaque point y est soumis a `est_traitee` et n'est materialise
# que s'il passe. Sur une fenetre depassant le watermark, la difference est
# exactement `RapportProfils.periodes_non_couvertes`.
#
# POURQUOI L'IMPORT EST DIFFERE
# -----------------------------
# `src.api.service_activite` importe deja `src.data.profils_produits`
# (`type_jour_des_dates`). Un import de `src.api` en tete de CE module fermerait
# donc le cycle a l'import. L'import est fait DANS la fonction, motif deja
# employe par `service_activite` lui-meme pour `src.data.batch_agregation`.
#
# La logique du watermark n'est PAS redite ici : `est_traitee`, `bornes_slot`,
# `bornes_periode` et `grille_slots` sont IMPORTEES. C'est le point central de
# la correction — une seconde interpretation du watermark serait precisement le
# defaut que l'audit a constate.


def periodes_couvertes(
    produit_id: int,
    niveau: str,
    dates,
    watermark,
) -> list[tuple[pd.Timestamp, int | None]]:
    """Periodes ``(date, plage_horaire_id)`` demontrees TRAITEES par le batch.

    Enumere la grille de chaque date a la maille demandee, et ne retient que
    les periodes dont la fin est couverte par le watermark, au sens EXACT de
    :func:`src.api.service_activite.est_traitee`.

    Parameters
    ----------
    watermark : datetime | None
        ``None`` rend une liste VIDE : sans borne connue, aucune periode n'est
        affirmee traitee, et le calcul retombe alors sur les seules lignes
        observees — c'est-a-dire sur le comportement d'avant la correction.

    Returns
    -------
    list[tuple[Timestamp, int | None]]
        ``plage_horaire_id`` vaut ``None`` a la maille ``jour``, jamais un faux
        creneau 1..96 : la journee n'est pas eclatee.
    """
    from src.api.service_activite import bornes_slot, est_traitee, grille_slots

    if watermark is None:
        return []

    couvertes: list[tuple[pd.Timestamp, int | None]] = []
    for date in dates:
        jour = pd.Timestamp(date).normalize()
        for slot in grille_slots(niveau):
            debut, fin = bornes_slot(slot, jour.date(), niveau)
            # `bornes_slot` rend (None, None) a la maille jour ; `est_traitee`
            # reconstruit alors [00:00, lendemain 00:00[ via `bornes_periode`,
            # exactement comme pour une ligne reelle dont les bornes stockees
            # sont NULL. Rien n'est reconstruit ici.
            if est_traitee(debut, fin, jour.date(), niveau, watermark):
                couvertes.append((jour, slot))
    return couvertes


def _zeros_deduits(
    table: pd.DataFrame,
    perimetre: dict[int, str],
    fenetre: FenetreHistorique,
    watermark,
) -> tuple[pd.DataFrame, int, int]:
    """Lignes a ZERO pour les periodes couvertes et absentes de ``table``.

    Rend ``(zeros, nb_zeros, nb_non_couvertes)``. Les zeros portent les memes
    colonnes que la source : ils traversent ensuite le calcul comme n'importe
    quelle observation, ce qui garantit que ``median``, ``ecart_type`` et
    ``min`` les prennent en compte — et pas seulement ``moyenne``.
    """
    dates = pd.date_range(fenetre.debut, fenetre.fin, freq="D")

    morceaux = []
    total_zeros = 0
    total_non_couvertes = 0

    for produit_id, niveau in sorted(perimetre.items()):
        grille = periodes_couvertes(produit_id, niveau, dates, watermark)
        cardinal = len(grille_complete_cardinal(niveau, len(dates)))
        total_non_couvertes += cardinal - len(grille)
        if not grille:
            continue

        observees = table[
            (table["produit_id"] == produit_id)
            & (table["niveau_agregation"] == niveau)
        ]
        # Cle de comparaison identique des deux cotes : la maille `jour` porte
        # `plage_horaire_id` NULL, que `-1` represente sans ambiguite puisque
        # aucun slot reel n'est negatif. Comparer des NaN entre eux echouerait
        # silencieusement et fabriquerait un zero par-dessus chaque jour
        # DEJA observe — l'erreur exactement inverse de celle corrigee.
        deja = {
            (pd.Timestamp(d).normalize(), -1 if pd.isna(s) else int(s))
            for d, s in zip(
                observees["date_plage"], observees["plage_horaire_id"], strict=True
            )
        }

        manquantes = [
            (jour, slot)
            for jour, slot in grille
            if (jour, -1 if slot is None else int(slot)) not in deja
        ]
        if not manquantes:
            continue

        total_zeros += len(manquantes)
        morceaux.append(
            pd.DataFrame(
                {
                    "date_plage": [j for j, _ in manquantes],
                    "plage_horaire_id": pd.array(
                        [s for _, s in manquantes], dtype="Int64"
                    ),
                    "niveau_agregation": niveau,
                    "produit_id": int(produit_id),
                    "nb_transactions": 0,
                }
            )
        )

    if not morceaux:
        return table.iloc[0:0], 0, total_non_couvertes
    return pd.concat(morceaux, ignore_index=True), total_zeros, total_non_couvertes


def grille_complete_cardinal(niveau: str, nb_dates: int) -> range:
    """Nombre de periodes THEORIQUES d'une maille sur ``nb_dates`` jours.

    Sert uniquement a compter ce qui n'est PAS couvert, pour le rapport. Le pas
    vient de `batch_agregation`, jamais d'une constante recopiee.
    """
    from src.data.batch_agregation import SLOTS_PAR_NIVEAU

    par_jour = SLOTS_PAR_NIVEAU.get(niveau) or 1
    return range(nb_dates * par_jour)


def _valider_source(source: pd.DataFrame) -> None:
    attendues = {
        "date_plage",
        "plage_horaire_id",
        "niveau_agregation",
        "produit_id",
        "nb_transactions",
    }
    manquantes = sorted(attendues - set(source.columns))
    if manquantes:
        raise DonneesInvalides(
            f"Source de profil : colonne(s) absente(s) {manquantes}"
        )


def _valider_slots(table: pd.DataFrame) -> None:
    """La maille et le creneau doivent se correspondre, comme en base."""
    for niveau, maximum in SLOTS_PAR_NIVEAU.items():
        sous = table[table["niveau_agregation"] == niveau]
        if sous.empty:
            continue
        slots = pd.to_numeric(sous["plage_horaire_id"], errors="coerce")
        if slots.isna().any():
            raise DonneesInvalides(
                f"Source de profil : plage_horaire_id manquant a la maille {niveau!r}"
            )
        hors = slots[(slots < 1) | (slots > maximum)]
        if len(hors):
            raise DonneesInvalides(
                f"Source de profil : plage_horaire_id hors 1..{maximum} a la "
                f"maille {niveau!r} : {sorted(hors.unique().tolist())[:5]}"
            )

    jour = table[table["niveau_agregation"] == "jour"]
    if len(jour) and jour["plage_horaire_id"].notna().any():
        raise DonneesInvalides(
            "Source de profil : la maille 'jour' ne peut pas porter de "
            "plage_horaire_id. Un produit journalier n'est jamais eclate en "
            "creneaux."
        )


def calculer_profils(
    source: pd.DataFrame,
    fenetre: FenetreHistorique | None = None,
    perimetre: dict[int, str] | None = None,
    feries: set[pd.Timestamp] | None = None,
    watermark=None,
) -> tuple[pd.DataFrame, RapportProfils]:
    """Resume statistique de l'activite observee, une ligne par cle metier.

    Parameters
    ----------
    source : DataFrame
        Sortie de :func:`src.data.lecture_monitoring.lire_monitoring`, ou toute
        table portant les memes colonnes.
    fenetre : FenetreHistorique, optional
        Restriction sur ``date_plage``, bornes INCLUSES. ``None`` prend tout ce
        que la source contient — utile aux tests, jamais en production ou la
        fenetre doit etre explicite et tracee.
    perimetre : dict[int, str], optional
        ``produit_id -> maille``. ``None`` le lit dans le registre de routage.
    feries : set[Timestamp], optional
        ``None`` les lit dans le referentiel calendaire du projet.
    watermark : datetime | None, optional
        Instant jusqu'auquel le batch d'agregation a REELLEMENT traite, tel que
        rendu par :func:`src.api.service_activite.watermark_batch`. Active la
        deduction des zeros (voir Notes). ``None`` — le defaut — laisse le
        calcul STRICTEMENT identique a ce qu'il etait avant la correction : les
        appels existants, tests compris, ne changent pas d'un bit.

        Exige `fenetre` : deduire des zeros sur une periode non bornee n'aurait
        aucun sens, et le dire tot vaut mieux qu'un resultat surprenant.

    Returns
    -------
    (DataFrame, RapportProfils)
        Le DataFrame porte :data:`COLONNES_PROFIL`, trie par cle metier.

    Notes
    -----
    **Sans `watermark`** : le groupby ne voit que les lignes REELLEMENT
    presentes. Un creneau jamais observe n'apparait pas en sortie, un creneau
    observe a zero apparait avec ses zeros.

    **Avec `watermark`** : une periode ABSENTE de la source mais dont le batch
    a couvert l'integralite vaut `0` — l'absence y est une mesure, et
    l'ignorer surestimait le profil des produits intermittents (jusqu'a
    -70 % d'ecart constate a l'audit). Une periode absente et NON couverte
    reste ABSENTE : elle n'entre dans aucune statistique.

    Les zeros sont injectes AVANT le groupby, donc les six agregats — et non la
    seule moyenne — portent sur le vecteur complet. `nb_jours_analyse` devient
    ainsi le nombre de periodes COUVERTES, c'est-a-dire le denominateur reel de
    `nb_transactions_moyen` : c'est deja le sens que lui donnent la contrainte
    `CK_profils_ecart_type_defini` et le dashboard (« Moyenne sur N
    occurrence(s) »). Le detail est dans `RapportProfils.zeros_deduits` et
    `periodes_non_couvertes`.

    Rien n'est ecrit dans `monitoring_activite_produits`, qui reste sparse.
    """
    _valider_source(source)
    rapport = RapportProfils(fenetre=fenetre, lignes_source=len(source))

    if perimetre is None:
        perimetre = perimetre_profils()

    table = source.copy()
    table["date_plage"] = pd.to_datetime(table["date_plage"]).dt.normalize()
    table["produit_id"] = table["produit_id"].astype(int)
    table["niveau_agregation"] = table["niveau_agregation"].astype(str)

    # La cible est un COMPTAGE. Un NA n'est pas un zero : il est ECARTE de la
    # statistique, jamais converti. Une valeur negative est une incoherence de
    # la source, pas une activite faible : elle leve, comme dans l'adaptateur.
    mesure = pd.to_numeric(table["nb_transactions"], errors="coerce")
    negatives = mesure.notna() & (mesure < 0)
    if negatives.any():
        raise DonneesInvalides(
            f"Source de profil : nb_transactions negatif sur "
            f"{int(negatives.sum())} ligne(s). Un comptage ne peut pas etre "
            "negatif ; l'arbitrage revient a l'encadrant."
        )
    manquantes = int(mesure.isna().sum())
    if manquantes:
        rapport.avertissements.append(
            f"{manquantes} ligne(s) sans mesure ecartee(s) du calcul "
            "(un NA n'est pas un zero)"
        )
        table = table[mesure.notna()]
        mesure = mesure[mesure.notna()]
    table["nb_transactions"] = mesure.astype("int64")

    _valider_slots(table)

    # -- fenetre historique --------------------------------------------------
    if fenetre is not None:
        dans = table["date_plage"].between(fenetre.debut, fenetre.fin)
        table = table[dans]

    # -- perimetre : les hors perimetre sont ECARTES, pas mis a zero ---------
    connus = table["produit_id"].isin(perimetre)
    ecartes = sorted(table.loc[~connus, "produit_id"].unique().tolist())
    if ecartes:
        rapport.produits_hors_perimetre_ecartes = [int(p) for p in ecartes]
    table = table[connus]

    # -- maille : celle du registre fait foi ---------------------------------
    # Une ligne 'jour' d'un produit servi a 15 min est une ligne de STOCKAGE,
    # pas la maille de service : elle ne doit pas produire un profil journalier
    # concurrent du profil 15 min.
    if len(table):
        maille_attendue = table["produit_id"].map(perimetre)
        coherentes = table["niveau_agregation"] == maille_attendue
        rapport.lignes_maille_incoherente = int((~coherentes).sum())
        table = table[coherentes]

    # `lignes_retenues` compte les lignes OBSERVEES retenues, et garde ce sens
    # apres la correction : les zeros deduits ci-dessous ont leur propre
    # compteur. Deux grandeurs distinctes, deux champs distincts.
    rapport.lignes_retenues = len(table)

    # -- zeros DEDUITS du watermark (correction P9-13) ------------------------
    # Injectes ICI, apres les filtres et AVANT le groupby : ils doivent
    # echapper aux filtres (ils sont deja construits dans le perimetre et a la
    # bonne maille) mais participer a TOUS les agregats, pas seulement a la
    # moyenne.
    if watermark is not None:
        if fenetre is None:
            raise DonneesInvalides(
                "calculer_profils : `watermark` exige `fenetre`. Deduire des "
                "zeros suppose une periode bornee ; sans elle, l'ensemble des "
                "periodes couvertes n'est pas defini."
            )
        zeros, nb_zeros, nb_non_couvertes = _zeros_deduits(
            table, perimetre, fenetre, watermark
        )
        rapport.zeros_deduits = nb_zeros
        rapport.periodes_non_couvertes = nb_non_couvertes
        if nb_zeros:
            table = pd.concat([table, zeros], ignore_index=True)

    if table.empty:
        vide = pd.DataFrame({c: pd.Series(dtype="object") for c in COLONNES_PROFIL})
        return vide, rapport

    # -- axes du profil ------------------------------------------------------
    table["jour_semaine"] = table["date_plage"].dt.dayofweek.astype("int8")
    table["type_jour"] = type_jour_des_dates(table["date_plage"], feries)

    # `plage_horaire_id` est NULL a la maille 'jour'. Un groupby pandas EXCLUT
    # silencieusement les groupes dont une cle est NA (`dropna=True` par
    # defaut) : tous les profils journaliers disparaitraient sans un mot. On
    # groupe donc sur un substitut entier, retabli en NA juste apres.
    SENTINELLE_JOUR = -1
    table["_slot"] = (
        pd.to_numeric(table["plage_horaire_id"], errors="coerce")
        .fillna(SENTINELLE_JOUR)
        .astype("int64")
    )

    cles = ["niveau_agregation", "produit_id", "jour_semaine", "_slot", "type_jour"]
    groupes = table.groupby(cles, observed=True, dropna=False)["nb_transactions"]

    profils = groupes.agg(
        nb_transactions_moyen="mean",
        nb_transactions_median="median",
        # Ecart-type d'ECHANTILLON (ddof = 1), defaut de pandas. A une seule
        # observation il vaut NaN, et ce NaN est CONSERVE jusqu'en base : un
        # ecart-type indefini n'est pas un ecart-type nul.
        ecart_type="std",
        nb_transactions_min="min",
        nb_transactions_max="max",
        # Le nombre d'observations REELLEMENT agregees. A la maille 15min et
        # heure, la cle metier ne retient qu'une ligne par jour, donc c'est
        # bien un nombre de JOURS distincts.
        nb_jours_analyse="size",
    ).reset_index()

    profils["plage_horaire_id"] = profils["_slot"].where(
        profils["_slot"] != SENTINELLE_JOUR, other=pd.NA
    ).astype("Int64")
    profils = profils.drop(columns="_slot")

    for colonne in COLONNES_GEO + SEUILS:
        profils[colonne] = pd.NA

    profils["produit_id"] = profils["produit_id"].astype("int64")
    profils["jour_semaine"] = profils["jour_semaine"].astype("int64")
    for colonne in ("nb_transactions_min", "nb_transactions_max", "nb_jours_analyse"):
        profils[colonne] = profils[colonne].astype("int64")
    for colonne in ("nb_transactions_moyen", "nb_transactions_median", "ecart_type"):
        profils[colonne] = profils[colonne].astype("float64")

    profils = profils[list(COLONNES_PROFIL)].sort_values(
        list(CLE_METIER), na_position="first"
    ).reset_index(drop=True)

    rapport.profils = len(profils)
    rapport.profils_par_niveau = (
        profils["niveau_agregation"].value_counts().to_dict()
    )
    rapport.produits_profiles = int(profils["produit_id"].nunique())

    logger.info(
        "Profils calcules : %d profil(s) sur %d produit(s), %s",
        rapport.profils,
        rapport.produits_profiles,
        rapport.profils_par_niveau,
    )
    return profils, rapport


# ---------------------------------------------------------------------------
# Ecriture / lecture SQL
# ---------------------------------------------------------------------------


class EcrivainProfils:
    """UPSERT idempotent dans ``dbo.monitoring_profils_produits``.

    Convention des horodatages, IDENTIQUE a `EcrivainMonitoring` (P8-2) et
    `EcrivainPredictions` (P8-4) :

    ``date_creation``
        posee a l'INSERT, JAMAIS reecrite.
    ``date_derniere_maj``
        posee a l'INSERT, puis reecrite a chaque UPDATE qui change
        EFFECTIVEMENT une statistique. Un recalcul a l'identique ne la touche
        pas : sans cela l'idempotence serait vraie pour les valeurs et fausse
        pour les metadonnees, et un simple rejeu se verrait dans la base.
        SQL Server ne met PAS a jour cette colonne tout seul.

    Parameters
    ----------
    fabrique_connexion : callable, optional
        Gestionnaire de contexte rendant une connexion DB-API. ``None`` prend
        `database.connexion.connexion`. C'est ce parametre, et lui seul, qui
        distingue le local de la production : la logique metier est la meme.
    """

    def __init__(self, fabrique_connexion=None) -> None:
        if fabrique_connexion is None:
            from database.connexion import connexion as fabrique_connexion
        self._connexion = fabrique_connexion

    #: Une seule passe : l'unicite est garantie par UX_profils_cle, donc un
    #: SELECT prealable n'ouvrirait qu'une fenetre de concurrence.
    #:
    #: Le JOIN sur `plage_horaire_id` porte le `OR (... IS NULL AND ... IS
    #: NULL)` de la maille 'jour' : `NULL = NULL` est INCONNU en SQL, donc sans
    #: cette clause tout profil journalier serait reinsere a chaque rejeu et
    #: violerait l'index unique. Meme construction qu'en P8-2.
    #:
    #: La detection de changement compare la NULLITE par
    #: `CASE WHEN ... IS NULL THEN 1 ELSE 0 END` et NON par
    #: `(cible.x IS NULL) <> (source.x IS NULL)` : en T-SQL `x IS NULL` est un
    #: PREDICAT, pas une expression comparable par `<>`. La forme parenthesee,
    #: legale en PostgreSQL, est refusee par SQL Server des la preparation
    #: (erreur 102) et bloquait TOUTE ecriture en P8-5. Seul `ecart_type` est
    #: nullable parmi les statistiques comparees.
    MERGE = f"""
    MERGE {TABLE_PROFILS} WITH (HOLDLOCK) AS cible
    USING (VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?))
          AS source (niveau_agregation, produit_id, jour_semaine,
                     plage_horaire_id, type_jour,
                     nb_transactions_moyen, nb_transactions_median, ecart_type,
                     nb_transactions_min, nb_transactions_max, nb_jours_analyse)
    ON  cible.niveau_agregation = source.niveau_agregation
    AND cible.produit_id        = source.produit_id
    AND cible.jour_semaine      = source.jour_semaine
    AND cible.type_jour         = source.type_jour
    AND (cible.plage_horaire_id = source.plage_horaire_id
         OR (cible.plage_horaire_id IS NULL AND source.plage_horaire_id IS NULL))
    WHEN MATCHED AND (
             cible.nb_transactions_moyen  <> source.nb_transactions_moyen
          OR cible.nb_transactions_median <> source.nb_transactions_median
          OR cible.nb_transactions_min    <> source.nb_transactions_min
          OR cible.nb_transactions_max    <> source.nb_transactions_max
          OR cible.nb_jours_analyse       <> source.nb_jours_analyse
          OR CASE WHEN cible.ecart_type  IS NULL THEN 1 ELSE 0 END
          <> CASE WHEN source.ecart_type IS NULL THEN 1 ELSE 0 END
          OR cible.ecart_type <> source.ecart_type
         ) THEN
        UPDATE SET nb_transactions_moyen  = source.nb_transactions_moyen,
                   nb_transactions_median = source.nb_transactions_median,
                   ecart_type             = source.ecart_type,
                   nb_transactions_min    = source.nb_transactions_min,
                   nb_transactions_max    = source.nb_transactions_max,
                   nb_jours_analyse       = source.nb_jours_analyse,
                   date_derniere_maj      = SYSUTCDATETIME()
    WHEN NOT MATCHED BY TARGET THEN
        INSERT (niveau_agregation, produit_id, jour_semaine, plage_horaire_id,
                type_jour, nb_transactions_moyen, nb_transactions_median,
                ecart_type, nb_transactions_min, nb_transactions_max,
                nb_jours_analyse, date_creation, date_derniere_maj)
        VALUES (source.niveau_agregation, source.produit_id, source.jour_semaine,
                source.plage_horaire_id, source.type_jour,
                source.nb_transactions_moyen, source.nb_transactions_median,
                source.ecart_type, source.nb_transactions_min,
                source.nb_transactions_max, source.nb_jours_analyse,
                SYSUTCDATETIME(), SYSUTCDATETIME())
    OUTPUT $action;
    """

    @staticmethod
    def _parametres(profils: pd.DataFrame) -> list[tuple]:
        lignes = []
        for r in profils.itertuples(index=False):
            slot = getattr(r, "plage_horaire_id")
            ecart = getattr(r, "ecart_type")
            lignes.append(
                (
                    str(r.niveau_agregation),
                    int(r.produit_id),
                    int(r.jour_semaine),
                    None if slot is None or pd.isna(slot) else int(slot),
                    str(r.type_jour),
                    float(r.nb_transactions_moyen),
                    float(r.nb_transactions_median),
                    # NaN et None deviennent tous deux NULL : un ecart-type
                    # indefini reste indefini en base. La contrainte
                    # CK_profils_ecart_type_defini refuserait un 0 ici.
                    None if ecart is None or pd.isna(ecart) else float(ecart),
                    int(r.nb_transactions_min),
                    int(r.nb_transactions_max),
                    int(r.nb_jours_analyse),
                )
            )
        return lignes

    def ecrire(self, profils: pd.DataFrame) -> dict[str, int]:
        """Persiste les profils. Renvoie les compteurs insere/maj/inchange.

        Appelable autant de fois qu'on veut sur le meme lot : la cle metier
        garantit qu'aucune duplication n'est possible, y compris a la maille
        'jour' ou le creneau est NULL.
        """
        compteurs = {"inserees": 0, "mises_a_jour": 0, "inchangees": 0}
        if profils.empty:
            return compteurs

        with self._connexion() as conn:
            curseur = conn.cursor()
            for ligne in self._parametres(profils):
                curseur.execute(self.MERGE, ligne)
                action = curseur.fetchone()
                if action is None:
                    compteurs["inchangees"] += 1
                elif str(action[0]).upper() == "INSERT":
                    compteurs["inserees"] += 1
                else:
                    compteurs["mises_a_jour"] += 1
                curseur.nextset()
            conn.commit()

        logger.info(
            "monitoring_profils_produits : %d insertion(s), %d mise(s) a jour, "
            "%d inchangee(s)",
            compteurs["inserees"],
            compteurs["mises_a_jour"],
            compteurs["inchangees"],
        )
        return compteurs

    def lire(
        self,
        niveau: str | None = None,
        produit_ids: list[int] | None = None,
    ) -> pd.DataFrame:
        """Relit les profils, tries par cle metier.

        Utilisee par les tests de parite et par le futur dashboard, qui ne fait
        que LIRE : aucune statistique n'est recalculee cote lecture.
        """
        colonnes = ("profil_id",) + COLONNES_PROFIL + (
            "date_creation",
            "date_derniere_maj",
        )
        sql = f"SELECT {', '.join(colonnes)} FROM {TABLE_PROFILS}"
        clauses: list[str] = []
        parametres: list = []
        if niveau is not None:
            clauses.append("niveau_agregation = ?")
            parametres.append(str(niveau))
        if produit_ids:
            marques = ", ".join("?" for _ in produit_ids)
            clauses.append(f"produit_id IN ({marques})")
            parametres.extend(int(p) for p in produit_ids)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += (
            " ORDER BY niveau_agregation, produit_id, jour_semaine, "
            "plage_horaire_id, type_jour"
        )

        with self._connexion() as conn:
            curseur = conn.cursor()
            curseur.execute(sql, parametres)
            lignes = [tuple(l) for l in curseur.fetchall()]

        if not lignes:
            return pd.DataFrame({c: pd.Series(dtype="object") for c in colonnes})

        # Construction COLONNE PAR COLONNE. Passer par une liste de tuples
        # promeut une colonne mixte en float64 AVANT toute reparation, et le
        # NULL de la base y devient NaN : on ne pourrait plus distinguer
        # « ecart-type indefini » de « ecart-type nul ». Meme piege qu'en P8-4.
        table = pd.DataFrame(
            {
                nom: pd.Series(
                    [ligne[rang] for ligne in lignes],
                    dtype=object if nom in ("ecart_type",) + SEUILS else None,
                )
                for rang, nom in enumerate(colonnes)
            },
            columns=list(colonnes),
        )
        table["produit_id"] = table["produit_id"].astype(int)
        table["jour_semaine"] = table["jour_semaine"].astype(int)
        table["plage_horaire_id"] = table["plage_horaire_id"].astype("Int64")
        for colonne in ("date_creation", "date_derniere_maj"):
            table[colonne] = pd.to_datetime(table[colonne])
        return table


# ---------------------------------------------------------------------------
# Chaine complete
# ---------------------------------------------------------------------------


def construire_et_ecrire_profils(
    fin: pd.Timestamp | str,
    semaines: int = FENETRE_SEMAINES_DEFAUT,
    fabrique_connexion=None,
) -> tuple[pd.DataFrame, RapportProfils, dict[str, int]]:
    """Chaine complete : lecture SQL -> calcul Python -> ecriture SQL.

    Le SEUL point de variation entre le local et la production est
    ``fabrique_connexion`` : la logique metier, elle, est unique.
    """
    from src.data.lecture_monitoring import lire_monitoring

    fenetre = fenetre_historique(fin, semaines)
    source = lire_monitoring(
        debut=fenetre.debut, fin=fenetre.fin, fabrique_connexion=fabrique_connexion
    )
    profils, rapport = calculer_profils(source, fenetre=fenetre)
    compteurs = EcrivainProfils(fabrique_connexion).ecrire(profils)
    logger.info("Profils sur fenetre %s : %s", fenetre, compteurs)
    return profils, rapport, compteurs
