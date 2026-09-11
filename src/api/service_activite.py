"""Assemblage de la reponse `/api/activite` (etape P9-2).

Ce module ne contient AUCUNE definition metier nouvelle. Chacune des quatre
notions dont l'API a besoin existe deja ailleurs dans le projet, et est
IMPORTEE plutot que redite :

    libelle produit     src/data/referentiel_produits.py   (dbo.ref_produits)
    perimetre/strategie src/models/routage.py              (routage_produits.yaml)
    type_jour           src/data/profils_produits.py       (calendrier `ferie_chome`)
    jour_semaine        pandas `dt.dayofweek`, 0 = lundi   (convention du projet)

Le dashboard, lui, ne lit ni le YAML ni le CSV ni le calendrier : il recoit ces
informations resolues dans le JSON. C'est ce qui ferme les manques M-2 et M-3
du contrat de donnees.

Regles de serialisation non negociables (contrat, section 20) :

1. `null` reste `null`. Aucun `fillna(0)` nulle part. Un `0` est une valeur
   mesuree ou prevue, `null` est une absence.
2. `prediction` est recopiee telle quelle : pas de clip, pas de `max(0, .)`,
   pas d'arrondi. L'arrondi est une decision d'AFFICHAGE.
3. Un creneau futur n'a pas de reel, meme si une ligne existe en base.

Densification (etape P9-3c)
---------------------------
`series` couvre la grille complete de la journee — 96 / 24 / 1 points selon la
maille — alors que `monitoring_activite_produits` reste SPARSE. Les creneaux
absents sont fabriques A LA LECTURE, jamais ecrits. Un creneau absent vaut
`reel = 0` s'il est integralement couvert par le watermark du batch, et
`reel = null` sinon. La regle 1 ci-dessus n'est pas affaiblie : ce zero n'est
pas un `fillna`, c'est la lecture d'une absence dans une periode dont on sait
qu'elle a ete comptee.
"""

from __future__ import annotations

import datetime as dt
import logging

import pandas as pd

from src.api import lecture_dashboard

logger = logging.getLogger(__name__)

#: Etats de disponibilite du reel (contrat section 12), ensemble ferme.
DISPO_CLOSE = "close"
DISPO_EN_COURS = "en_cours"
DISPO_FUTUR = "futur"

NIVEAUX = ("15min", "heure", "jour")

#: Champs statistiques du profil, recopies tels quels (NULL compris).
CHAMPS_PROFIL = (
    "nb_transactions_moyen",
    "nb_transactions_median",
    "ecart_type",
    "nb_transactions_min",
    "nb_transactions_max",
    "nb_jours_analyse",
)


class ProduitInexistant(LookupError):
    """`produit_id` hors du referentiel projet (1..46)."""


class NiveauIncoherent(ValueError):
    """Le `niveau` demande contredit la maille du produit au registre."""


class DateInvalide(ValueError):
    """La date fournie n'est pas une date ISO `AAAA-MM-JJ`."""


class ArchitectureInvalide(ValueError):
    """`MYWAFACASH_BATCH_ARCHITECTURE` porte une valeur inconnue.

    C'est un defaut de CONFIGURATION, pas de requete ni de base. Il porte donc
    son propre type, afin que l'API ne le rende pas comme une erreur SQL : un
    exploitant lisant « lecture impossible » chercherait la panne du cote du
    serveur, alors qu'une variable d'environnement est en cause.
    """


class PlageInvalide(ValueError):
    """Le `plage_horaire_id` demande n'existe pas dans la grille de la maille.

    Levee plutot que rabattue sur un defaut : un slot hors grille lu en base ne
    ramenerait AUCUNE ligne, et le dashboard afficherait neuf points vides sans
    qu'aucune erreur ne soit visible. L'absence de donnee et la demande
    impossible sont deux choses differentes, et seule la seconde est un defaut
    de l'appelant.
    """


# ---------------------------------------------------------------------------
# Referentiel : produit_id -> libelle + routage
# ---------------------------------------------------------------------------


def _registre_produits() -> dict[int, dict]:
    """`produit_id -> {libelle, statut_perimetre, strategie_code, maille}`.

    Construit en joignant le referentiel (source des libelles et des ids) au
    registre de routage (source du perimetre et de la strategie). Aucun mapping
    n'est recree ici, et l'ordre SQL n'entre jamais dans la construction des
    identifiants.
    """
    from src.data.referentiel_produits import charger_referentiel_produits
    from src.models.routage import charger_registre

    referentiel = charger_referentiel_produits()
    registre = charger_registre()

    resultat: dict[int, dict] = {}
    for produit_id, libelle in zip(
        referentiel["produit_id"].astype(int), referentiel["produit"].astype(str)
    ):
        entree = registre[libelle]
        resultat[int(produit_id)] = {
            # Libelle EXACT du referentiel, fautes historiques et espaces
            # compris : les corriger romprait la jointure avec le registre.
            "libelle": libelle,
            "statut_perimetre": entree.statut,
            "strategie_code": entree.strategie_code,
            "maille": entree.maille,
        }
    return resultat


def resoudre_produit(produit_id: int, niveau: str | None = None) -> dict:
    """Identite complete d'un produit, avec sa maille de restitution.

    La maille EFFECTIVE d'un produit hors perimetre est `jour` : le registre lui
    donne `maille: null` (il n'a pas de maille de SERVICE, c'est-a-dire pas de
    prevision), mais le batch stocke bien son reel en une ligne par jour
    (contrat section 11). Confondre les deux ferait disparaitre leur activite
    reelle.
    """
    produits = _registre_produits()
    if produit_id not in produits:
        raise ProduitInexistant(
            f"produit_id {produit_id} absent du referentiel projet (1..46)"
        )
    produit = dict(produits[produit_id])

    maille_service = produit["maille"]
    niveau_effectif = maille_service if maille_service is not None else "jour"

    if niveau is not None:
        if niveau not in NIVEAUX:
            raise NiveauIncoherent(
                f"niveau {niveau!r} inconnu ; valeurs admises : {list(NIVEAUX)}"
            )
        if niveau != niveau_effectif:
            raise NiveauIncoherent(
                f"produit_id {produit_id} ({produit['libelle']!r}) est restitue a la "
                f"maille {niveau_effectif!r} d'apres le registre de routage "
                f"(statut {produit['statut_perimetre']!r}), pas {niveau!r}"
            )

    produit["niveau_agregation"] = niveau_effectif
    return produit


# ---------------------------------------------------------------------------
# Contexte de la date
# ---------------------------------------------------------------------------


def analyser_date(valeur: str) -> dt.date:
    """`AAAA-MM-JJ` vers une date. Toute autre forme est refusee."""
    if not isinstance(valeur, str) or not valeur.strip():
        raise DateInvalide("parametre `date` absent ou vide")
    try:
        return dt.date.fromisoformat(valeur.strip())
    except ValueError as erreur:
        raise DateInvalide(
            f"date {valeur!r} invalide ; format attendu AAAA-MM-JJ"
        ) from erreur


def jour_semaine(date: dt.date) -> int:
    """0 = lundi ... 6 = dimanche.

    Convention `pandas.dt.dayofweek` du projet, celle des profils et de tout le
    feature engineering. `DATEPART(weekday)` de SQL Server n'est PAS utilise :
    il depend de `@@DATEFIRST` et compte a partir du dimanche.
    """
    return int(pd.Timestamp(date).dayofweek)


def type_jour(date: dt.date, feries: set | None = None) -> str:
    """`'FERIE'` ou `'NORMAL'`, avec la definition UNIQUE du projet.

    Deleguee a `src.data.profils_produits`, qui la tient elle-meme de
    `est_ferie` du feature engineering. L'API ne redefinit pas les feries :
    une seconde definition ferait diverger le `type_jour` du profil stocke de
    celui demande a la lecture, et le profil d'un jour ferie serait perdu.
    """
    from src.data.profils_produits import type_jour_des_dates

    serie = type_jour_des_dates(pd.Series([pd.Timestamp(date)]), feries)
    return str(serie.iloc[0])


# ---------------------------------------------------------------------------
# Disponibilite du reel
# ---------------------------------------------------------------------------


def disponibilite(
    heure_debut, heure_fin, date_plage: dt.date, niveau: str, maintenant: dt.datetime
) -> str:
    """`close` / `en_cours` / `futur` (contrat section 12).

    Le filtre porte sur `heure_fin`/`heure_debut`, JAMAIS sur `date_creation` :
    l'instant d'ecriture d'une ligne ne dit rien de la fin de la periode qu'elle
    mesure.

    A la maille `jour`, il n'y a pas de bornes horaires stockees : la periode
    est la journee elle-meme, donc `[date_plage 00:00, lendemain 00:00[`. C'est
    la seule reconstruction faite par l'API, et elle ne fabrique aucun creneau —
    elle borne un jour par son lendemain.
    """
    if niveau == "jour" or heure_debut is None or heure_fin is None:
        debut = dt.datetime.combine(date_plage, dt.time.min)
        fin = debut + dt.timedelta(days=1)
    else:
        debut = _en_datetime(heure_debut)
        fin = _en_datetime(heure_fin)

    if fin <= maintenant:
        return DISPO_CLOSE
    if debut <= maintenant:
        return DISPO_EN_COURS
    return DISPO_FUTUR


def est_futur_calendaire(
    heure_debut, heure_fin, date_plage: dt.date, niveau: str,
    watermark: dt.datetime,
) -> bool:
    """Le creneau n'a-t-il PAS ENCORE COMMENCE dans le temps du scenario ?

    Cette fonction repond a une question plus etroite que `disponibilite` — et
    la distinction est tout l'objet de P9-9.

    `disponibilite(..., watermark)` rend `futur` des que `heure_debut >
    watermark`. Or le watermark est une borne de TRAITEMENT, pas une horloge :
    il recouvre donc deux situations que rien ne separe a ce niveau.

        1. le creneau n'a pas encore commence          -> vrai futur
        2. le creneau est passe, mais le batch est EN RETARD et n'y est pas
           encore parvenu                              -> ignorance

    Les confondre serait faux dans le sens le plus dangereux : dans le cas 2, la
    periode a bien eu lieu, des transactions ont pu s'y produire, et afficher
    `0` affirmerait une absence que rien n'a mesuree. Le cas 1 est le seul ou
    le zero est deductible sans lire quoi que ce soit.

    Le depart se fait sur la DATE, seule information de calendrier disponible
    ici : le watermark progresse au fil du scenario, et la journee qu'il occupe
    est la journee « en cours » du temps simule.

        date_plage == date du watermark   -> futur si le creneau commence apres
                                             le watermark. Sur la journee que le
                                             batch occupe, la progression du
                                             watermark EST celle du scenario :
                                             ce qui la suit n'a pas commence.
        toute autre date                  -> JAMAIS futur. Une date anterieure
                                             est du passe. Une date POSTERIEURE
                                             a la journee du watermark ne peut
                                             pas etre distinguee, avec la seule
                                             information disponible ici, d'un
                                             batch simplement en retard.

    La seconde ligne est celle qui protege le cas 2, et elle est deliberement
    CONSERVATRICE. Le watermark est une borne de TRAITEMENT, pas une horloge :
    un watermark au 01/01 devant une date demandee au 04/05 peut aussi bien
    signifier « le 04/05 n'a pas encore eu lieu » que « le batch est arrete
    depuis quatre mois ». Rien dans la reponse ne permet de trancher, et des
    deux lectures possibles la seule sans risque est l'ignorance : afficher
    `null` sur une periode reellement ecoulee ne fait que taire une valeur,
    tandis qu'afficher `0` affirmerait une absence de transactions que personne
    n'a mesuree — et masquerait justement la panne du batch qu'il faut voir.

    Le fonctionnement NOMINAL de la demonstration n'est pas gene par cette
    prudence : le scenario avance le watermark pas a pas, la journee consultee
    est donc celle du watermark, et tous ses creneaux a venir recoivent bien
    leur zero.

    Rien n'est lu en base, aucune horloge systeme n'est consultee : `datetime.now()`
    ferait diverger le dashboard du temps simule de la demonstration, ce que le
    projet interdit partout ailleurs.
    """
    if date_plage != watermark.date():
        return False
    debut, _ = bornes_periode(heure_debut, heure_fin, date_plage, niveau)
    return debut > watermark


def _en_datetime(valeur) -> dt.datetime:
    if isinstance(valeur, dt.datetime):
        return valeur
    return pd.Timestamp(valeur).to_pydatetime()


# ---------------------------------------------------------------------------
# Borne reellement traitee par le batch (etape P9-3b)
# ---------------------------------------------------------------------------
#
# `disponibilite` ci-dessus repond a « cette periode est-elle passee ? » en
# consultant l'HORLOGE. C'est la bonne question pour savoir s'il est legitime
# d'attendre une valeur, et la mauvaise pour savoir si la valeur est ARRIVEE :
# une periode close depuis une heure reste sans donnee si le batch a une heure
# de retard. Les deux notions sont ici gardees SEPAREES et non fusionnees.
#
# La borne « donnee arrivee » est `batch_agregation_etat.watermark_date_op`,
# et elle seule. C'est la seule information du projet qui distingue « aucune
# transaction » de « pas encore traite », parce que le batch l'avance meme
# quand le lot est vide (`batch_agregation.Batch.executer`, branche
# `transactions.empty`). Les deux autres candidats audites ne le peuvent pas :
#
#   `source_activite.watermark(...)`  se deduit du MAX(heure_debut) des lignes
#       ECRITES. Une periode sans transaction n'ecrit aucune ligne, donc ne
#       fait pas avancer cette borne : elle confond exactement les deux cas
#       qu'il s'agit de distinguer.
#   `source_activite.ancre(...)`      est un MAX(date_plage), donc un JOUR. Il
#       a la meme faiblesse et n'a de surcroit aucune resolution intra-jour.
#
# Ces deux fonctions restent justes pour ce qu'elles servent (cadencer
# l'ordonnanceur sur la donnee observee) et ne sont pas touchees.

#: Flux d'agregation dont l'API lit l'etat. Surchargeable comme les autres
#: parametres d'environnement du projet, pour que le passage de la base de
#: demonstration a la production ne demande aucune modification de code.
FLUX_BATCH_DEFAUT = "demo_p8_6a"


def flux_batch() -> str:
    """Nom du flux d'agregation interroge par l'API."""
    import os

    return os.environ.get("MYWAFACASH_BATCH_FLUX", FLUX_BATCH_DEFAUT)


#: Architectures d'etat du batch. Elles ne different que par la TABLE lue et la
#: COLONNE qui y porte la couverture ; tout l'aval est identique.
#:
#:   'historique' -> dbo.batch_agregation_etat   .watermark_date_op
#:   'temps_reel' -> dbo.batch_temps_reel_etat   .derniere_borne_fin
ARCHITECTURES = ("historique", "temps_reel")

#: Variable d'environnement de pilotage. C'est une propriete du PROCESSUS, au
#: meme titre que `MYWAFACASH_SQL_DATABASE` : elle s'applique a tout ce qui
#: tourne dans cet environnement — API, ordonnanceur, Classe 2, profils — pour
#: que ces quatre vues lisent la MEME borne de couverture. Deux sources d'etat
#: concurrentes dans un meme deploiement produiraient deux verites divergentes,
#: exactement le defaut que P9-6 et P9-13 ont supprime.
VARIABLE_ARCHITECTURE = "MYWAFACASH_BATCH_ARCHITECTURE"

ARCHITECTURE_DEFAUT = "historique"


def architecture_batch() -> str:
    """Architecture d'etat demandee par l'environnement, validee.

    Le defaut est `'historique'` : sans configuration, le comportement est
    STRICTEMENT celui d'avant cette etape.

    Raises
    ------
    ArchitectureInvalide
        Valeur non reconnue. On refuse plutot que de retomber silencieusement
        sur le defaut : une faute de frappe dans une variable d'environnement
        de production ferait lire la mauvaise table d'etat, donc afficher une
        couverture qui n'est pas la bonne — et rien ne le signalerait. C'est le
        meme principe que `src.data.referentiel_produits.source_effective`.
    """
    import os

    # Une variable posee mais VIDE vaut absente : c'est un artefact courant des
    # scripts de lancement (`set VAR=`), et la traiter comme une valeur fautive
    # ferait echouer un demarrage par ailleurs correct. Meme convention que
    # `MYWAFACASH_SQL_TABLE_SOURCE`.
    demande = (os.environ.get(VARIABLE_ARCHITECTURE) or "").strip().lower()
    if not demande:
        return ARCHITECTURE_DEFAUT
    if demande not in ARCHITECTURES:
        raise ArchitectureInvalide(
            f"{VARIABLE_ARCHITECTURE} = {demande!r} : valeur inconnue, "
            f"attendu l'une de {list(ARCHITECTURES)}"
        )
    return demande


def watermark_batch(flux: str | None = None, fabrique_connexion=None) -> dt.datetime | None:
    """Instant jusqu'auquel le batch a REELLEMENT traite, ou `None`.

    `None` couvre deux situations volontairement rendues identiques a l'appelant
    — flux inconnu, et flux declare mais couverture `NULL` — parce qu'elles ont
    la meme consequence : rien ne peut etre affirme traite. Aucune valeur par
    defaut n'est fabriquee, et l'horloge n'est jamais consultee en remplacement.

    DEUX ARCHITECTURES, UNE SEULE INTERFACE (etape D-3)
    ---------------------------------------------------
    La table lue et la colonne qui y porte la couverture dependent de
    :func:`architecture_batch` :

        'historique'  dbo.batch_agregation_etat   .watermark_date_op
        'temps_reel'  dbo.batch_temps_reel_etat   .derniere_borne_fin

    En architecture temps reel, `derniere_borne_fin` est le `T` du dernier
    cycle REUSSI du worker. Ce n'est PAS l'horloge : c'est l'horloge telle
    qu'elle etait au dernier cycle dont l'ecriture a abouti. Si le worker
    s'arrete, elle cesse d'avancer — et la propriete que tout l'aval protege,
    « une periode close depuis une heure reste inconnue si le batch a une heure
    de retard », est donc integralement preservee.

    Elle n'est jamais utilisee pour calculer une fenetre : le worker borne la
    sienne sur l'horloge, `[T - 30 min ; T]`, et ne lit pas cette colonne.
    """
    flux = flux if flux is not None else flux_batch()

    # L'AIGUILLAGE, et il n'y en a pas d'autre dans le projet. Les quatre
    # consommateurs de cette fonction — API, ordonnanceur, historique_jour,
    # alimenter_profils — obtiennent ainsi la meme borne sans en savoir la
    # provenance : leur interface reste `datetime | None`.
    if architecture_batch() == "temps_reel":
        etat = lecture_dashboard.lire_watermark_temps_reel(flux, fabrique_connexion)
        colonne = "derniere_borne_fin"
    else:
        etat = lecture_dashboard.lire_watermark_batch(flux, fabrique_connexion)
        colonne = "watermark_date_op"

    if etat is None or etat.get(colonne) is None:
        return None
    return _en_datetime(etat[colonne])


def bornes_periode(
    heure_debut, heure_fin, date_plage: dt.date, niveau: str
) -> tuple[dt.datetime, dt.datetime]:
    """`[debut, fin[` d'une periode, meme reconstruction que `disponibilite`.

    Extraite pour que les deux notions — periode passee, periode traitee —
    reposent sur des bornes IDENTIQUES. Les redefinir de leur cote les ferait
    diverger au premier changement de maille.
    """
    if niveau == "jour" or heure_debut is None or heure_fin is None:
        debut = dt.datetime.combine(date_plage, dt.time.min)
        return debut, debut + dt.timedelta(days=1)
    return _en_datetime(heure_debut), _en_datetime(heure_fin)


def est_traitee(
    heure_debut, heure_fin, date_plage: dt.date, niveau: str, watermark: dt.datetime | None
) -> bool:
    """La periode a-t-elle ete INTEGRALEMENT couverte par le batch ?

    Critere : `heure_fin <= watermark`. C'est `heure_fin` et non `heure_debut`
    qui tranche, et le cas n'est pas theorique — l'etat reel du flux
    `demo_p8_6a` porte un watermark a 09:10 alors que le creneau 15min
    `[09:00, 09:15[` et le creneau horaire `[09:00, 10:00[` sont tous deux
    ecrits, donc PARTIELS. Les declarer traites sur la foi de leur seule
    presence figerait un comptage incomplet.

    Consequence directe, mise en oeuvre en P9-3c : une periode traitee et
    SANS ligne en base peut etre representee par `reel = 0` — l'absence y est
    une mesure. Une periode non traitee ne le peut pas : son absence est une
    ignorance. Cette fonction ne fait que rendre le booleen ; elle ne fabrique
    aucun creneau et n'ecrit nulle part.

    Un watermark `None` rend `False` pour toute periode : sans borne connue,
    rien n'est affirme traite.
    """
    if watermark is None:
        return False
    _, fin = bornes_periode(heure_debut, heure_fin, date_plage, niveau)
    return fin <= watermark


# ---------------------------------------------------------------------------
# Densification de la grille (etape P9-3c)
# ---------------------------------------------------------------------------
#
# `monitoring_activite_produits` est SPARSE et le reste : le batch n'ecrit une
# ligne que la ou il a compte au moins une transaction. Une heure creuse n'y
# laisse aucune trace. Cette section fabrique, A LA LECTURE SEULE, les creneaux
# manquants pour que le dashboard recoive la grille complete de la journee.
#
# Rien n'est ecrit en base. La sparsite est une propriete du STOCKAGE, la
# grille complete une propriete de la PRESENTATION ; les confondre reviendrait
# a inserer des dizaines de milliers de zeros par jour dans une table dont
# l'index est justement dimensionne pour ne porter que le non-vide.
#
# La cardinalite et le pas de chaque maille ne sont pas redits ici : ils sont
# IMPORTES de `src.data.batch_agregation`, le module qui ECRIT. Les recopier
# ferait diverger la grille lue de la grille ecrite au premier changement de
# maille, et l'API fabriquerait alors des creneaux que le batch ne peut pas
# remplir.


def grille_slots(niveau: str) -> list[int | None]:
    """Tous les `plage_horaire_id` attendus pour une journee a cette maille.

    `[1..96]` en 15 min, `[1..24]` a l'heure, `[None]` au jour — un seul point,
    dont le slot est `NULL` (contrat section 10 : « pas de faux creneaux
    1..96 » a la maille jour).
    """
    from src.data.batch_agregation import SLOTS_PAR_NIVEAU

    if niveau not in SLOTS_PAR_NIVEAU:
        raise NiveauIncoherent(f"niveau {niveau!r} inconnu pour la grille")
    nombre = SLOTS_PAR_NIVEAU[niveau]
    if nombre is None:
        return [None]
    return list(range(1, nombre + 1))


def bornes_slot(slot: int | None, date_plage: dt.date, niveau: str):
    """Bornes `[debut, fin[` d'un creneau FABRIQUE, ou `(None, None)` au jour.

    Formule inverse exacte de `batch_agregation._plage_horaire_id` :
    `debut = date_plage + (slot - 1) * pas`. Elle est deja ecrite deux fois
    dans le projet — a l'ecriture (batch) et a la lecture moteur
    (`adaptateur_sql._construire_slot_start`) — et n'est pas reinventee : le
    pas vient du meme dictionnaire que celui du batch.

    A la maille `jour`, les bornes stockees sont `NULL` et le restent : les
    lignes reelles portent `heure_debut = heure_fin = NULL`, et un creneau
    fabrique qui porterait des bornes non nulles ne serait pas de la meme forme
    que la ligne qu'il remplace.
    """
    from src.data.batch_agregation import PAS_PAR_NIVEAU

    if niveau == "jour" or slot is None:
        return None, None
    pas = PAS_PAR_NIVEAU[niveau].to_pytimedelta()
    debut = dt.datetime.combine(date_plage, dt.time.min) + (int(slot) - 1) * pas
    return debut, debut + pas


# ---------------------------------------------------------------------------
# Assemblage
# ---------------------------------------------------------------------------


def _cle_slot(valeur) -> int | None:
    """`plage_horaire_id` normalise. `None` reste `None` (maille `jour`)."""
    return None if valeur is None else int(valeur)


def _iso(valeur):
    """Horodatage ISO, ou `None`. Ne fabrique jamais de valeur."""
    if valeur is None:
        return None
    return _en_datetime(valeur).isoformat()


def _nombre(valeur):
    """Recopie d'un nombre sans arrondi ni clip. `None` reste `None`."""
    if valeur is None:
        return None
    return float(valeur)


def _profil_json(ligne: dict | None) -> dict | None:
    """Le profil d'un creneau, ou `None` s'il n'en existe pas.

    Aucun profil n'est fabrique quand il manque, et aucune statistique `NULL`
    n'est remplacee par zero : `ecart_type` est `null` quand
    `nb_jours_analyse = 1` parce qu'il est INDEFINI, pas nul.
    """
    if ligne is None:
        return None
    profil = {champ: ligne.get(champ) for champ in CHAMPS_PROFIL}
    for champ in ("nb_transactions_moyen", "nb_transactions_median", "ecart_type"):
        profil[champ] = _nombre(profil[champ])
    for champ in ("nb_transactions_min", "nb_transactions_max", "nb_jours_analyse"):
        profil[champ] = None if profil[champ] is None else int(profil[champ])
    return profil


def construire_activite(
    produit_id: int,
    date: dt.date,
    niveau: str | None = None,
    maintenant: dt.datetime | None = None,
    fabrique_connexion=None,
) -> dict:
    """Reponse complete de `/api/activite` pour un produit et une journee."""
    produit = resoudre_produit(produit_id, niveau)
    niveau_effectif = produit["niveau_agregation"]
    maintenant = maintenant or dt.datetime.now()

    js = jour_semaine(date)
    tj = type_jour(date)

    # Borne reellement traitee par le batch. Lue UNE fois par reponse : elle
    # decide du `0` de chaque creneau absent (P9-3c), est jointe a chaque point
    # sous `traite_par_batch` et rendue telle quelle dans le contexte.
    marque = watermark_batch(fabrique_connexion=fabrique_connexion)

    reel = lecture_dashboard.lire_reel(
        niveau_effectif, produit_id, date, fabrique_connexion
    )
    previsions = lecture_dashboard.lire_previsions(
        niveau_effectif, produit_id, date, fabrique_connexion
    )
    # Le profil est demande pour TOUS les produits (P9-15). Il l'etait autrefois
    # pour les seuls produits actifs, parce que `perimetre_profils()` n'admettait
    # que les mailles de service et qu'une requete pour un hors-perimetre rendait
    # toujours zero ligne. Ce n'est plus vrai : le perimetre des profils couvre
    # desormais les 46 produits du referentiel, les non servis a la maille
    # 'jour' — celle que `niveau_effectif` leur donne deja ci-dessus.
    #
    # Cela ne leur ouvre AUCUNE prevision : `lire_previsions` reste interrogee
    # separement, et `monitoring_predictions` n'est alimentee que pour les
    # produits servis.
    profils = lecture_dashboard.lire_profils(
        niveau_effectif, produit_id, js, tj, fabrique_connexion
    )

    # Indexation par cle exacte. Aucune tolerance, aucun `BETWEEN`, aucun
    # rapprochement par timestamp : les index uniques des trois tables
    # garantissent qu'une cle designe au plus une ligne, donc aucun doublon.
    par_slot_prevision = {_cle_slot(l["plage_horaire_id"]): l for l in previsions}
    par_slot_profil = {_cle_slot(l["plage_horaire_id"]): l for l in profils}
    par_slot_reel = {_cle_slot(l["plage_horaire_id"]): l for l in reel}

    # La serie couvre desormais la GRILLE COMPLETE de la journee (etape P9-3c),
    # et non plus les seules lignes ecrites : 96 creneaux en 15 min, 24 a
    # l'heure, 1 au jour. Le LEFT JOIN a partir du reel du contrat (section 7)
    # est conserve dans son fond — une ligne reelle presente n'est jamais
    # remplacee ni recalculee — mais son support devient la grille attendue.
    #
    # Les slots eventuellement prevus HORS grille sont ajoutes a la fin plutot
    # qu'ignores : ils ne devraient pas exister (les contraintes
    # `CK_*_forme_maille` les interdisent en base), et les taire ferait
    # disparaitre de l'affichage une donnee anormale au lieu de la montrer.
    grille = grille_slots(niveau_effectif)
    hors_grille = sorted(
        (s for s in par_slot_prevision if s not in set(grille)),
        key=lambda s: (s is not None, s),
    )

    series = []
    for slot in list(grille) + hors_grille:
        ligne_reel = par_slot_reel.get(slot)
        ligne_prev = par_slot_prevision.get(slot)

        # Bornes du creneau. Celles des lignes STOCKEES priment toujours : elles
        # sont la verite ecrite. Les bornes fabriquees ne servent qu'aux
        # creneaux qu'aucune table ne porte, par la formule inverse exacte de
        # celle du batch.
        source = ligne_reel or ligne_prev
        if source is not None:
            heure_debut = source.get("heure_debut")
            heure_fin = source.get("heure_fin")
        else:
            heure_debut, heure_fin = bornes_slot(slot, date, niveau_effectif)

        dispo = disponibilite(
            heure_debut, heure_fin, date, niveau_effectif, maintenant
        )
        traitee = est_traitee(
            heure_debut, heure_fin, date, niveau_effectif, marque
        )

        # Le coeur de P9-3c, en trois cas exclusifs :
        #
        #   ligne presente        -> sa valeur EXACTE, un vrai `0` compris.
        #   absente + traitee     -> `0` : le batch a couvert la periode en
        #                            entier et n'y a rien compte ; l'absence est
        #                            une MESURE.
        #   absente + non traitee -> `null` : l'absence est une IGNORANCE.
        #
        # Ce n'est PAS un `fillna(0)` : le zero depend du watermark, pas du
        # trou. Et le futur reste prioritaire — un creneau a venir n'a pas de
        # reel, ni stocke ni fabrique.
        if dispo == DISPO_FUTUR:
            valeur_reel = None
        elif ligne_reel is not None:
            valeur_reel = int(ligne_reel["nb_transactions"])
        elif traitee:
            valeur_reel = 0
        else:
            valeur_reel = None

        # `prediction` est recopiee telle quelle. L'invariant SQL
        # CK_predictions_valeur_si_ok garantit deja qu'elle est NULL des que le
        # statut n'est pas 'ok' ; on ne la reecrit pas, on ne la comble pas.
        if ligne_prev is None:
            prediction, statut, message = None, None, None
        else:
            prediction = _nombre(ligne_prev["prediction"])
            statut = ligne_prev["statut"]
            message = ligne_prev["message"]

        series.append(
            {
                "plage_horaire_id": slot,
                "heure_debut": _iso(heure_debut),
                "heure_fin": _iso(heure_fin),
                "disponibilite_reel": dispo,
                # Le batch a-t-il couvert cette periode EN ENTIER ? Distinct de
                # `disponibilite_reel`, qui ne parle que de l'horloge. C'est ce
                # booleen — et non `dispo == 'close'` — qui autorisera l'etape
                # suivante a representer une absence de ligne par `reel = 0`.
                "traite_par_batch": traitee,
                "reel": valeur_reel,
                "prediction": prediction,
                "statut": statut,
                "message": message,
                "profil": _profil_json(par_slot_profil.get(slot)),
            }
        )

    return {
        "produit": {
            "produit_id": int(produit_id),
            "libelle": produit["libelle"],
            "niveau_agregation": niveau_effectif,
            "statut_perimetre": produit["statut_perimetre"],
            "strategie_code": produit["strategie_code"],
        },
        "contexte": {
            "date_plage": date.isoformat(),
            "jour_semaine": js,
            "type_jour": tj,
            "genere_a": maintenant.isoformat(),
            # `genere_a` est l'horloge ; `batch` est la DONNEE. Les deux sont
            # rendus separement, jamais l'un a la place de l'autre.
            "batch": {
                "flux": flux_batch(),
                "watermark": marque.isoformat() if marque is not None else None,
            },
            "fraicheur": {
                # MAX sur la selection. Une valeur ancienne n'est PAS
                # interpretee comme une erreur : elle peut vouloir dire
                # « stable » (contrat section 16). L'API la transmet, sans
                # verdict.
                "reel_derniere_maj": _max_maj(reel),
                "prediction_derniere_maj": _max_maj(previsions),
                "profil_derniere_maj": _max_maj(profils),
            },
        },
        "series": series,
    }


def _max_maj(lignes: list[dict]) -> str | None:
    valeurs = [l.get("date_derniere_maj") for l in lignes if l.get("date_derniere_maj")]
    if not valeurs:
        return None
    return _en_datetime(max(valeurs)).isoformat()


# ---------------------------------------------------------------------------
# Vue « prochain creneau a predire » (etape P9-5)
# ---------------------------------------------------------------------------
#
# La vue `/api/activite` rend une JOURNEE entiere. La vue metier de P9-5 rend
# UN creneau — le prochain a predire — replace dans son historique : les 8
# occurrences precedentes du meme jour de semaine au meme creneau, le profil,
# la prevision, et le reel du jour des qu'il arrive.
#
# Rien n'est recalcule ici. Le creneau cible se DEDUIT du watermark du batch,
# par les memes fonctions que le reste du module (`bornes_slot`, `est_traitee`),
# et jamais de `datetime.now()` : pendant une demonstration, l'horloge de la
# machine et le temps simule du scenario n'ont aucune raison de coincider, et
# c'est le temps simule qui fait foi.

#: Profondeur de l'historique rendu par `/api/creneau`. Huit occurrences, comme
#: le `nb_jours_analyse` des profils : les deux vues parlent alors de la meme
#: profondeur, et le profil affiche a cote de l'historique le resume vraiment.
SEMAINES_HISTORIQUE = 8

#: Nombre d'occurrences hebdomadaires de la MOYENNE MOBILE 4 SEMAINES (P9-11).
#: C'est le `metriques.cycles_moyenne_mobile` de `config/config.yaml`, redit ici
#: plutot qu'importe : `src.models.baseline` — qui porte la definition de
#: reference — tire `scipy` et la chaine MLflow, dont rien n'a sa place dans le
#: chemin de LECTURE de l'API. La valeur est verrouillee par un test qui la
#: compare a la configuration, de sorte qu'une divergence est detectee et non
#: subie.
#:
#: A ne confondre avec AUCUNE des autres « moyennes mobiles » du projet :
#:
#:   * le PROFIL BATCH (`monitoring_profils_produits.nb_transactions_moyen`)
#:     resume 8 semaines et est indexe SANS date : il ne peut pas produire une
#:     valeur par date d'observation, et n'est pas utilise ici ;
#:   * `mm7` / `mm56` (`src.inference.regles`) moyennent des jours CONSECUTIFS
#:     pour deux produits de Classe 2, et sont sans rapport avec cette baseline.
#:
#: Celle-ci echantillonne les 4 occurrences precedentes du MEME JOUR DE SEMAINE.
CYCLES_MOYENNE_MOBILE = 4


class CreneauIndisponible(RuntimeError):
    """Aucun creneau cible ne peut etre designe (watermark inconnu)."""


def cardinal_grille(niveau: str) -> int | None:
    """Cardinalite de la grille, lue du module qui ECRIT. Jamais redite ici."""
    from src.data.batch_agregation import SLOTS_PAR_NIVEAU

    return SLOTS_PAR_NIVEAU[niveau]


def slot_cible(watermark: dt.datetime, niveau: str) -> tuple[int | None, dt.date]:
    """Le PREMIER creneau non integralement traite, et sa date.

    Definition retenue : le creneau cible est celui dont `heure_fin >
    watermark` — donc le creneau qui CONTIENT le watermark quand celui-ci tombe
    en son milieu, et le creneau qui COMMENCE au watermark quand celui-ci tombe
    sur une frontiere.

    Ce choix n'est pas une convenance : c'est le complement exact de
    `est_traitee`, qui declare traitee une periode si et seulement si
    `heure_fin <= watermark`. Le creneau cible est donc, par construction, le
    premier que `est_traitee` refuse encore — les deux notions ne peuvent pas
    diverger au premier changement de maille.

    Consequence assumee a la maille `heure` avec un watermark a 12:30 : la cible
    est `[12:00, 13:00[`, ecrite en base mais PARTIELLE. Son reel est rendu
    `null`, parce qu'un comptage incomplet n'est pas une mesure du creneau.

    A la maille `jour`, le creneau est la journee elle-meme : le slot vaut
    `None`, et la date est celle du jour que le watermark n'a pas encore clos.
    """
    from src.data.batch_agregation import PAS_PAR_NIVEAU

    if niveau not in PAS_PAR_NIVEAU:
        raise NiveauIncoherent(f"niveau {niveau!r} inconnu pour le creneau cible")

    if niveau == "jour":
        # Un watermark a minuit pile clot la veille : le jour cible est celui
        # qui commence a cet instant. Au-dela de minuit, c'est le jour courant
        # qui reste ouvert.
        return None, watermark.date()

    pas = PAS_PAR_NIVEAU[niveau].to_pytimedelta()
    minuit = dt.datetime.combine(watermark.date(), dt.time.min)
    # Nombre de creneaux INTEGRALEMENT ecoules depuis minuit. Le creneau
    # suivant, d'indice 1-base `ecoules + 1`, est le premier dont la fin est
    # strictement posterieure au watermark.
    ecoules = int((watermark - minuit) // pas)
    cardinal = cardinal_grille(niveau)
    if ecoules >= cardinal:
        # Watermark a minuit du lendemain : la cible est le premier creneau du
        # jour suivant, jamais un slot 97 que la grille ne porte pas.
        return 1, watermark.date() + dt.timedelta(days=1)
    return ecoules + 1, watermark.date()


def valider_slot(plage_horaire_id, niveau: str) -> int | None:
    """Le slot DEMANDE explicitement, valide contre la grille de la maille.

    C'est la seconde facon — et la seule autre — de designer le creneau cible :
    `slot_cible` le deduit du watermark (mode « automatique »), celle-ci le
    recoit de l'appelant. Les deux rendent un rang 1-base sur la MEME grille,
    celle de `grille_slots`, elle-meme importee du module qui ecrit. Aucune
    borne n'est redite ici : `1..96` et `1..24` ne sont ecrits nulle part dans
    cette fonction, ils sont LUS de `cardinal_grille`, ce qui interdit a la
    validation de diverger de la grille reellement stockee.

    A la maille `jour`, la grille ne porte qu'un point dont le slot est `NULL` :
    toute plage demandee y est IGNOREE et `None` est rendu. Le choix est
    delibere — refuser serait plus strict mais rendrait le dashboard fragile au
    passage d'un produit 15 min a un produit jour, ou le selecteur peut encore
    porter une valeur au moment du changement. Ignorer ne peut fabriquer aucune
    donnee : le slot rendu est exactement celui du mode automatique.

    Rend `None` egalement quand rien n'est demande, ce qui laisse l'appelant
    sur son comportement automatique.
    """
    if plage_horaire_id is None:
        return None
    if niveau == "jour":
        return None

    try:
        slot = int(plage_horaire_id)
    except (TypeError, ValueError):
        raise PlageInvalide(
            f"plage_horaire_id {plage_horaire_id!r} n'est pas un entier"
        ) from None

    cardinal = cardinal_grille(niveau)
    if cardinal is None:  # pragma: no cover - deja traite par la branche `jour`
        return None
    if not 1 <= slot <= cardinal:
        raise PlageInvalide(
            f"plage_horaire_id {slot} hors de la grille de la maille {niveau!r} "
            f"(attendu 1..{cardinal})"
        )
    return slot


def dates_historiques(date: dt.date, semaines: int = SEMAINES_HISTORIQUE) -> list[dt.date]:
    """Les `semaines` occurrences PRECEDENTES du meme jour de semaine.

    Rendues du plus ancien au plus recent : `S-8` en tete, `S-1` en queue, qui
    est l'ordre de lecture d'un axe temporel. La date du jour n'en fait PAS
    partie — elle est le present, pas l'historique — et un recul strict par pas
    de 7 jours ne peut produire aucune date posterieure au present : c'est ce
    qui ferme la fuite de donnee future par construction, et non par filtrage.
    """
    return [date - dt.timedelta(weeks=k) for k in range(semaines, 0, -1)]


def _date_seule(valeur) -> dt.date:
    """`date_plage` normalisee en `date`. pyodbc peut rendre l'un ou l'autre."""
    if isinstance(valeur, dt.datetime):
        return valeur.date()
    if isinstance(valeur, dt.date):
        return valeur
    return _en_datetime(valeur).date()


# ---------------------------------------------------------------------------
# Les series de la JOURNEE (etape P9-7)
# ---------------------------------------------------------------------------
#
# P9-5 rend UN creneau replace dans son historique : un axe a 9 positions
# (`S-8`..`S-1`, puis le jour). Cet axe repond a « ce creneau est-il habituel ? »
# mais pas a « a quoi ressemble la journee ? » — sur une position temporelle
# unique, une courbe de forme n'a aucun sens a tracer.
#
# P9-7 ajoute le second axe : celui du TEMPS DE LA JOURNEE. Sur cet axe,
# quatre grandeurs distinctes, qui ne sont jamais melangees :
#
#   A. reel_courant        le reel du jour cible, creneau par creneau, qui
#                          s'arrete de lui-meme au watermark
#   B. historique          les 8 memes journees des 8 semaines precedentes
#   C. moyenne_8_semaines  l'agregation de B, CRENEAU PAR CRENEAU
#   D. prediction          UNE valeur, a l'index du seul creneau cible
#
# C est recalcule depuis B, et n'est PAS lu dans `monitoring_profils_produits`.
# Ce choix est delibere : le profil est indexe `(jour_semaine, type_jour)` sans
# date, sur une fenetre `nb_jours_analyse` qui lui est propre et qui n'est pas
# celle des 8 dates affichees. Le tracer comme moyenne de ces 8 dates ferait
# passer a cote de l'historique une courbe qui ne le resume pas. Le profil LU
# reste rendu tel quel, sous sa propre cle, et garde son role de reference du
# batch — les deux notions coexistent sans se confondre.
#
# Rien ici n'est un calcul metier nouveau : c'est une moyenne arithmetique de
# valeurs deja ecrites par le batch, faite a la lecture, jamais persistee.


def serie_journee(
    lignes: list[dict],
    date_plage: dt.date,
    niveau: str,
    marque: dt.datetime,
) -> list:
    """Une journee DENSE de reels, sur toute la grille de la maille.

    `lignes` sont les lignes ECRITES de cette date (table sparse). Chaque
    creneau de la grille recoit sa valeur par le MEME trilemme que P9-3c et que
    le `reel_courant` de P9-5, dans le meme ordre de priorite :

        futur                       -> 0      (pas encore commence : rien n'a pu
                                              se produire, c'est une certitude
                                              de calendrier, pas une mesure)
        ligne presente              -> valeur (definitive si traitee, PARTIELLE
                                              sinon — dans les deux cas c'est
                                              la derniere valeur connue)
        absente ET traitee          -> 0      (le batch a couvert, il n'a rien vu)
        absente ET en cours         -> 0      (le batch a lu le debut du creneau
                                              sans rien y compter : mesure
                                              partielle a zero)
        absente et NON traitee      -> None   (le batch n'a rien dit)

    Les deux branches « en cours » sont celles qui ont change avec la nouvelle
    regle metier, et elles ont le meme motif : la courbe et la TUILE du meme
    creneau doivent porter le meme reel. Servir `None` ici pendant que
    `construire_creneau` sert un comptage partiel ferait diverger deux vues du
    meme instant — un trou dans la courbe en face du chiffre qui l'affiche.

    Le dernier `None` demeure : une periode ECOULEE dont le batch n'a rien dit
    reste une ignorance, qu'aucun raisonnement de calendrier ne peut lever.

    Consequence d'affichage voulue : la courbe du reel ne s'interrompt plus au
    watermark, elle se prolonge a zero sur les creneaux a venir. Elle
    s'interrompt toujours, en revanche, sur une periode passee dont le batch
    n'a rien dit — ce qui reste la seule coupure legitime.
    """
    par_slot = {_cle_slot(l["plage_horaire_id"]): l for l in lignes}
    valeurs = []
    for slot in grille_slots(niveau):
        debut, fin = bornes_slot(slot, date_plage, niveau)
        ligne = par_slot.get(slot)
        # Les bornes STOCKEES priment sur les bornes fabriquees, comme partout
        # ailleurs dans ce module : une ligne ecrite porte la verite du batch.
        if ligne is not None and ligne.get("heure_debut") is not None:
            debut, fin = ligne["heure_debut"], ligne["heure_fin"]

        if disponibilite(debut, fin, date_plage, niveau, marque) == DISPO_FUTUR:
            # Au-dela du watermark. Deux cas, que `est_futur_calendaire`
            # separe : le creneau n'a pas encore commence (zero deductible du
            # calendrier), ou il est passe et le batch est en retard (ignorance,
            # donc `None`). Aucune ligne n'est lue dans un cas comme dans
            # l'autre — une valeur eventuellement ecrite en avance sur un
            # creneau futur reste ignoree, exactement comme avant.
            valeurs.append(
                0
                if est_futur_calendaire(debut, fin, date_plage, niveau, marque)
                else None
            )
            continue
        traitee = est_traitee(debut, fin, date_plage, niveau, marque)
        if ligne is not None:
            # Une ligne NON traitee est un comptage partiel. La courbe de la
            # journee sert desormais cette valeur au lieu de `None`, pour la
            # meme raison que la tuile : c'est la derniere valeur connue, et
            # l'interrompre ferait diverger la courbe du chiffre affiche juste
            # a cote pour le MEME creneau.
            valeurs.append(int(ligne["nb_transactions"]))
        elif traitee:
            valeurs.append(0)
        elif (
            disponibilite(debut, fin, date_plage, niveau, marque) == DISPO_EN_COURS
            and bornes_periode(debut, fin, date_plage, niveau)[0] < marque
        ):
            # Meme regle que `construire_creneau`, borne STRICTE comprise : le
            # watermark pose exactement sur le debut n'a rien parcouru du
            # creneau, et ne fonde donc aucun zero. Aligner les deux est le
            # point de R1 : la tuile et la courbe decrivent le meme creneau,
            # elles ne peuvent pas en donner deux lectures differentes au meme
            # instant.
            valeurs.append(0)
        else:
            valeurs.append(None)
    return valeurs


def moyenne_par_creneau(series: list[list]) -> list:
    """Moyenne CRENEAU PAR CRENEAU de plusieurs journees alignees.

    Rend une SERIE de la meme longueur que les journees recues, et non un
    scalaire : c'est ce qui distingue une courbe de reference — qui suit la
    forme de l'activite au fil de la journee — d'une ligne horizontale, qui
    n'apprend rien sur cette forme.

        [[10, 15, 20], [12, 14, 22], [11, 16, 19]]  ->  [11.0, 15.0, 20.33...]

    Les `None` sont EXCLUS du calcul, jamais convertis en `0` : une occurrence
    dont le batch n'a rien dit n'est pas une occurrence a zero transaction, et
    la compter comme telle tirerait la moyenne vers le bas d'autant. Un creneau
    dont les huit occurrences sont absentes vaut donc `None` — l'absence de
    donnee reste une absence, elle ne devient pas un zero.

    Un `0` legitime, lui, participe pleinement a la moyenne : c'est une mesure.
    """
    if not series:
        return []
    longueur = max(len(s) for s in series)
    moyennes = []
    for index in range(longueur):
        connues = [
            s[index]
            for s in series
            if index < len(s) and s[index] is not None
        ]
        moyennes.append(sum(connues) / len(connues) if connues else None)
    return moyennes


def moyenne_disponibles(valeurs: list) -> float | None:
    """Moyenne des valeurs CONNUES, `None` si elles le sont toutes (D-043).

        [10, 20, 30, 40]        -> 25.0
        [10, None, 30, 40]      -> 26.666...   (moyenne des TROIS disponibles)
        [10, 0, 30, 40]         -> 20.0        (le zero est une MESURE)
        [None, None, None, None] -> None

    La regle est celle de D-043, deja en vigueur dans `src/models/baseline.py`
    (`.mean(skipna=True)`) : lorsqu'une occurrence manque, la moyenne porte sur
    les occurrences DISPONIBLES. Aucun seuil minimum n'est pose — exiger les
    quatre rendrait la valeur indefinie apres le moindre incident et
    avantagerait artificiellement la reference metier sur ces periodes, ce que
    D-043 refuse explicitement.

    Un `0` participe pleinement : c'est un comptage nul, pas une absence. Le
    contrat zero/`None` du trilemme est en amont — cette fonction ne fait que
    l'honorer, elle ne le decide pas.
    """
    connues = [v for v in valeurs if v is not None]
    return sum(connues) / len(connues) if connues else None


def construire_creneau(
    produit_id: int,
    date: dt.date | None = None,
    niveau: str | None = None,
    plage_horaire_id: int | None = None,
    semaines: int = SEMAINES_HISTORIQUE,
    fabrique_connexion=None,
) -> dict:
    """Reponse complete de `/api/creneau` : un creneau et son historique.

    Deux dimensions, independantes l'une de l'autre, choisissent le creneau :

        `date`               le JOUR observe. Par defaut celui du watermark.
        `plage_horaire_id`   le RANG du creneau dans la journee. Par defaut —
                             c'est-a-dire `None` — celui que le watermark
                             designe, via `slot_cible`.

    `plage_horaire_id = None` reproduit donc EXACTEMENT le comportement
    anterieur, jusqu'au SQL emis : la branche automatique appelle la meme
    fonction qu'avant sur les memes entrees. C'est la garantie de
    non-regression, et elle est structurelle plutot que declarative — il n'y a
    pas deux chemins de calcul, seulement deux origines pour la valeur de
    `slot`, apres quoi tout l'aval est commun.

    A la maille `jour`, `plage_horaire_id` est ignore : la journee est le
    creneau, son slot est `NULL` en base, et `valider_slot` rend `None`.
    """
    produit = resoudre_produit(produit_id, niveau)
    niveau_effectif = produit["niveau_agregation"]

    # UNE lecture du watermark, comme dans `construire_activite`. Sans lui,
    # aucun creneau ne peut etre designe : l'horloge n'en est pas un substitut,
    # et fabriquer une cible depuis `datetime.now()` ferait diverger le
    # dashboard du temps simule de la demonstration.
    marque = watermark_batch(fabrique_connexion=fabrique_connexion)
    if marque is None:
        raise CreneauIndisponible(
            f"le flux {flux_batch()!r} ne porte aucun watermark : aucun creneau "
            "cible ne peut etre designe sans borne de traitement connue"
        )

    # Le slot AUTOMATIQUE et la date du watermark sont calcules dans tous les
    # cas : meme lorsqu'un slot explicite est demande, c'est le watermark qui
    # fournit la date par defaut. Les deux dimensions restent independantes.
    slot_auto, date_watermark = slot_cible(marque, niveau_effectif)
    date_cible = date if date is not None else date_watermark

    # Une SEULE variable `slot` alimente tout l'aval — bornes, historique,
    # profil, prevision, reel, index de la journee. Elle a deux origines
    # possibles et aucune autre difference : rien en aval ne sait, ni n'a
    # besoin de savoir, laquelle des deux a servi.
    slot_demande = valider_slot(plage_horaire_id, niveau_effectif)
    slot = slot_auto if slot_demande is None else slot_demande

    debut, fin = bornes_slot(slot, date_cible, niveau_effectif)
    dispo = disponibilite(debut, fin, date_cible, niveau_effectif, marque)
    traitee = est_traitee(debut, fin, date_cible, niveau_effectif, marque)

    js = jour_semaine(date_cible)
    tj = type_jour(date_cible)

    # --- historique : le MEME creneau, 8 semaines en arriere ----------------
    #
    # DEUX profondeurs, et la distinction est le coeur de P9-11 :
    #
    #   `dates_calcul`  12 dates — les 8 AFFICHEES plus les 4 d'AMORCAGE que
    #                   reclame la MM4 de la plus ancienne d'entre elles.
    #                   Donnee de TRAVAIL : elle est lue, jamais rendue.
    #   `dates`         les 8 memes dates qu'avant, a l'octet pres.
    #
    # `dates` est une TRANCHE de `dates_calcul` et non un second appel :
    # `dates_historiques` reculant strictement par pas de 7 jours, les 8
    # dernieres des 12 SONT les 8 seules. L'egalite est structurelle, donc
    # invariante, la ou deux appels independants pourraient un jour diverger.
    #
    # C'est aussi ce qui protege la vue JOURNEE (P9-7), plus bas : elle
    # consomme `dates` — les 8 — et sa `moyenne_8_semaines` reste une moyenne
    # sur HUIT occurrences. Elargir `dates` a 12 en ferait silencieusement une
    # moyenne 12 semaines : une autre grandeur metier, sous le meme nom.
    dates_calcul = dates_historiques(date_cible, semaines + CYCLES_MOYENNE_MOBILE)
    dates = dates_calcul[-semaines:]

    lignes_historiques = lecture_dashboard.lire_reel_multi_dates(
        niveau_effectif, produit_id, slot, dates_calcul, fabrique_connexion
    )
    par_date = {_date_seule(l["date_plage"]): l for l in lignes_historiques}

    # Le trilemme s'applique aux DOUZE dates : les 4 d'amorcage alimentent la
    # MM4 des plus anciennes observations et doivent donc distinguer, elles
    # aussi, le comptage nul de l'ignorance. Les resoudre par un `0` par defaut
    # tirerait ces MM4 vers le bas d'autant.
    reel_par_date: dict = {}
    traitee_par_date: dict = {}
    for jour in dates_calcul:
        ligne = par_date.get(jour)
        # Meme trilemme qu'en P9-3c, applique creneau par creneau. Une date
        # historique est en principe traitee depuis longtemps, mais la regle
        # n'est pas relachee pour autant : le `0` reste conditionne au
        # WATERMARK, jamais au simple fait que la date soit passee.
        debut_h, fin_h = bornes_slot(slot, jour, niveau_effectif)
        traitee_h = est_traitee(debut_h, fin_h, jour, niveau_effectif, marque)
        if ligne is not None:
            valeur = int(ligne["nb_transactions"])
        elif traitee_h:
            valeur = 0
        else:
            valeur = None
        reel_par_date[jour] = valeur
        traitee_par_date[jour] = traitee_h

    historique = []
    for jour in dates:
        valeur = reel_par_date[jour]
        traitee_h = traitee_par_date[jour]
        # La MM4 de CETTE observation : les 4 occurrences hebdomadaires qui la
        # PRECEDENT, jamais elle-meme et jamais rien de posterieur. Le recul
        # strict par pas de 7 jours ferme la fuite par construction, comme pour
        # l'historique lui-meme.
        moyenne_mobile = moyenne_disponibles(
            [
                reel_par_date.get(jour - dt.timedelta(weeks=k))
                for k in range(CYCLES_MOYENNE_MOBILE, 0, -1)
            ]
        )
        historique.append(
            {
                "date": jour.isoformat(),
                # L'etiquette d'axe est la DATE de l'occurrence, au format
                # court `JJ/MM`, du plus ancien au plus recent. Elle remplace
                # le rang relatif `S-8`..`S-1`, qui obligeait le lecteur a
                # recompter les semaines pour savoir quel jour il regardait.
                #
                # Elle est derivee de `jour`, la MEME date que la cle `date`
                # ci-dessus et que celle qui a servi a lire la base : l'axe ne
                # peut pas designer un jour different de celui qui a ete lu.
                # La cle `date` garde son format ISO complet et ne bouge pas —
                # c'est elle qui reste la valeur exploitable, `label` n'etant
                # qu'un texte d'affichage.
                "label": jour.strftime("%d/%m"),
                "jour_semaine": jour_semaine(jour),
                "reel": valeur,
                # La MM4 voyage DANS l'entree de son observation, et non dans
                # une liste parallele : l'alignement avec `label` et `reel` est
                # alors une propriete de la structure, que le front ne peut pas
                # rompre par un decalage d'index.
                "moyenne_mobile_4s": moyenne_mobile,
                "traite_par_batch": traitee_h,
            }
        )

    # --- profil : LU, jamais recalcule --------------------------------------
    # `nb_transactions_moyen` de `monitoring_profils_produits` est deja la
    # moyenne 8 semaines du couple (jour_semaine, type_jour, slot). La
    # recalculer depuis `historique` creerait une SECONDE definition de la
    # moyenne, libre de diverger de celle du batch.
    # Demande pour TOUS les produits depuis P9-15, y compris les hors perimetre
    # ML : c'est precisement pour eux, qu'aucune prevision ne couvre, que la
    # valeur de secours compte le plus.
    profil = None
    profils = lecture_dashboard.lire_profils(
        niveau_effectif, produit_id, js, tj, fabrique_connexion
    )
    for ligne in profils:
        if _cle_slot(ligne["plage_horaire_id"]) == slot:
            profil = _profil_json(ligne)
            break

    # --- prevision : UNE seule, celle du creneau cible ----------------------
    previsions = lecture_dashboard.lire_previsions(
        niveau_effectif, produit_id, date_cible, fabrique_connexion
    )
    ligne_prev = None
    for ligne in previsions:
        if _cle_slot(ligne["plage_horaire_id"]) == slot:
            ligne_prev = ligne
            break

    if ligne_prev is None:
        prediction = {"value": None, "statut": None, "message": None}
    else:
        prediction = {
            "value": _nombre(ligne_prev["prediction"]),
            "statut": ligne_prev["statut"],
            "message": ligne_prev["message"],
        }

    # --- reel du creneau courant --------------------------------------------
    # Meme regle qu'en P9-3c, dans le meme ordre de priorite : un creneau futur
    # n'a pas de reel ; une ligne presente vaut sa valeur ; une absence vaut `0`
    # si et seulement si le batch a couvert la periode ENTIERE.
    lignes_jour = lecture_dashboard.lire_reel_multi_dates(
        niveau_effectif, produit_id, slot, [date_cible], fabrique_connexion
    )
    ligne_courante = lignes_jour[0] if lignes_jour else None

    # `reel_partiel` accompagne `reel_courant` des que la valeur servie est un
    # comptage EN COURS. Le front pourrait le deduire de `traite_par_batch`,
    # mais cette equivalence n'est vraie QUE lorsqu'une ligne existe : sur un
    # creneau sans ligne, `traite_par_batch` est faux sans qu'aucun comptage
    # partiel ne soit affiche. Rendre le drapeau explicite evite au JS de
    # refaire ce raisonnement metier, et de se tromper sur le cas sans ligne.
    reel_partiel = False

    if dispo == DISPO_FUTUR:
        # Au-dela du watermark. Le zero n'est servi que si le creneau n'a pas
        # encore COMMENCE dans le temps du scenario : la periode n'ayant pas eu
        # lieu, aucune transaction ne peut y avoir ete comptee, et c'est la
        # seule des quatre branches ou une valeur s'affirme sans rien lire —
        # `ligne_courante` n'est effectivement pas consultee, meme si une ligne
        # existe.
        #
        # Si le creneau est au contraire DEJA PASSE et que seul le batch est en
        # retard, la valeur reste `None` : la periode a eu lieu, son contenu est
        # inconnu, et un `0` l'affirmerait vide sans mesure.
        #
        # Aucune des branches suivantes n'est touchee : le creneau EN COURS
        # garde son comptage partiel, le creneau clos non traite garde son
        # `None`. « Pas encore observe parce que futur » vaut 0 ; « pas de
        # donnee pour une autre raison » reste absent.
        reel_courant = (
            0
            if est_futur_calendaire(debut, fin, date_cible, niveau_effectif, marque)
            else None
        )
    elif ligne_courante is not None and traitee:
        reel_courant = int(ligne_courante["nb_transactions"])
    elif ligne_courante is not None:
        # Ligne ECRITE mais periode non integralement traitee : comptage
        # PARTIEL. La valeur est servie — c'est la DERNIERE valeur disponible
        # pour ce creneau, et le besoin metier est de la voir des qu'elle
        # existe — mais jamais nue : `reel_partiel` dit qu'elle continuera de
        # monter jusqu'a la cloture. Sans ce drapeau, un comptage tronque
        # aurait l'apparence d'une mesure definitive.
        reel_courant = int(ligne_courante["nb_transactions"])
        reel_partiel = True
    elif traitee:
        # ABSENCE mesuree : le batch a couvert la periode entiere et n'a rien
        # compte. Inchange — le `0` reste conditionne au watermark, jamais au
        # simple fait qu'une ligne manque.
        reel_courant = 0
    elif (
        dispo == DISPO_EN_COURS
        and bornes_periode(debut, fin, date_cible, niveau_effectif)[0] < marque
    ):
        # Periode EN COURS dont le debut est STRICTEMENT depasse par le
        # watermark, sans ligne ecrite. `disponibilite` rend `en_cours` des
        # que `debut <= watermark`, ce qui inclut le watermark pose EXACTEMENT
        # sur la borne de debut : la periode lue vaut alors zero seconde, le
        # batch n'en a rien vu, et un `0` y serait une affirmation sans mesure.
        # D'ou l'inegalite STRICTE : il faut qu'une part reelle du creneau ait
        # ete parcourue pour que l'absence de ligne devienne informative.
        #
        # Les bornes passent par `bornes_periode` et non par `debut` brut : a
        # la maille `jour`, `bornes_slot` rend `(None, None)` — la journee n'a
        # pas de bornes STOCKEES — et seule cette reconstruction donne le
        # `[00:00, lendemain 00:00[` sur lequel `disponibilite` et
        # `est_traitee` raisonnent deja. Comparer `debut` directement ferait
        # echouer la regle a la maille jour (R3).
        #
        # Le batch a donc effectivement lu l'intervalle [debut, watermark] et
        # n'y a compte aucune transaction.
        #
        # C'est une MESURE partielle a zero, pas une ignorance — et c'est la
        # seule situation ou l'absence de ligne est informative. La table
        # etant sparse (le batch n'ecrit jamais de zero), un produit creux
        # n'avait ici aucun moyen d'exister : il affichait `null` la ou un
        # produit dense montrait deja son comptage partiel, au meme instant.
        #
        # Le drapeau `reel_partiel` reste leve : ce zero CONTINUERA de monter
        # si des transactions surviennent avant la cloture. Des qu'une ligne
        # est ecrite, la branche `ligne_courante is not None` ci-dessus reprend
        # la main et sert la valeur cumulative — la transition 0 -> valeur est
        # donc automatique, sans etat conserve nulle part.
        reel_courant = 0
        reel_partiel = True
    else:
        # Le batch n'a rien dit de cette periode, et elle n'est pas en cours :
        # periode ECOULEE que le batch n'a pas atteinte, ou date posterieure a
        # la journee du watermark. Absence d'information, pas absence de
        # transactions. Inchange — c'est le `null` que la regle metier
        # conserve explicitement.
        reel_courant = None

    # --- l'axe de la JOURNEE et ses quatre series (P9-7) --------------------
    # Jusqu'ici, tout ce qui precede porte sur UN creneau. Ce qui suit porte sur
    # la journee entiere, sur laquelle le creneau cible n'est qu'un index. Les
    # deux axes coexistent dans la meme reponse : les cles de P9-5 ne bougent
    # pas d'un octet, celles de P9-7 s'ajoutent a cote.
    slots = grille_slots(niveau_effectif)
    index_cible = slots.index(slot) if slot in slots else None

    grille = []
    for rang_slot in slots:
        debut_g, fin_g = bornes_slot(rang_slot, date_cible, niveau_effectif)
        grille.append(
            {
                "plage_horaire_id": rang_slot,
                "heure_debut": _iso(debut_g),
                "heure_fin": _iso(fin_g),
            }
        )

    # B. Les 8 journees historiques, en UNE lecture. Les memes dates que
    # `historique` ci-dessus — `dates` n'est pas recalculee, elle est reutilisee,
    # ce qui interdit aux deux vues de designer des jours differents.
    lignes_hist_journees = lecture_dashboard.lire_reel_journee_multi_dates(
        niveau_effectif, produit_id, dates, fabrique_connexion
    )
    par_date_journee: dict = {}
    for ligne in lignes_hist_journees:
        par_date_journee.setdefault(_date_seule(ligne["date_plage"]), []).append(ligne)

    historique_journee = []
    series_historiques = []
    for jour in dates:
        valeurs = serie_journee(
            par_date_journee.get(jour, []), jour, niveau_effectif, marque
        )
        series_historiques.append(valeurs)
        historique_journee.append(
            {
                "date": jour.isoformat(),
                # Meme etiquette `JJ/MM` que dans `historique` ci-dessus, et
                # construite depuis la MEME liste `dates` : les deux vues ne
                # peuvent pas dater differemment la meme occurrence.
                "label": jour.strftime("%d/%m"),
                "jour_semaine": jour_semaine(jour),
                "valeurs": valeurs,
            }
        )

    # C. La moyenne, creneau par creneau. Une SERIE, jamais un scalaire.
    moyenne_journee = moyenne_par_creneau(series_historiques)

    # A. Le reel du jour cible. Une lecture de plus, deja bornee sur la date.
    lignes_journee_cible = lecture_dashboard.lire_reel_journee_multi_dates(
        niveau_effectif, produit_id, [date_cible], fabrique_connexion
    )
    reel_journee = serie_journee(
        lignes_journee_cible, date_cible, niveau_effectif, marque
    )

    # D. La prediction, sur le MEME axe. Un tableau d'alignement, dont un seul
    # element est non nul — celui du creneau cible. Ce n'est pas une seconde
    # prediction : c'est la meme valeur scalaire, positionnee sur l'axe pour que
    # le front n'ait aucun index a calculer. Rien n'est recalcule ni interpole.
    prediction_journee = [None] * len(slots)
    if index_cible is not None:
        prediction_journee[index_cible] = prediction["value"]

    # La FENETRE de lecture (P9-8). Deux INDEX, pas des valeurs : les series
    # ci-dessus gardent la grille complete, `null` compris. Le front borne son
    # axe sur ces index ; il ne jette aucune donnee et n'en fabrique aucune.
    fenetre = fenetre_lecture(
        index_cible, len(slots), reel_journee, moyenne_journee
    )

    return {
        "produit": {
            "produit_id": int(produit_id),
            "libelle": produit["libelle"],
            "niveau_agregation": niveau_effectif,
            "statut_perimetre": produit["statut_perimetre"],
            "strategie_code": produit["strategie_code"],
        },
        "niveau_agregation": niveau_effectif,
        "date_plage": date_cible.isoformat(),
        "creneau": {
            "plage_horaire_id": slot,
            "heure_debut": _iso(debut),
            "heure_fin": _iso(fin),
            "statut": dispo,
            "traite_par_batch": traitee,
            "jour_semaine": js,
            "type_jour": tj,
        },
        "historique": historique,
        "profil": profil,
        "prediction": prediction,
        "reel_courant": reel_courant,
        "reel_partiel": reel_partiel,
        "grille": grille,
        "index_cible": index_cible,
        "fenetre": fenetre,
        "journee": {
            "reel_courant": reel_journee,
            "moyenne_8_semaines": moyenne_journee,
            "historique": historique_journee,
            "prediction": prediction_journee,
        },
        "batch": {
            "flux": flux_batch(),
            "watermark": marque.isoformat(),
        },
    }


# ---------------------------------------------------------------------------
# La FENETRE de lecture de l'axe (etape P9-8)
# ---------------------------------------------------------------------------
#
# P9-7 rend la journee ENTIERE : 96 points a la maille 15 min. Cet axe est
# correct comme transport de donnees, mais illisible comme restitution. A
# T = 08:05, le creneau courant est l'index 32 sur 96 : il occupe un
# quatre-vingt-seizieme de la largeur, et les 63 creneaux futurs — tous `null`
# par construction, puisqu'un creneau a venir n'a pas de reel — occupent 65 %
# de l'ecran sans porter aucune information.
#
# Cette section ne calcule donc AUCUNE valeur nouvelle. Elle rend deux INDEX
# sur la grille deja construite : ou commencer a lire, ou s'arreter. Les
# series, elles, ne sont ni tronquees ni modifiees — `journee` continue de
# porter la grille complete, `null` compris. Le front borne son axe, il ne
# jette pas de donnee : une fenetre est une decision d'AFFICHAGE, et la
# renverser (en coupant les series cote API) ferait perdre au dashboard
# l'information « ce creneau est absent » au profit de « ce creneau n'existe
# pas ».
#
# Pourquoi pas un simple « N avant / N apres »
# --------------------------------------------
# Une fenetre symetrique fixe est arbitraire : elle coupe le debut de journee
# quand l'activite commence tot, et laisse du vide quand elle commence tard.
# La borne de GAUCHE est donc ancree sur la DONNEE — le premier creneau ou
# l'activite demarre reellement — puis PLAFONNEE par un recul maximal. Les deux
# regles se corrigent l'une l'autre : sans la premiere, une journee qui demarre
# tard afficherait une matinee vide ; sans la seconde, un produit a activite
# nocturne faible mais non nulle ramenerait l'axe a 00:00 — cas reel observe en
# demonstration, ou la moyenne d'un produit valait 4,1 des minuit et rendait le
# cadrage inoperant.
#
# La borne de DROITE, elle, est le creneau cible plus une marge courte : le
# futur n'a rien a montrer, mais le masquer entierement retirerait au lecteur le
# fait que le creneau courant n'est pas le dernier de la journee.

#: Marge affichee APRES le creneau cible, en nombre de creneaux. Elle existe
#: pour que le creneau courant ne soit jamais colle au bord droit — il doit se
#: lire comme « en cours », pas comme « fin de journee ».
MARGE_APRES_CIBLE = 4

#: Recul MAXIMAL avant le creneau cible, en creneaux. A la maille 15 min, 20
#: creneaux = 5 heures : assez pour lire la matinee qui a precede le creneau
#: courant, pas assez pour ramener l'axe a minuit. Sans ce plafond, un produit
#: dont l'activite nocturne est faible mais NON NULLE — cas observe en
#: demonstration — ferait commencer la fenetre a 00:00 et l'etape entiere
#: n'aurait servi a rien.
LOOK_BACK = 20

#: Largeur MINIMALE de la fenetre, en creneaux. En tout debut de journee, la
#: borne gauche ancree sur la donnee et la borne droite peuvent se rejoindre :
#: sans plancher, l'axe se reduirait a deux ou trois points et le graphique
#: perdrait toute forme.
LARGEUR_MINIMALE = 12


def premier_index_actif(*series: list) -> int | None:
    """Index du premier creneau ou l'activite DEMARRE reellement.

    « Demarre » signifie : une valeur strictement positive. Ce critere n'est PAS
    le meme que « non-`None` », et la distinction est le coeur de cette
    fonction.

    Un creneau de nuit couvert par le batch vaut `0` — un zero MESURE, pas une
    absence, et le reste partout ailleurs dans ce module. Mais la nuit est
    precisement le moment ou il n'y a rien a voir : ancrer la fenetre sur le
    premier non-`None` la ramenerait a 00:00 des que le batch a couvert la nuit,
    c'est-a-dire toujours, et l'axe reprendrait les creneaux plats que la
    fenetre existe pour ecarter.

    Le zero n'est donc jamais REQUALIFIE en absence : il reste une mesure, il
    est simplement juge non informatif pour choisir une BORNE D'AFFICHAGE. Les
    series, elles, gardent leurs zeros intacts.

    Les series sont examinees DANS L'ORDRE RECU et la premiere qui porte une
    valeur positive decide : l'appelant passe le reel du jour en tete, parce
    que c'est lui le sujet de la vue. Se rabattre sur la moyenne historique
    seulement ensuite evite qu'un produit a activite nocturne faible mais non
    nulle — cas reel observe en demonstration, ou la moyenne vaut 4,1 des
    00:00 — ne ramene la fenetre a la journee entiere.

    Rend `None` si aucune serie ne porte de valeur positive : l'appelant retombe
    alors sur le repli par defaut plutot que sur une fenetre vide.
    """
    for serie in series:
        for index, valeur in enumerate(serie):
            if valeur is not None and valeur > 0:
                return index
    return None


def fenetre_lecture(
    index_cible: int | None,
    cardinal: int,
    *series: list,
) -> dict:
    """Bornes `[debut, fin]` INCLUSIVES de l'axe a afficher.

    Les deux bornes sont des index sur la grille rendue par `construire_creneau`,
    et rien d'autre : aucune valeur n'est lue, aucune serie n'est modifiee. Le
    front s'en sert pour borner son echelle X.

    La borne gauche est le premier creneau informatif de la journee — celui ou
    l'activite est effectivement connue — plafonnee de sorte que le creneau
    cible reste visible. La borne droite est la cible plus `MARGE_APRES_CIBLE`,
    bornee par la grille. Si la largeur obtenue tombe sous `LARGEUR_MINIMALE`,
    la fenetre est elargie vers la GAUCHE en priorite : le passe porte du reel,
    le futur ne porte que des `null`.

    A la maille `jour`, la grille n'a qu'un point : la fenetre est ce point.
    """
    if cardinal <= 0:
        return {"debut": 0, "fin": 0, "cardinal": cardinal}
    if index_cible is None or cardinal == 1:
        return {"debut": 0, "fin": cardinal - 1, "cardinal": cardinal}

    fin = min(index_cible + MARGE_APRES_CIBLE, cardinal - 1)

    # Borne gauche : le debut d'activite, mais jamais plus loin que le
    # LOOK-BACK. Le premier terme cadre les journees qui demarrent tard (on ne
    # montre pas une matinee vide) ; le second borne celles qui demarrent tot ou
    # qui ont une activite nocturne residuelle (on ne remonte pas a 00:00 pour
    # un creneau de 12:45). Le maximum des deux applique la contrainte la plus
    # serree des deux, quelle qu'elle soit.
    premier = premier_index_actif(*series)
    plancher = max(0, index_cible - LOOK_BACK)
    debut = plancher if premier is None else max(min(premier, index_cible), plancher)

    # Plancher de largeur, comble a gauche d'abord puis a droite : le passe
    # porte du reel, le futur ne porte que des `null`.
    if fin - debut + 1 < LARGEUR_MINIMALE:
        debut = max(0, fin - LARGEUR_MINIMALE + 1)
    if fin - debut + 1 < LARGEUR_MINIMALE:
        fin = min(cardinal - 1, debut + LARGEUR_MINIMALE - 1)

    return {"debut": debut, "fin": fin, "cardinal": cardinal}
