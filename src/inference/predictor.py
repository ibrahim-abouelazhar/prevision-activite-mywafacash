"""Interface publique du moteur d'inference — routage et artefacts (etape P3).

Aucune prevision n'est encore produite dans ce module : aucune feature n'est
construite, aucune regle de Classe 2 n'est appliquee, et `predict` n'est pas
branche sur le flux normal. P1 avait fixe la FORME de l'appel ; P2 y a ajoute
la resolution du routage :

    « pour ce produit, quelle strategie dois-je utiliser ? »

P3 y ajoute la DISPONIBILITE des deux artefacts LightGBM :

    « et si cette strategie est un modele, quel artefact la sert, est-il
      bien celui que le registre attend, et l'ai-je deja charge ? »

Le chargement est confie a :mod:`src.inference.modeles`, qui valide chaque
artefact contre ses metadonnees et contre le registre. Ce module n'en retient
que la politique d'usage : PARESSEUX (un predicteur qui ne sert que des regles
gelees ne lit aucun fichier) et MEMORISE (deux artefacts par instance, jamais
relus).

P5-G BRANCHE ENFIN LE SCORING. `predire` sur un produit ML enchaine desormais
la preparation de l'historique (P5-D), la construction du vecteur de features
(P5-C) et l'appel a ``Booster.predict``, et rend un ``ResultatPrevision`` de
statut ``ok``. Ce module reste une couche d'ORCHESTRATION : il ne construit
aucune feature, ne range aucune colonne et ne connait ni les 47 ni les 43 noms
du contrat — tout cela appartient a `features_inference` et a `ModeleCharge`.
Le perimetre de P5-G est le scoring UNITAIRE : `predire_lot` reste la boucle
naive de P2, la lecture BD, l'API et la table de previsions restent a P6/P7.

Les deux reponses viennent du registre `config/routage_produits.yaml` et de
lui seul. Ce module ne connait aucun nom de produit en dur, n'en devine aucun,
n'en reclasse aucun, et ne redeclare pas quel fichier sert quelle strategie :
cette table appartient a :data:`~src.models.routage.MODELES_ATTENDUS`.

Repartition prevue des etapes :

* P2  resolution du routage + squelette de dispatch par strategie ;
* P3  chargement et validation des deux artefacts LightGBM ;
* P4  regles gelees de Classe 2 (`regle_paie`, `mm7`, `mm56`) ;
* P5  alimentation en features depuis `src.features` (P5-A a P5-F) et
      branchement du scoring LightGBM unitaire (P5-G) ;
* P6  batch sur les 46 produits et ecriture de la table de previsions ;
* P7  exposition API / tableau de bord.

Le contrat d'erreur est celui de :mod:`src.inference.exceptions` : un etat
metier prevu ressort en statut, un incident technique se leve. En particulier,
un produit hors perimetre ne recoit jamais ``prediction=0.0``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from src.config_loader import load_config
from src.inference.contrat_donnees import COLONNE_INSTANT, COLONNE_PRODUIT
from src.inference.exceptions import (
    DonneesInvalides,
    ErreurPrediction,
    FeaturesInvalides,
    HistoriqueInsuffisant,
    PredictionError,
)
from src.inference.features_inference import (
    RapportFeatures,
    construire_features,
)
from src.inference.modeles import ModeleCharge, charger_modele
from src.inference.preparation import (
    RapportPreparation,
    exiger_historique_servable,
    preparer_historique,
)
from src.inference.regles import REGLES, regle_pour, serie_journaliere
from src.inference.types import DemandePrevision, ResultatPrevision
from src.models.routage import EntreeRoutage, ProduitInconnu, charger_registre, router

logger = logging.getLogger(__name__)

#: Anteriorite minimale exigee avant de servir une prevision ML, en jours.
#: Valeur de reference du pipeline de FEATURES (lags et fenetres glissantes
#: courtes) ; elle sera confrontee aux besoins reels des deux modeles en P5.
#:
#: .. warning::
#:
#:    Elle ne s'applique **pas** aux trois regles de Classe 2. Chacune porte
#:    son propre besoin, derive de sa formule et non d'une valeur ronde, dans
#:    :data:`src.inference.regles.HISTORIQUE_MINIMUM` : 93 jours pour
#:    `regle_paie` (3 evenements de paie), 7 pour `mm7`, 56 pour `mm56`.
#:    Imposer 28 aux trois aurait a la fois bloque `mm7` sans raison et laisse
#:    passer `mm56` sur un historique deux fois trop court.
HISTORIQUE_MINIMUM_JOURS = 28

#: Nom de la branche d'execution associee a chaque strategie du registre. La
#: table ne dit PAS comment prevoir — elle dit seulement qui devra le faire.
#: Elle est indexee sur les memes codes que
#: :data:`~src.models.routage.STRATEGIES_AUTORISEES` et le test de couverture
#: verifie qu'aucun code n'y manque : ajouter une strategie au registre sans
#: lui donner de branche echouera bruyamment, plutot que silencieusement.
BRANCHES_PAR_STRATEGIE = {
    "lgbm_15min": "modele_15min",
    "lgbm_heure": "modele_heure",
    "regle_paie": "regle_paie",
    "mm7": "regle_mm7",
    "mm56": "regle_mm56",
    "aucune": "hors_perimetre",
}

#: Branche des produits que le registre a decide de ne pas servir. Elle ne
#: mene a aucun calcul : elle produit un resultat ``prediction=None``.
BRANCHE_HORS_PERIMETRE = "hors_perimetre"


def date_visee(demande: DemandePrevision) -> pd.Timestamp:
    """Jour effectivement prevu par une demande a la maille ``jour``.

    SEMANTIQUE DE LA MAILLE JOUR — le contrat P1 suffit, sans modification
    ------------------------------------------------------------------------
    ``DemandePrevision`` porte ``instant`` (debut du creneau a prevoir) et
    ``horizon`` (nombre de creneaux d'avance, *a la maille du produit*). Les
    deux champs se lisent naturellement au grain jour, en gardant leur sens :

        instant  = minuit du jour d'ORIGINE de la prevision, c'est-a-dire le
                   debut du premier « creneau » de la maille ;
        horizon  = nombre de JOURS d'avance, 1 = le lendemain ;
        jour vise = instant + horizon jours.

    C'est exactement la lecture faite aux mailles 15 min et heure — « creneau »
    y designe 15 minutes ou une heure, ici une journee — et elle repond bien a
    « je veux la prevision du jour J » : on la demande avec
    ``instant = J - horizon``. Le contrat n'a donc PAS besoin d'evoluer, et
    ``maille`` reste au registre plutot que dans la demande, conformement a P1.

    La contrainte propre au grain jour est que ``instant`` doit tomber a
    minuit : un ``instant`` a 10:15 designerait un creneau de 15 minutes, dont
    ces trois regles ne savent rien. On refuse plutot que d'arrondir en
    silence — arrondir ferait servir une prevision journaliere sous une
    identite intra-journaliere.

    Raises
    ------
    DonneesInvalides
        ``instant`` ne tombe pas a minuit.
    """
    if demande.instant != demande.instant.normalize():
        raise DonneesInvalides(
            f"maille 'jour' : l'instant {demande.instant} porte une heure non "
            f"nulle. Une demande journaliere se date a minuit ; un creneau "
            f"intra-journalier n'a pas de sens pour une regle de Classe 2."
        )
    return demande.instant + pd.Timedelta(days=demande.horizon)


class Predicteur:
    """Point d'entree unique de l'inference multi-produits.

    L'objet est construit une fois (il portera, des P3, le registre resolu et
    les modeles charges) puis interroge autant de fois que necessaire. Cette
    forme est choisie contre une simple fonction parce que le chargement des
    deux modeles LightGBM ne doit pas etre refait a chaque creneau du batch.

    Parameters
    ----------
    entrees : dict[str, EntreeRoutage] | None
        Registre de routage deja charge. ``None`` demande un chargement depuis
        `config/routage_produits.yaml` au moment ou il servira (P2). Le
        parametre existe pour que les tests puissent injecter un registre.
    """

    def __init__(
        self,
        entrees: dict[str, EntreeRoutage] | None = None,
        historique: pd.DataFrame | None = None,
        feries: set[pd.Timestamp] | None = None,
        tables_agregees: dict[str, pd.DataFrame] | None = None,
        config: dict | None = None,
        referentiel_calendaire: pd.DataFrame | None = None,
        anomalies: pd.DataFrame | None = None,
    ) -> None:
        self._entrees = entrees
        #: Tables agregees du contrat P5-A, indexees par MAILLE (`15min`,
        #: `heure`). Meme politique d'injection que `historique` pour la
        #: Classe 2, et pour la meme raison : brancher la source de donnees
        #: (base, fichier) est le sujet de P6. P5-G se contente de SCORER ce
        #: qu'on lui donne. Un predicteur qui ne sert que des regles gelees ou
        #: des produits hors perimetre n'a pas a en fournir.
        self._tables = dict(tables_agregees or {})
        #: Configuration du projet (`config/config.yaml`). Seules
        #: `features.lags_slots` et `features.rolling_windows` sont lues, par
        #: `construire_features` — jamais par ce module. Chargement PARESSEUX.
        self._config = config
        #: Referentiel calendaire deja charge. `None` laisse P5-C le charger.
        #: L'injecter evite de relire les CSV a chaque creneau d'un batch.
        self._referentiel = referentiel_calendaire
        #: Referentiel d'anomalies (P5-C2) transmis tel quel a P5-D.
        self._anomalies = anomalies
        #: Grilles preparees (P5-D), memorisees par maille : la preparation
        #: d'une table entiere ne doit pas etre refaite a chaque produit.
        #: Grille masquee ET son rapport de preparation. Le rapport est memorise
        #: AVEC la grille parce qu'il porte la fraicheur et la profondeur
        #: observable : le jeter reviendrait a se priver du seul constat qui
        #: permet de refuser un historique en retard (audit P6, bloquant n.1).
        #: La cle porte AUSSI la couverture : deux preparations de meme maille
        #: et de meme instant mais de couvertures differentes ne produisent pas
        #: la meme grille (l'une densifie le bord droit, l'autre non). Les
        #: confondre servirait un historique fabrique sous une borne qui n'est
        #: plus celle du batch.
        self._grilles: dict[
            tuple[str, pd.Timestamp | None, pd.Timestamp | None],
            tuple[pd.DataFrame, RapportPreparation],
        ] = {}
        #: Couverture PROUVEE par le batch, par maille. Posee par l'appelant
        #: (l'ordonnanceur, en meme temps que `_tables`) et transmise telle
        #: quelle a `preparer_historique`. Une maille absente vaut `None` :
        #: couverture inconnue, donc aucune densification — le comportement
        #: anterieur. Ce module ne lit aucun watermark et n'en deduit aucun.
        self._couverture: dict[str, pd.Timestamp | None] = {}
        #: Historique journalier (produit, date, nb_transactions) servant les
        #: trois regles de Classe 2. Il est INJECTE et non lu par le
        #: predicteur : brancher la source de donnees est le sujet de P5, et
        #: un predicteur qui ne sert que des produits ML ou hors perimetre ne
        #: doit rien exiger. Son absence ne casse que les regles, au moment ou
        #: elles sont appelees.
        self._historique = historique
        #: Referentiel des feries chomes, requis par `regle_paie` seule.
        self._feries = feries
        #: Series journalieres deja extraites de l'historique, par produit.
        #: Meme motivation que le cache de modeles : le batch de P6 ne doit pas
        #: refaire une reindexation calendaire complete a chaque creneau.
        self._series: dict[str, pd.Series] = {}
        #: Cache des artefacts ML, indexe par code de strategie. Un artefact
        #: absent de ce dictionnaire n'a jamais ete lu ; il y entre au premier
        #: besoin et n'en sort plus. C'est la propriete qui rend le batch de P6
        #: tenable : 46 produits x N creneaux ne relisent pas 2 fichiers de
        #: plusieurs mega-octets a chaque ligne.
        self._modeles: dict[str, ModeleCharge] = {}

    # ------------------------------------------------------------------
    # Modeles (etape P3)
    # ------------------------------------------------------------------

    def modele_pour(self, strategie_code: str) -> ModeleCharge:
        """Artefact LightGBM d'une strategie ML, charge au plus une fois.

        Le chargement est PARESSEUX et non fait au constructeur : un predicteur
        qui ne sert que des produits de Classe 2 ou hors perimetre ne doit
        toucher aucun artefact. Il est aussi MEMORISE : le deuxieme appel rend
        le meme objet, identite comprise.

        Parameters
        ----------
        strategie_code : str
            Code du registre. Seules les strategies ML en ont un ; demander
            l'artefact d'une regle gelee leve :class:`ArtefactInvalide`, parce
            que c'est une erreur d'appel et non un cas metier.

        Returns
        -------
        ModeleCharge

        Raises
        ------
        ArtefactInvalide
            Artefact absent, illisible, ou en contradiction avec ses
            metadonnees ou avec le registre.
        """
        if strategie_code not in self._modeles:
            self._modeles[strategie_code] = charger_modele(
                strategie_code, entrees=self._registre()
            )
        return self._modeles[strategie_code]

    def modele_du_produit(self, produit: str) -> ModeleCharge | None:
        """Artefact qui servira ce produit, ou ``None`` s'il n'en faut aucun.

        ``None`` n'est pas un echec : les trois regles gelees de Classe 2 et
        les 25 produits hors perimetre n'ont pas de modele ML, et l'appel ne
        doit alors declencher AUCUNE lecture de fichier.

        Raises
        ------
        ProduitInconnu
            Produit absent du registre.
        """
        entree = self.strategie_de(produit)
        if not entree.est_ml:
            return None
        return self.modele_pour(entree.strategie_code)

    def modeles_charges(self) -> dict[str, ModeleCharge]:
        """Vue des artefacts effectivement lus par cette instance.

        Sert a l'observation (tests de chargement unique, journal du batch) :
        elle ne provoque aucun chargement.
        """
        return dict(self._modeles)

    def precharger_modeles(self) -> dict[str, ModeleCharge]:
        """Charge et valide les deux artefacts ML d'un coup.

        Utile en tete de batch (P6) pour que l'echec d'un artefact se produise
        avant la premiere ligne ecrite, plutot qu'au milieu du traitement. Le
        perimetre est DERIVE du registre : seules les strategies ML
        effectivement utilisees par au moins un produit sont chargees.
        """
        for entree in self._registre().values():
            if entree.est_ml:
                self.modele_pour(entree.strategie_code)
        return self.modeles_charges()

    # ------------------------------------------------------------------
    # Interface publique
    # ------------------------------------------------------------------

    @staticmethod
    def _refuser_features_fournies(features: object, methode: str) -> None:
        """Ferme le chemin `features=` (audit P7, defaut P7-1).

        Le parametre est CONSERVE dans la signature pour que l appel existant
        echoue franchement au lieu de partir en `TypeError` illisible, mais son
        usage est INTERDIT. Motif, tel que l audit l a demontre :

        * `predire_lot` ne decoupait pas la table par produit : elle passait
          l objet entier a chaque demande. Une table d une ligne servait donc
          le MEME vecteur a tous les produits ML du lot, en statut ``ok`` —
          `retrait` recevait la prevision de `versement propre`, soit −88 %,
          sans warning. Seul cas connu ou le systeme rendait un nombre faux et
          credible ;
        * ce chemin court-circuitait en outre la preparation, le masque
          d anomalies, la fraicheur, la profondeur observable et l anti-fuite —
          tous les garde-fous acquis en P5/P6.

        Le refus est une EXCEPTION et non un statut, volontairement : un statut
        decrirait un etat metier prevu, alors qu il s agit d un appel a une voie
        fermee. `NotImplementedError` n herite pas de `PredictionError` : elle
        traverse donc le `except` du lot et ne peut en aucun cas se transformer
        en resultat ``ok``.

        Reouvrir ce chemin suppose de le decouper par (produit, instant) ET de
        lui faire traverser les memes garde-fous que `features=None` ; ce n est
        pas le perimetre de la correction P7-1.
        """
        if features is not None:
            raise NotImplementedError(
                f"{methode}(features=...) est un chemin FERME (audit P7, "
                f"defaut P7-1) : il n etait pas decoupe par produit et "
                f"contournait masque d anomalies, fraicheur, profondeur et "
                f"anti-fuite. Appelez {methode} sans `features` : le "
                f"predicteur construit lui-meme le vecteur depuis "
                f"`tables_agregees`."
            )

    def predire(
        self,
        demande: DemandePrevision,
        features: pd.DataFrame | pd.Series | None = None,
    ) -> ResultatPrevision:
        """Rend la prevision d'un produit pour un creneau, ou dit pourquoi non.

        Depuis P5-G, un produit ML est servi de bout en bout : le predicteur
        prepare lui-meme l'historique injecte (`tables_agregees=`), construit
        le vecteur de features et appelle LightGBM. C'est desormais la SEULE
        voie : le parametre `features` est un chemin FERME depuis la correction
        P7-1 (voir :meth:`_refuser_features_fournies`). Il n'est conserve dans
        la signature que pour qu'un appelant existant echoue explicitement.

        Parameters
        ----------
        demande : DemandePrevision
            Identite de la prevision demandee. La strategie n'y figure pas :
            elle est resolue ici depuis le registre de routage.
        features : None
            INTERDIT. Doit rester ``None``. Toute autre valeur leve
            ``NotImplementedError`` sans produire la moindre prevision.

        Returns
        -------
        ResultatPrevision
            Statut ``ok`` et valeur numerique si le produit est servi ; sinon
            ``prediction=None``, un statut explicite et un message. Une valeur
            ``0.0`` signifie une activite prevue nulle, jamais une absence de
            prevision.

        Raises
        ------
        ProduitInconnu
            Produit absent du registre de routage. C'est un rejet : le
            referentiel amont a derive, et l'absorber en statut le masquerait.
        ErreurPrediction
            Incident technique du modele ou de la regle. Jamais convertie en
            prevision de remplacement.
        NotImplementedError
            ``features`` non ``None`` : chemin ferme par la correction P7-1.

        Notes
        -----
        Les cas « historique insuffisant », « donnees invalides » et
        « features invalides » ressortent ici en STATUT et non en exception :
        ils sont attendus en exploitation et le batch doit pouvoir les
        traverser. Les exceptions correspondantes existent dans
        :mod:`src.inference.exceptions` pour les appelants qui veulent un
        echec franc ; leur usage sera arrete en P2.
        """
        self._refuser_features_fournies(features, "predire")
        entree = self.strategie_de(demande.produit)
        return self._servir(demande, entree, None)

    def predire_lot(
        self,
        demandes: Iterable[DemandePrevision],
        features: pd.DataFrame | None = None,
    ) -> list[ResultatPrevision]:
        """Version vectorisee de :meth:`predire`, pour le batch des 46 produits.

        Renvoie un resultat par demande, dans l'ordre d'entree, y compris pour
        les produits hors perimetre : le lot est complet et auditable, il ne
        filtre rien silencieusement.

        Parameters
        ----------
        demandes : Iterable[DemandePrevision]
            Demandes a servir. Les produits inconnus font ici exception a la
            regle de :meth:`predire` : le batch ne peut pas s'interrompre sur
            un produit, ils ressortent donc en statut ``produit_inconnu``.
        features : None
            INTERDIT. Doit rester ``None``. Cette table n'etait PAS decoupee
            par produit : une table d'une ligne servait le meme vecteur a tous
            les produits ML du lot, en statut ``ok`` (defaut P7-1). Le chemin
            est ferme ; toute valeur non ``None`` leve ``NotImplementedError``.

        Returns
        -------
        list[ResultatPrevision]
            Meme longueur et meme ordre que ``demandes``.

        Raises
        ------
        ErreurPrediction
            Incident technique. Seul motif d'interruption d'un lot.
        NotImplementedError
            ``features`` non ``None`` : chemin ferme par la correction P7-1.
            Levee AVANT toute demande, donc aucun resultat partiel.
        """
        self._refuser_features_fournies(features, "predire_lot")
        resultats: list[ResultatPrevision] = []
        for demande in demandes:
            try:
                entree = self.strategie_de(demande.produit)
            except ProduitInconnu:
                # Seule divergence assumee avec `predire` : un lot ne s'arrete
                # pas sur un produit. Le rejet devient un resultat, visible et
                # comptabilisable, jamais un silence.
                resultats.append(
                    ResultatPrevision(
                        produit=demande.produit,
                        instant=demande.instant,
                        prediction=None,
                        strategie_code=None,
                        maille=None,
                        statut="produit_inconnu",
                        message=(
                            f"produit absent du registre de routage : "
                            f"{demande.produit!r}"
                        ),
                    )
                )
                continue
            resultats.append(self._servir(demande, entree, None))
        return resultats

    def strategie_de(self, produit: str) -> EntreeRoutage:
        """Renvoie la decision de routage d'un produit, sans rien prevoir.

        Expose pour le tableau de bord et les tests de couverture du perimetre.
        Delegue au registre : ce module ne redecide jamais d'un routage.

        Raises
        ------
        ProduitInconnu
            Produit absent du registre.
        """
        return router(produit, self._registre())

    def branche_de(self, produit: str) -> str:
        """Nom de la branche d'execution qui servira ce produit.

        Ne l'execute pas : P2 identifie, P3 et P4 calculent. Rendre ce nom
        observable permet de tester le dispatch sans charger le moindre modele.

        Raises
        ------
        ProduitInconnu
            Produit absent du registre.
        """
        entree = self.strategie_de(produit)
        return BRANCHES_PAR_STRATEGIE[entree.strategie_code]

    # ------------------------------------------------------------------
    # Interne
    # ------------------------------------------------------------------

    def _registre(self) -> dict[str, EntreeRoutage]:
        """Registre resolu, charge au plus une fois par predicteur.

        Le chargement est differe : construire un `Predicteur` ne doit pas lire
        le disque, pour que les tests de contrat restent purs.
        """
        if self._entrees is None:
            self._entrees = charger_registre()
        return self._entrees

    def _servir(
        self,
        demande: DemandePrevision,
        entree: EntreeRoutage,
        features: pd.DataFrame | pd.Series | None,
    ) -> ResultatPrevision:
        """Oriente une demande deja routee vers sa branche.

        Les trois branches sont examinees dans un ordre qui n'est pas
        indifferent :

        1. HORS PERIMETRE d'abord. Le registre a decide qu'on ne sert pas ce
           produit ; il conclut par ``prediction=None``, ce qui n'est pas la
           meme chose que prevoir zero. Aucune donnee n'est lue, aucun artefact
           n'est charge ;
        2. REGLES GELEES de Classe 2 (P4), reconnues par appartenance a
           :data:`~src.inference.regles.REGLES` ;
        3. MODELES ML (P5-G), reconnus par :attr:`EntreeRoutage.est_ml`,
           c'est-a-dire par la table `MODELES_ATTENDUS` du registre — jamais
           par un nom de produit ni par une maille.

        Les trois conditions sont mutuellement exclusives par construction du
        registre. La derniere clause n'est donc pas un cas nominal mais un
        garde-fou : elle se declenche si une strategie est ajoutee au YAML sans
        recevoir ni regle ni artefact, et elle leve plutot que de laisser la
        demande retomber sur ``None``.
        """
        branche = BRANCHES_PAR_STRATEGIE[entree.strategie_code]

        if branche == BRANCHE_HORS_PERIMETRE:
            return ResultatPrevision(
                produit=demande.produit,
                instant=demande.instant,
                prediction=None,
                strategie_code=entree.strategie_code,
                maille=entree.maille,
                statut="hors_perimetre",
                message=(
                    f"produit hors perimetre (classe {entree.classe}) : "
                    f"{entree.commentaire_routage}"
                ),
            )

        if entree.strategie_code in REGLES:
            return self._servir_regle(demande, entree)

        if entree.est_ml:
            return self._servir_modele(demande, entree, features)

        raise ErreurPrediction(
            f"{demande.produit!r} est route vers la strategie "
            f"{entree.strategie_code!r} (branche {branche!r}), qui n'a ni "
            f"regle gelee ni artefact ML. Le registre et les branches "
            f"d'execution ont diverge."
        )

    # ------------------------------------------------------------------
    # Scoring LightGBM (etape P5-G)
    # ------------------------------------------------------------------

    def config(self) -> dict:
        """Configuration du projet, chargee au plus une fois.

        Chargement PARESSEUX, meme motif que le registre et les artefacts : un
        predicteur qui ne sert que des regles gelees ne lit pas le YAML.
        """
        if self._config is None:
            self._config = load_config("config/config.yaml")
        return self._config

    def table_agregee(self, maille: str) -> pd.DataFrame:
        """Table agregee injectee pour une maille, ou refus explicite.

        Raises
        ------
        DonneesInvalides
            Aucune table injectee pour cette maille. Ce module ne lit AUCUNE
            source de donnees : la lecture BD est le sujet de P6.
        """
        table = self._tables.get(maille)
        if table is None:
            raise DonneesInvalides(
                f"aucune table agregee injectee pour la maille {maille!r}. "
                f"Une strategie ML exige un historique ; construire le "
                f"Predicteur avec `tables_agregees=...`. Le predicteur ne lit "
                f"aucune source de donnees lui-meme."
            )
        return table

    def grille_preparee(
        self, maille: str, instant_prevu: pd.Timestamp
    ) -> pd.DataFrame:
        """Grille masquee et controlee (P5-D), memorisee par (maille, instant).

        La memorisation porte sur le COUPLE : `preparer_historique` tronque et
        controle la fraicheur PAR RAPPORT a l'instant prevu, donc une grille
        preparee pour un creneau ne vaut pas pour un autre. Elle sert le cas du
        batch de P6, ou les produits d'une meme maille partagent le creneau
        cible, donc la meme preparation.
        """
        return self._preparation(maille, instant_prevu)[0]

    def rapport_prepare(
        self, maille: str, instant_prevu: pd.Timestamp
    ) -> RapportPreparation:
        """Constat de P5-D associe a la grille, memorise avec elle.

        C'est ce rapport qui porte `retard_creneaux` et la profondeur
        OBSERVABLE. Il est expose parce qu'un appelant (batch de P6, audit) doit
        pouvoir lire l'etat de l'historique sans refaire la preparation.
        """
        return self._preparation(maille, instant_prevu)[1]

    def _preparation(
        self, maille: str, instant_prevu: pd.Timestamp
    ) -> tuple[pd.DataFrame, RapportPreparation]:
        couverture = self._couverture.get(maille)
        cle = (maille, instant_prevu, couverture)
        if cle not in self._grilles:
            self._grilles[cle] = preparer_historique(
                self.table_agregee(maille),
                maille,
                instant_prevu=instant_prevu,
                anomalies=self._anomalies,
                couverture=couverture,
            )
        return self._grilles[cle]

    def _servir_modele(
        self,
        demande: DemandePrevision,
        entree: EntreeRoutage,
        features: pd.DataFrame | pd.Series | None = None,
    ) -> ResultatPrevision:
        """Score un produit ML : preparation -> features -> LightGBM.

        Le predicteur ORCHESTRE, il ne calcule rien. Aucune formule de feature,
        aucune liste de features, aucune liste de produits ne figure ici :

            routage          `router` (P2) a deja donne strategie et maille ;
            modele           `modele_pour` (P3), charge une fois, valide ;
            historique       `preparer_historique` (P5-D) ;
            features         `construire_features` (P5-C), qui aligne lui-meme
                             le vecteur sur `modele.features` et gele les
                             modalites categorielles sur l ARTEFACT ;
            scoring          `booster.predict` sur ce vecteur, tel quel.

        Les etats PREVUS (historique court, grille non conforme, vecteur non
        conforme) ressortent en STATUT, comme pour les regles de Classe 2 : le
        batch de P6 doit pouvoir les traverser. Aucun ne devient une valeur.

        Parameters
        ----------
        features : None
            Vestige du chemin ferme par P7-1. Les deux entrees publiques
            refusent desormais toute valeur non ``None`` et transmettent
            ``None`` en dur ; l ancien raccourci n est donc plus atteignable.
            Le garde-fou ci-dessous le verifie plutot que de le supposer :
            une reintroduction par un appelant interne echouerait bruyamment
            au lieu de rouvrir le contournement des garde-fous P5/P6.
        """
        if features is not None:
            raise ErreurPrediction(
                "_servir_modele a recu un vecteur de features alors que le "
                "chemin `features=` est ferme (P7-1). Les entrees publiques "
                "transmettent `None` en dur : cet etat signale un appelant "
                "interne qui court-circuite le refus."
            )

        maille = entree.maille
        if maille not in ("15min", "heure"):
            raise ErreurPrediction(
                f"{demande.produit!r} : strategie ML {entree.strategie_code!r} "
                f"associee a la maille {maille!r}, qu aucun artefact ne sert."
            )

        # Un artefact douteux n est PAS un cas metier : `ArtefactInvalide` se
        # propage et ne devient jamais un statut que le batch traverserait en
        # haussant les epaules.
        modele = self.modele_pour(entree.strategie_code)

        instant = demande.instant
        rapport: RapportFeatures | None = None

        try:
            grille, prepare = self._preparation(maille, instant)
            self._verifier_anti_fuite(grille, demande.produit, instant)
            # Fraicheur et profondeur OBSERVABLE, avant toute feature et
            # avant tout appel a LightGBM. `exiger_historique_servable` leve
            # `DonneesInvalides` (retard > 0, ou fuite : retard < 0) ou
            # `HistoriqueInsuffisant` (< 28 jours observables) ; les deux
            # sont rattrapees ci-dessous et deviennent des refus motives.
            # Sans cet appel, un historique en retard produisait une
            # prevision de statut « ok » (audit P6, bloquant n.1).
            exiger_historique_servable(prepare, demande.produit)
            vecteur, rapport = construire_features(
                grille,
                demande.produit,
                instant,
                maille,
                modele,
                self.config(),
                referentiel=self._referentiel,
            )
        except HistoriqueInsuffisant as erreur:
            return self._refus(demande, entree, "historique_insuffisant", str(erreur))
        except FeaturesInvalides as erreur:
            return self._refus(demande, entree, "features_invalides", str(erreur))
        except DonneesInvalides as erreur:
            return self._refus(demande, entree, "donnees_invalides", str(erreur))

        valeur = self._scorer(demande, entree, modele, vecteur)
        return ResultatPrevision(
            produit=demande.produit,
            instant=instant,
            prediction=valeur,
            strategie_code=entree.strategie_code,
            maille=maille,
            statut="ok",
            message=self._message_ml(rapport),
        )

    @staticmethod
    def _verifier_anti_fuite(
        grille: pd.DataFrame, produit: str, instant: pd.Timestamp
    ) -> None:
        """Refuse toute grille contenant une observation a `t` ou au-dela.

        Ce controle FAIT DOUBLON avec `_assembler` (P5-C), volontairement. Il
        est ici parce que la couche de service est le dernier endroit ou une
        grille peut avoir ete injectee a la main : un doublon sur la propriete
        qui invaliderait toute la prevision coute une comparaison, et son
        absence couterait une fuite muette.
        """
        sous = grille[grille[COLONNE_PRODUIT].astype(str) == str(produit)]
        depassement = sous[sous[COLONNE_INSTANT] >= instant]
        if not depassement.empty:
            raise DonneesInvalides(
                f"{produit!r} : la grille contient {len(depassement)} creneau(x) "
                f"a {instant} ou au-dela (premier : "
                f"{depassement[COLONNE_INSTANT].min()}). Predire {instant} en "
                f"lisant ces valeurs serait une fuite temporelle."
            )

    @staticmethod
    def _scorer(
        demande: DemandePrevision,
        entree: EntreeRoutage,
        modele: ModeleCharge,
        vecteur: pd.DataFrame,
    ) -> float:
        """Appelle `Booster.predict` et rend UN reel, ou leve.

        Le vecteur est passe TEL QUEL : `construire_features` l a deja range
        selon `modele.features`, converti ses numeriques en `float64` et
        reconstruit ses categorielles sur les modalites de l artefact.
        Retoucher quoi que ce soit ici deferait ce travail.

        AUCUN ECRETAGE N EST APPLIQUE — decision explicite de P5-G. Les deux
        modeles sont entraines sous `objective=poisson`, dont le lien inverse
        est `exp` : la sortie de `predict` est structurellement > 0, et aucune
        etape du pipeline d entrainement ou d evaluation n applique de
        `max(0, .)`. Ajouter un ecretage ici ferait diverger l inference de
        l evaluation sur laquelle les modeles ont ete selectionnes, pour
        corriger un cas qui ne peut pas se produire. Une sortie negative
        signalerait un artefact qui n est pas celui qu on croit : elle est
        traitee comme un incident, pas rabotee.

        Raises
        ------
        ErreurPrediction
            LightGBM refuse l appel, ou rend autre chose qu un reel fini.
        """
        try:
            sortie = modele.booster.predict(vecteur)
        except Exception as erreur:  # noqa: BLE001 — remise en forme, pas absorption
            raise ErreurPrediction(
                f"{demande.produit!r} : LightGBM a refuse le vecteur de "
                f"{len(vecteur.columns)} feature(s) pour {demande.instant} "
                f"({entree.strategie_code}, artefact {modele.chemin.name}) : "
                f"{erreur}. Aucune valeur de remplacement n est fabriquee."
            ) from erreur

        plat = np.asarray(sortie).ravel()
        if plat.size != 1:
            raise ErreurPrediction(
                f"{demande.produit!r} : LightGBM rend {plat.size} valeurs pour "
                f"une ligne unique ({entree.strategie_code})."
            )
        valeur = float(plat[0])
        if not np.isfinite(valeur):
            raise ErreurPrediction(
                f"{demande.produit!r} : LightGBM rend une valeur non finie "
                f"({valeur!r}) pour {demande.instant} ({entree.strategie_code}). "
                f"Elle n est ni corrigee ni servie."
            )
        if valeur < 0.0:
            raise ErreurPrediction(
                f"{demande.produit!r} : LightGBM rend {valeur!r}, une valeur "
                f"NEGATIVE, alors que l objectif `poisson` de l artefact "
                f"{modele.chemin.name} a un lien inverse exponentiel et ne peut "
                f"structurellement pas en produire. L artefact charge n est "
                f"donc pas celui que ses metadonnees decrivent. Aucun ecretage "
                f"n est applique : la valeur n est pas servie."
            )
        return valeur

    @staticmethod
    def _message_ml(rapport: RapportFeatures | None) -> str | None:
        """Message d un resultat ML servi : `None`, sauf avertissement a tracer.

        DECISION A (calendrier hors couverture) — le defaut de couverture du
        referentiel calendaire N EMPECHE PAS le scoring. Il est deja journalise
        par `construire_features` (`logger.warning`) ; il est en outre remonte
        ICI, dans le champ `message` du resultat, pour que la trace survive au
        journal et arrive jusqu a l appelant et a la table de previsions.

        Le statut reste `ok` : le contrat n a pas de statut « servi avec
        reserve », et en fabriquer un romprait l invariant valeur <=> `ok` sur
        lequel tout l aval s appuie. Les features calendaires ne sont ni mises a
        NaN ni inventees : elles valent ce que `calendar_features` produit.
        """
        if rapport is None or rapport.calendrier_couvert:
            return None
        return f"AVERTISSEMENT couverture calendaire : {rapport.calendrier_message}"

    # ------------------------------------------------------------------
    # Regles gelees de Classe 2 (etape P4)
    # ------------------------------------------------------------------

    def serie_du_produit(self, produit: str) -> pd.Series:
        """Serie journaliere d'un produit, extraite de l'historique injecte.

        L'extraction passe par
        :func:`src.models.validate_subgroup_B.serie_journaliere`, la meme
        fonction qu'en validation : la grille calendaire est reconstituee et
        les dates absentes restent ``NaN``, jamais 0.

        Raises
        ------
        DonneesInvalides
            Aucun historique injecte, ou produit absent de celui-ci.
        """
        if produit not in self._series:
            if self._historique is None:
                raise DonneesInvalides(
                    f"{produit!r} est servi par une regle de Classe 2, qui "
                    f"exige un historique journalier. Construire le "
                    f"Predicteur avec `historique=`."
                )
            try:
                self._series[produit] = serie_journaliere(self._historique, produit)
            except KeyError as erreur:
                raise DonneesInvalides(str(erreur)) from erreur
        return self._series[produit]

    def _servir_regle(
        self, demande: DemandePrevision, entree: EntreeRoutage
    ) -> ResultatPrevision:
        """Applique une des trois regles gelees et emballe le resultat.

        Le predicteur ORCHESTRE : il resout la date visee, recupere la serie,
        appelle la regle et traduit son issue en statut. Il ne contient aucune
        formule — celles-ci vivent dans :mod:`src.inference.regles`, qui les
        delegue elle-meme aux modules de validation geles.

        Les etats prevus (historique trop court, date invalide, regle
        indefinie) ressortent en STATUT et non en exception : le batch de P6
        doit pouvoir les traverser. Aucun d'eux ne devient ``prediction=0.0``.
        """
        regle = regle_pour(entree.strategie_code)

        try:
            date = date_visee(demande)
        except DonneesInvalides as erreur:
            return self._refus(demande, entree, "donnees_invalides", str(erreur))

        try:
            serie = self.serie_du_produit(demande.produit)
            valeur = regle.prevoir_date(serie, date, self._feries)
        except HistoriqueInsuffisant as erreur:
            return self._refus(demande, entree, "historique_insuffisant", str(erreur))
        except DonneesInvalides as erreur:
            return self._refus(demande, entree, "donnees_invalides", str(erreur))
        except PredictionError:
            raise
        except Exception as erreur:  # incident technique de la regle gelee
            raise ErreurPrediction(
                f"{demande.produit!r} : la regle {entree.strategie_code!r} a "
                f"echoue sur {date.date()} : {erreur}"
            ) from erreur

        # Une regle definie mais sans valeur (NaN) n'est pas une prevision de
        # zero. C'est le coeur du contrat : on refuse de servir plutot que de
        # fabriquer un 0 consommable par le tableau de bord.
        if valeur is None or pd.isna(valeur):
            return self._refus(
                demande,
                entree,
                "historique_insuffisant",
                (
                    f"la regle {entree.strategie_code!r} reste indefinie pour "
                    f"{date.date()} : fenetre incomplete (trou dans "
                    f"l'historique). Aucune valeur n'est fabriquee."
                ),
            )

        return ResultatPrevision(
            produit=demande.produit,
            instant=date,
            prediction=float(valeur),
            strategie_code=entree.strategie_code,
            maille=entree.maille,
            statut="ok",
        )

    @staticmethod
    def _refus(
        demande: DemandePrevision,
        entree: EntreeRoutage,
        statut: str,
        message: str,
    ) -> ResultatPrevision:
        """Resultat sans prevision, toujours motive. Jamais un 0."""
        return ResultatPrevision(
            produit=demande.produit,
            instant=demande.instant,
            prediction=None,
            strategie_code=entree.strategie_code,
            maille=entree.maille,
            statut=statut,
            message=message,
        )


def produits_servis(entrees: dict[str, EntreeRoutage] | None = None) -> Sequence[str]:
    """Liste des produits pour lesquels une prevision doit etre produite.

    Complement naturel du contrat : l'appelant doit pouvoir construire son lot
    sans deviner le perimetre.

    La liste est DERIVEE du registre, jamais recopiee : ajouter un produit au
    YAML suffit a le faire apparaitre ici. L'ordre du registre est conserve,
    pour que deux appels donnent le meme lot.
    """
    entrees = charger_registre() if entrees is None else entrees
    return [nom for nom, entree in entrees.items() if entree.est_servi]


def produits_du_registre(entrees: dict[str, EntreeRoutage] | None = None) -> Sequence[str]:
    """Tous les produits que le registre connait, servis ou non.

    Complement de :func:`produits_servis` : c'est cette liste, et non celle des
    seuls produits servis, qui donne le perimetre complet d'un batch — les 25
    hors-perimetre doivent apparaitre dans la table de previsions avec un
    statut explicite, pas en etre absents.
    """
    entrees = charger_registre() if entrees is None else entrees
    return list(entrees)
