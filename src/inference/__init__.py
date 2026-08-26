"""Moteur d'inference — contrat d'interface (etape P1).

Ce paquet ne produit encore aucune prevision. Il ne definit que le CONTRAT
que les etapes P2 -> P7 rempliront : ce qu'on demande au predicteur
(:class:`DemandePrevision`), ce qu'il rend (:class:`ResultatPrevision`),
les etats fermes qu'il sait representer (:data:`STATUTS_RESULTAT`) et les
erreurs qu'il a le droit de lever (:mod:`src.inference.exceptions`).

P3 y ajoute le chargement et la validation des deux artefacts LightGBM
(:mod:`src.inference.modeles`) : les modeles sont disponibles dans le
`Predicteur`, mais ne predisent pas encore.

P5-A y ajoute le CONTRAT de la table agregee (:mod:`src.inference.contrat_donnees`),
qui constate et refuse sans rien reparer ; P5-B la PREPARATION
(:mod:`src.inference.historique`), qui complete la grille temporelle en
reutilisant `completer_grille`, la fonction de l'entrainement.

P5-C y ajoute la construction des FEATURES (:mod:`src.inference.features_inference`) :
la ligne du creneau a prevoir est ajoutee avec une cible `pd.NA`, puis les
fonctions de `src.features` sont appelees TELLES QUELLES, dans l'ordre de
`build_features.construire`. Aucune formule n'y est reecrite, et le vecteur
final est range selon `ModeleCharge.features` avec les modalites categorielles
gelees par l'artefact.

P5-D y ajoute l'ORCHESTRATION amont (:mod:`src.inference.preparation`) : la
grille de P5-B est masquee par le referentiel versionne des anomalies
(`data/referentiel/anomalies.csv`, P5-C2), puis controlee en fraicheur et en
profondeur avant d'etre transmise a P5-C. L'ordre y est une propriete de
correction : masquer AVANT la completion ferait ecraser les `pd.NA` par des
zeros. Une observation n'est jamais masquee pour sa VALEUR, uniquement
lorsqu'elle est couverte par une entree active du referentiel.

P5-G BRANCHE LE SCORING dans :mod:`src.inference.predictor` : `predire` sur un
produit ML enchaine desormais P5-D, P5-C et ``Booster.predict``, et rend un
`ResultatPrevision` de statut ``ok``. Le perimetre est le scoring UNITAIRE ;
`predire_lot` reste la boucle naive de P2, et la lecture de la source de
donnees n'appartient toujours pas a ce paquet — l'historique est INJECTE au
constructeur (`tables_agregees=`), exactement comme celui des regles de
Classe 2. La branche ML ne fabrique jamais de valeur : historique trop court,
vecteur non conforme et grille en fuite ressortent en statut, un incident
LightGBM se leve.

Le registre de routage (`src.models.routage`) reste la seule source de verite
sur la strategie d'un produit et sur l'artefact qui la sert : rien n'est
duplique ici.
"""

from src.inference.exceptions import (
    DonneesInvalides,
    ErreurPrediction,
    FeaturesInvalides,
    HistoriqueInsuffisant,
    PredictionError,
    ProduitInconnu,
)
from src.inference.historique import (
    EtatProduit,
    RapportHistorique,
    construire_historique,
    profondeur_a_charger,
    verifier_grille_conforme,
)
from src.inference.preparation import (
    RapportPreparation,
    exiger_historique_servable,
    preparer_historique,
)
from src.inference.features_inference import (
    RapportFeatures,
    aligner_sur_contrat,
    construire_features,
    construire_ligne_future,
    controler_couverture_calendaire,
)
from src.inference.modeles import (
    ArtefactInvalide,
    ModeleCharge,
    charger_modele,
    valider_modele,
)
from src.inference.types import (
    HORIZON_SUPPORTE,
    MAILLES_AUTORISEES,
    STATUTS_RESULTAT,
    DemandePrevision,
    ResultatPrevision,
)

__all__ = [
    "HORIZON_SUPPORTE",
    "MAILLES_AUTORISEES",
    "STATUTS_RESULTAT",
    "ArtefactInvalide",
    "DemandePrevision",
    "DonneesInvalides",
    "ErreurPrediction",
    "EtatProduit",
    "FeaturesInvalides",
    "HistoriqueInsuffisant",
    "ModeleCharge",
    "PredictionError",
    "ProduitInconnu",
    "RapportFeatures",
    "RapportHistorique",
    "RapportPreparation",
    "ResultatPrevision",
    "aligner_sur_contrat",
    "charger_modele",
    "construire_features",
    "construire_historique",
    "construire_ligne_future",
    "controler_couverture_calendaire",
    "exiger_historique_servable",
    "preparer_historique",
    "profondeur_a_charger",
    "valider_modele",
    "verifier_grille_conforme",
]
