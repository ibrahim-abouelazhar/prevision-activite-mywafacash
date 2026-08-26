"""Erreurs du moteur d'inference.

Regle de partage entre « statut » et « exception » — elle tient en une phrase :

    un etat PREVU du metier se represente par un statut dans un
    :class:`~src.inference.types.ResultatPrevision` ;
    un etat NON PREVU du dispositif se leve.

Consequence directe, et c'est le point qui compte pour l'aval : une erreur
technique ne doit JAMAIS ressortir sous la forme d'une prevision nulle. Un 0 est
une valeur consommable par le tableau de bord ; un incident ne l'est pas.

Cas par cas :

* produit hors perimetre (25 produits de Classe 3) -> statut
  ``hors_perimetre``, ``prediction=None``. Ce n'est pas une erreur : le
  registre a decide qu'on ne sert pas ce produit ;
* produit absent du registre -> :class:`ProduitInconnu`. C'est un rejet : on
  ne sait meme pas de quoi on parle, et un statut silencieux masquerait une
  derive du referentiel amont ;
* historique trop court, grille temporelle cassee, features non conformes ->
  ces situations sont attendues en exploitation (un produit jeune, un jour
  d'ingestion partielle). Le batch doit pouvoir les traverser sans s'arreter :
  elles sont donc d'abord des STATUTS. Les exceptions correspondantes existent
  pour l'usage unitaire (`predire` sur une demande isolee, tests, appel API)
  ou l'appelant veut un echec franc ;
* incident interne du modele -> :class:`ErreurPrediction`, jamais absorbee en
  silence.

Cas particulier de ``ProduitInconnu``. Le registre de routage possede deja la
sienne (`src.models.routage.ProduitInconnu`, qui herite de ``KeyError``) et
`routage.router` la leve telle quelle. On ne la redefinit pas et on ne la
remplace pas : elle est simplement REEXPORTEE ici, pour que l'appelant du
moteur d'inference n'ait pas a importer le module de routage juste pour
attraper ce cas.

Elle n'herite donc PAS de :class:`PredictionError`. C'est volontaire : le rejet
d'un produit inconnu est un defaut de referentiel amont, pas un incident de
prevision, et il ne doit pas etre avale par un ``except PredictionError`` pose
autour d'une boucle de batch. Un appelant qui veut couvrir les deux ecrit :

    except (PredictionError, ProduitInconnu):
"""

from __future__ import annotations

from src.models.routage import ProduitInconnu


class PredictionError(Exception):
    """Racine des erreurs du moteur d'inference."""


class HistoriqueInsuffisant(PredictionError):
    """Profondeur d'historique insuffisante pour la strategie demandee.

    Les lags et moyennes glissantes du pipeline exigent une anteriorite
    minimale ; en dessous, la prevision serait construite sur des NaN.
    """


class DonneesInvalides(PredictionError):
    """Grille temporelle ou identite de la demande non conformes.

    Exemples : instant hors de la grille de 15 min, maille incompatible avec
    la strategie du registre, creneau duplique.
    """


class FeaturesInvalides(PredictionError):
    """Vecteur de features non conforme au contrat du modele.

    Exemples : colonne manquante, ordre des colonnes different de celui de
    l'entrainement, type non numerique, NaN sur une variable obligatoire.
    """


class ErreurPrediction(PredictionError):
    """Incident technique pendant l'appel au modele ou a la regle gelee.

    Reservee a l'imprevu (modele illisible, `predict` qui echoue). Elle ne doit
    jamais etre rattrapee pour renvoyer une prevision de remplacement.
    """


__all__ = [
    "DonneesInvalides",
    "ErreurPrediction",
    "FeaturesInvalides",
    "HistoriqueInsuffisant",
    "PredictionError",
    "ProduitInconnu",
]
