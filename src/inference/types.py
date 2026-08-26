"""Structures d'echange du moteur d'inference : demande et resultat.

Le contrat separe quatre niveaux d'information, et ne les melange pas :

    identite   produit, instant
    routage    strategie_code, maille
    resultat   prediction
    etat       statut, message

La distinction qui porte tout le reste : ``prediction = 0.0`` est une prevision
d'activite nulle, consommable telle quelle par le tableau de bord ;
``prediction = None`` est l'ABSENCE de prevision. Les 25 produits hors
perimetre relevent du second cas. Le contrat interdit structurellement de les
confondre (cf. la validation de :class:`ResultatPrevision`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.models.routage import STRATEGIES_AUTORISEES

#: Mailles de service, telles que le registre les declare. ``"jour"`` est celle
#: des trois regles gelees de Classe 2 (`regle_paie`, `mm7`, `mm56`) : elles
#: previsionnent un volume journalier, pas un creneau. Elle est ajoutee en P2
#: parce que le registre la declare deja et que le contrat, en l'omettant,
#: rendait ces trois produits litteralement non representables.
MAILLES_AUTORISEES = frozenset({"15min", "heure", "jour"})

#: Ensemble ferme des statuts d'un resultat. Un statut hors de cet ensemble est
#: une erreur de programmation, pas un cas metier.
#:
#: ``ok``                      prevision produite et exploitable ;
#: ``hors_perimetre``          produit connu, non servi (Classe 3) ;
#: ``produit_inconnu``         produit absent du registre de routage ;
#: ``historique_insuffisant``  anteriorite trop courte pour la strategie ;
#: ``donnees_invalides``       grille temporelle / identite non conformes ;
#: ``features_invalides``      vecteur de features non conforme au modele ;
#: ``erreur_prediction``       incident technique pendant l'inference.
STATUTS_RESULTAT = frozenset(
    {
        "ok",
        "hors_perimetre",
        "produit_inconnu",
        "historique_insuffisant",
        "donnees_invalides",
        "features_invalides",
        "erreur_prediction",
    }
)

#: Seul horizon supporte par le predicteur en V1 : t+1, a la maille du produit.
#: Ce n'est pas une limite d'implementation mais une limite de VALIDATION —
#: modeles LightGBM, regles gelees de Classe 2 et baselines ont tous ete
#: evalues a t+1 et a rien d'autre. La valeur est definie ici, une seule fois,
#: parce que le contrat de la demande est le premier endroit ou l'horizon
#: devient observable.
HORIZON_SUPPORTE = 1

#: Le seul statut qui porte une valeur de prevision. Tous les autres ont
#: ``prediction=None`` : c'est la garantie centrale du contrat.
STATUT_SERVI = "ok"


@dataclass(frozen=True)
class DemandePrevision:
    """Ce qu'on demande au predicteur : un produit, un instant.

    La demande ne porte PAS la strategie ni la maille. Elles appartiennent au
    registre de routage, qui en est la source de verite ; les recopier ici
    ouvrirait la porte a une demande qui contredit le registre. Le predicteur
    les resout lui-meme a partir de ``produit``.

    Elle ne porte pas non plus les features ML : elles sont produites en amont
    par `src.features`, et le predicteur les recoit separement (voir
    ``predire_lot`` a l'etape P2). La demande reste une CLE, pas un porteur de
    donnees.

    Attributes
    ----------
    produit : str
        Libelle du produit, exactement tel qu'il figure au registre de routage.
    instant : pandas.Timestamp
        Debut du creneau a prevoir (convention `slot_start` de la table
        agregee : le creneau 10:15 couvre [10:15, 10:30[). Pour une strategie
        a la maille ``heure``, l'instant attendu est le debut de l'heure.
    horizon : int
        Nombre de creneaux d'avance, a la maille du produit. 1 = creneau
        suivant. **V1 : seule la valeur 1 est supportee** (voir
        :data:`HORIZON_SUPPORTE`) ; toute autre valeur est refusee a la
        construction. Le champ reste dans le contrat parce qu'il fait partie
        de la signature du predicteur, pas seulement de son implementation.
    contexte : dict[str, Any] | None
        Reserve aux etapes P2+ pour transporter des informations d'execution
        (identifiant de lot, version de modele forcee). Jamais utilise pour
        contourner le routage.
    """

    produit: str
    instant: pd.Timestamp
    horizon: int = 1
    contexte: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.produit, str) or not self.produit.strip():
            raise ValueError("DemandePrevision : `produit` doit etre un libelle non vide")
        if not isinstance(self.instant, pd.Timestamp):
            raise TypeError(
                f"DemandePrevision : `instant` doit etre un pandas.Timestamp, "
                f"recu {type(self.instant).__name__}"
            )
        if pd.isna(self.instant):
            raise ValueError("DemandePrevision : `instant` ne peut pas etre NaT")
        if not isinstance(self.horizon, int) or isinstance(self.horizon, bool):
            raise TypeError("DemandePrevision : `horizon` doit etre un entier")
        if self.horizon != HORIZON_SUPPORTE:
            raise ValueError(
                f"DemandePrevision : seule la valeur horizon={HORIZON_SUPPORTE} est "
                f"supportee en V1, recu {self.horizon}. Les modeles et les regles "
                f"gelees ont tous ete valides a l'horizon t+1 uniquement ; servir "
                f"un autre horizon donnerait un nombre plausible sans validation. "
                f"Une demande a plus longue echeance n'est PAS decomposable en "
                f"appels successifs a horizon 1 : la prevision de t+1 n'est pas "
                f"une observation, et les lags de t+2 seraient nourris de valeurs "
                f"inventees."
            )


@dataclass(frozen=True)
class ResultatPrevision:
    """Ce que rend le predicteur, pour une demande et une seule.

    L'invariant est verifie a la construction, pas laisse a la discipline de
    l'appelant : ``prediction`` est renseignee si et seulement si le statut est
    ``ok``. Il est donc impossible de fabriquer un hors-perimetre a 0, et
    impossible de rendre un ``ok`` sans valeur.

    Attributes
    ----------
    produit, instant : identite
        Recopies de la demande, pour que le resultat se suffise a lui-meme
        dans la table de previsions.
    prediction : float | None
        Nombre de transactions prevu sur le creneau, ou ``None`` si aucune
        prevision n'a ete produite. ``0.0`` est une prevision, pas une absence.
    strategie_code : str | None
        Code de strategie effectivement applique, dans
        :data:`~src.models.routage.STRATEGIES_AUTORISEES`. ``None`` seulement
        quand le routage n'a pas pu aboutir (produit inconnu).
    maille : str | None
        ``"15min"`` ou ``"heure"``. ``None`` pour un produit non servi.
    statut : str
        Un element de :data:`STATUTS_RESULTAT`.
    message : str | None
        Raison lisible, obligatoire des que le statut n'est pas ``ok``. C'est
        ce qui evite qu'une absence de prevision arrive muette au tableau de
        bord.
    """

    produit: str
    instant: pd.Timestamp
    prediction: float | None
    strategie_code: str | None
    maille: str | None
    statut: str
    message: str | None = None

    def __post_init__(self) -> None:
        if self.statut not in STATUTS_RESULTAT:
            raise ValueError(
                f"ResultatPrevision : statut {self.statut!r} hors de l'ensemble ferme "
                f"{sorted(STATUTS_RESULTAT)}"
            )
        if self.strategie_code is not None and self.strategie_code not in STRATEGIES_AUTORISEES:
            raise ValueError(
                f"ResultatPrevision : strategie {self.strategie_code!r} hors de l'ensemble "
                f"autorise par le registre"
            )
        if self.maille is not None and self.maille not in MAILLES_AUTORISEES:
            raise ValueError(
                f"ResultatPrevision : maille {self.maille!r} hors de "
                f"{sorted(MAILLES_AUTORISEES)}"
            )

        # L'invariant central : valeur <=> statut ok.
        if self.statut == STATUT_SERVI:
            if self.prediction is None:
                raise ValueError("ResultatPrevision : statut 'ok' sans valeur de prevision")
            if not isinstance(self.prediction, (int, float)) or isinstance(
                self.prediction, bool
            ):
                raise TypeError("ResultatPrevision : `prediction` doit etre un nombre reel")
            if pd.isna(self.prediction):
                raise ValueError("ResultatPrevision : `prediction` ne peut pas etre NaN")
        elif self.prediction is not None:
            raise ValueError(
                f"ResultatPrevision : statut {self.statut!r} avec une prediction "
                f"{self.prediction!r}. Une absence de prevision se code `None`, "
                f"jamais par une valeur — 0.0 comprise."
            )

        # Une absence de prevision doit toujours etre expliquee.
        if self.statut != STATUT_SERVI and not (self.message or "").strip():
            raise ValueError(
                f"ResultatPrevision : statut {self.statut!r} sans message explicatif"
            )

    @property
    def est_servi(self) -> bool:
        """Vrai si le resultat porte une prevision consommable."""
        return self.statut == STATUT_SERVI

    def en_ligne(self) -> dict[str, Any]:
        """Representation tabulaire, pour la table de previsions et les rapports."""
        return {
            "produit": self.produit,
            "slot_start": self.instant,
            "prediction": self.prediction,
            "strategie_code": self.strategie_code,
            "maille": self.maille,
            "statut": self.statut,
            "message": self.message,
        }
