"""Registre de routage des produits — lecture et validation.

Ce module ne produit aucune prevision. Il repond a une seule question :

    « pour ce produit, que doit faire le module d'inference ? »

Trois reponses possibles :

1. produit actif    -> une strategie et, si elle est ML, un modele ;
2. produit connu mais hors perimetre (Classe 3, eteint ou non previsible)
   -> aucune prevision, statut explicite ``hors_perimetre`` ;
3. produit inconnu  -> rejet (:class:`ProduitInconnu`).

Point d'attention. Les deux produits anciennement Classe 1 / sous-groupe B
(``Paiement Commerçant emission`` et ``Paiement commerçant réception``) sont
desormais en Classe 3. La strategie ``zero_marque``, qui leur etait associee
dans l'ancienne architecture, n'est PAS utilisee ici : un produit hors
perimetre ne recoit pas de prevision nulle, il ne recoit pas de prevision du
tout. La distinction est reelle pour l'aval — une valeur 0 est une prevision
consommable, ``None`` ne l'est pas.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

RACINE = Path(__file__).resolve().parents[2]
CHEMIN_REGISTRE = RACINE / "config" / "routage_produits.yaml"

#: Ensemble ferme des codes de strategie. Toute autre valeur est une erreur.
STRATEGIES_AUTORISEES = frozenset(
    {"lgbm_15min", "lgbm_heure", "regle_paie", "mm7", "mm56", "aucune"}
)

#: Strategies servies par un modele LightGBM, et le fichier attendu.
MODELES_ATTENDUS = {
    "lgbm_15min": "models/final_15min.txt",
    "lgbm_heure": "models/final_heure.txt",
}

#: Strategies servies par une regle statistique gelee (aucun modele ML).
STRATEGIES_PAR_REGLE = frozenset({"regle_paie", "mm7", "mm56"})

STATUTS_AUTORISES = frozenset({"actif", "hors_perimetre"})

#: Strategie de l'ancienne architecture, interdite dans ce registre.
STRATEGIE_INTERDITE = "zero_marque"

N_PRODUITS_ATTENDU = 46


class ProduitInconnu(KeyError):
    """Le produit demande ne figure pas au registre : l'inference doit rejeter."""


class RegistreInvalide(ValueError):
    """Le registre viole une des regles structurelles verifiees au chargement."""


@dataclass(frozen=True)
class EntreeRoutage:
    """Decision de routage pour un produit."""

    produit: str
    classe: int
    sous_groupe: str | None
    statut: str
    strategie_code: str
    maille: str | None
    modele: str | None
    commentaire_routage: str

    @property
    def est_servi(self) -> bool:
        """Vrai si une prevision doit etre produite pour ce produit."""
        return self.statut == "actif"

    @property
    def est_ml(self) -> bool:
        """Vrai si le service passe par un modele LightGBM."""
        return self.strategie_code in MODELES_ATTENDUS


def charger_registre(chemin: Path | str | None = None) -> dict[str, EntreeRoutage]:
    """Lit le registre et le renvoie indexe par nom de produit.

    La validation structurelle n'est pas optionnelle : un registre invalide ne
    doit jamais atteindre le module d'inference.
    """
    chemin = Path(chemin) if chemin is not None else CHEMIN_REGISTRE
    donnees = yaml.safe_load(chemin.read_text(encoding="utf-8"))

    entrees: dict[str, EntreeRoutage] = {}
    for brut in donnees["produits"]:
        entree = EntreeRoutage(**brut)
        if entree.produit in entrees:
            raise RegistreInvalide(f"produit en double dans le registre : {entree.produit!r}")
        entrees[entree.produit] = entree

    valider_registre(entrees)
    return entrees


def valider_registre(entrees: dict[str, EntreeRoutage]) -> None:
    """Applique les regles structurelles du registre. Leve si l'une echoue."""
    if len(entrees) != N_PRODUITS_ATTENDU:
        raise RegistreInvalide(
            f"{len(entrees)} produits dans le registre, {N_PRODUITS_ATTENDU} attendus"
        )

    for entree in entrees.values():
        nom = entree.produit

        if entree.strategie_code not in STRATEGIES_AUTORISEES:
            raise RegistreInvalide(
                f"{nom!r} : strategie {entree.strategie_code!r} hors de l'ensemble autorise"
            )
        if entree.statut not in STATUTS_AUTORISES:
            raise RegistreInvalide(f"{nom!r} : statut {entree.statut!r} non autorise")

        # Une strategie ML pointe sur son modele, et sur lui seul.
        if entree.strategie_code in MODELES_ATTENDUS:
            attendu = MODELES_ATTENDUS[entree.strategie_code]
            if entree.modele != attendu:
                raise RegistreInvalide(
                    f"{nom!r} : strategie {entree.strategie_code!r} devrait pointer sur "
                    f"{attendu!r}, trouve {entree.modele!r}"
                )

        # Une regle statistique n'a pas de modele ML.
        if entree.strategie_code in STRATEGIES_PAR_REGLE and entree.modele is not None:
            raise RegistreInvalide(
                f"{nom!r} : strategie par regle {entree.strategie_code!r} avec un modele "
                f"{entree.modele!r}"
            )

        # Produit hors perimetre : rien a servir, et surtout pas zero_marque.
        if entree.statut == "hors_perimetre":
            if entree.classe != 3:
                raise RegistreInvalide(f"{nom!r} : hors perimetre mais classe {entree.classe}")
            if entree.strategie_code != "aucune":
                raise RegistreInvalide(
                    f"{nom!r} : hors perimetre mais strategie {entree.strategie_code!r}"
                )
            if entree.modele is not None or entree.maille is not None:
                raise RegistreInvalide(
                    f"{nom!r} : hors perimetre mais maille={entree.maille!r} "
                    f"modele={entree.modele!r}"
                )

        # Reciproque : la strategie « aucune » implique un produit non servi.
        if entree.strategie_code == "aucune" and entree.statut != "hors_perimetre":
            raise RegistreInvalide(
                f"{nom!r} : strategie 'aucune' mais statut {entree.statut!r}"
            )

        # Un produit actif doit avoir une maille de service.
        if entree.statut == "actif" and entree.maille is None:
            raise RegistreInvalide(f"{nom!r} : actif sans maille de service")

    # Garde-fou explicite : l'ancienne strategie ne doit apparaitre nulle part.
    porteurs = [e.produit for e in entrees.values() if e.strategie_code == STRATEGIE_INTERDITE]
    if porteurs:
        raise RegistreInvalide(
            f"strategie {STRATEGIE_INTERDITE!r} interdite au registre, portee par : {porteurs}"
        )


def router(produit: str, entrees: dict[str, EntreeRoutage] | None = None) -> EntreeRoutage:
    """Renvoie la decision de routage d'un produit, ou leve si inconnu.

    L'appelant reste responsable de ne pas demander de prevision quand
    :attr:`EntreeRoutage.est_servi` est faux.
    """
    entrees = charger_registre() if entrees is None else entrees
    try:
        return entrees[produit]
    except KeyError as erreur:
        raise ProduitInconnu(
            f"produit absent du registre de routage : {produit!r}"
        ) from erreur
