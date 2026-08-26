"""Chargement et validation des deux artefacts LightGBM (etape P3).

Ce module ne prevoit rien. Il repond a une question, et une seule :

    « le fichier que je viens de charger est-il bien le modele que le registre
      attend pour cette strategie ? »

Le risque contre lequel il est ecrit est precis. Les deux artefacts sont deux
fichiers texte de meme format, tous deux ``objective=poisson``, tous deux
issus du meme code d'entrainement ; rien, dans un ``Booster`` charge, ne dit
spontanement s'il s'agit du modele a 15 min ou du modele horaire. Charger
``final_heure.txt`` sous le nom ``lgbm_15min`` ne leverait aucune erreur : le
`predict` marcherait, sur les mauvaises colonnes, et rendrait des nombres
plausibles. C'est le seul mode de defaillance de P3 qui soit silencieux, donc
le seul qui merite une verification systematique.

La parade tient en trois points :

1. l'association strategie -> fichier n'est PAS redefinie ici. Elle vient de
   :data:`~src.models.routage.MODELES_ATTENDUS`, deja validee produit par
   produit au chargement du registre. Une seule source de verite ;
2. chaque artefact est confronte a ses METADONNEES (`*_metadonnees.json`),
   qui portent la maille, la liste ordonnee des features et la liste des
   produits servis. Deux fichiers permutes se contredisent immediatement sur
   le nombre de features (47 contre 43) et sur la maille ;
3. le croisement final est fait sur les PRODUITS : les produits que le
   registre route vers ``lgbm_15min`` doivent etre exactement ceux que les
   metadonnees du modele 15 min declarent avoir servi a l'entrainement. Ce
   controle relie le registre et l'artefact sans qu'aucune liste de produits
   n'apparaisse dans le code.

Ce que P3 ne fait PAS, volontairement : aucune feature n'est construite
(`src/features` n'est pas touche), aucune donnee historique n'est lue, et le
`predict` de production n'est pas branche. Le seul appel a
:meth:`lightgbm.Booster.predict` du module est le controle de vie de
:meth:`ModeleCharge.controle_de_vie`, sur un vecteur SYNTHETIQUE : il verifie
que le Booster est appelable, jamais qu'il est bon. Aucun score n'en sort.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.inference.exceptions import PredictionError
from src.models.routage import MODELES_ATTENDUS, EntreeRoutage, charger_registre

RACINE = Path(__file__).resolve().parents[2]

#: Suffixe du fichier de metadonnees, deduit du chemin de l'artefact. Il est
#: derive et non declare : `models/final_15min.txt` ->
#: `models/final_15min_metadonnees.json`. La convention est celle des deux
#: fichiers deja livres ; la deduction evite une seconde table a maintenir.
SUFFIXE_METADONNEES = "_metadonnees.json"


class ArtefactInvalide(PredictionError):
    """L'artefact d'un modele est absent, illisible, ou contredit ses metadonnees.

    Elle herite de :class:`~src.inference.exceptions.PredictionError` — c'est
    bien un incident du dispositif d'inference — et reste specifique au
    probleme d'artefact, pour qu'un appelant puisse distinguer « le modele est
    faux » de « la prevision a echoue ». Elle n'est JAMAIS rattrapee pour
    rendre une prevision de remplacement : un modele douteux qui sert des
    nombres est pire qu'un modele absent qui leve.
    """


def chemin_metadonnees(chemin_modele: Path | str) -> Path:
    """Chemin du JSON de metadonnees associe a un artefact ``.txt``."""
    chemin_modele = Path(chemin_modele)
    return chemin_modele.with_name(chemin_modele.stem + SUFFIXE_METADONNEES)


@dataclass(frozen=True)
class ModeleCharge:
    """Un artefact LightGBM charge, valide contre ses metadonnees.

    Attributes
    ----------
    strategie_code : str
        Code de strategie du registre (``lgbm_15min`` ou ``lgbm_heure``).
        C'est l'identite du modele : elle vient du registre, pas du fichier.
    chemin : pathlib.Path
        Artefact effectivement lu.
    booster : lightgbm.Booster
        Objet charge une fois, reutilise pour toutes les predictions.
    metadonnees : dict
        Contenu integral du JSON, non modifie.
    """

    strategie_code: str
    chemin: Path
    booster: lgb.Booster
    metadonnees: dict[str, Any] = field(repr=False)

    # -- Lectures derivees des metadonnees, jamais du Booster ---------------

    @property
    def maille(self) -> str:
        """Maille declaree par les metadonnees (``15min`` ou ``heure``)."""
        return self.metadonnees["maille"]

    @property
    def features(self) -> list[str]:
        """Noms des features, DANS L'ORDRE de l'entrainement.

        L'ordre est la partie du contrat qui casse en silence : LightGBM
        predit sur des positions, pas sur des noms. C'est cette liste que P5
        devra utiliser pour ranger ses colonnes — elle est verifiee identique
        a celle du Booster au chargement.
        """
        return list(self.metadonnees["features"])

    @property
    def features_categorielles(self) -> list[str]:
        """Features declarees categorielles a l'entrainement."""
        return list(self.metadonnees.get("features_categorielles", []))

    @property
    def produits(self) -> frozenset[str]:
        """Produits que ce modele a servis a l'entrainement."""
        return frozenset(self.metadonnees["produits"])

    @property
    def objectif(self) -> str:
        """Fonction de perte declaree (``poisson`` pour les deux modeles)."""
        return self.metadonnees["objective"]

    def modalites_apprises(self) -> dict[str, list[Any]]:
        """Modalites de chaque feature categorielle, telles que l'artefact les porte.

        LightGBM conserve dans le fichier natif, sous ``pandas_categorical``,
        les niveaux du ``dtype`` ``category`` vus a l'entrainement — un groupe
        par colonne categorielle, dans l'ordre ou ces colonnes apparaissent
        parmi les features. C'est cette table qui impose la convention de
        P5 : une colonne categorielle doit etre presentee en ``category``
        avec EXACTEMENT ces niveaux, sans quoi LightGBM refuse l'appel (c'est
        le sens de son message « categorical_feature do not match ») ou, pire,
        applique un encodage decale.

        La correspondance est reconstruite ici plutot que devinee : les noms
        viennent des metadonnees, l'ordre du contrat de features.
        """
        groupes = list(getattr(self.booster, "pandas_categorical", None) or [])
        categorielles = [f for f in self.features if f in set(self.features_categorielles)]
        if len(groupes) != len(categorielles):
            raise ArtefactInvalide(
                f"{self.strategie_code} : l'artefact porte {len(groupes)} groupes de "
                f"modalites categorielles, les metadonnees declarent "
                f"{len(categorielles)} features categorielles {categorielles}"
            )
        return dict(zip(categorielles, groupes))

    def vecteur_synthetique(self) -> pd.DataFrame:
        """Ligne factice conforme au contrat, pour le seul controle de vie.

        Construite a partir des DIMENSIONS du contrat et de rien d'autre :
        les noms et l'ordre des features, et les modalites categorielles que
        l'artefact porte lui-meme. Aucune donnee historique, aucune ligne du
        test scelle, aucune valeur choisie pour etre realiste — les numeriques
        valent zero.
        """
        vecteur = pd.DataFrame(
            np.zeros((1, len(self.features)), dtype=float), columns=self.features
        )
        for colonne, modalites in self.modalites_apprises().items():
            # Premiere modalite apprise : un choix arbitraire et assume. Elle
            # n'a pas a etre representative, seulement a exister dans le
            # `dtype`, dont les niveaux doivent etre ceux de l'entrainement.
            vecteur[colonne] = pd.Categorical(
                [modalites[0]] if modalites else [None], categories=modalites
            )
        return vecteur

    def controle_de_vie(self) -> float:
        """Verifie que le Booster est APPELABLE. Ne mesure aucune performance.

        L'entree vient de :meth:`vecteur_synthetique` : dimensions du contrat
        et modalites de l'artefact, aucune donnee reelle.

        La valeur rendue n'a AUCUNE signification metier et ne doit etre ni
        publiee, ni comparee, ni interpretee. Le seul fait verifie est :
        « l'appel aboutit sur un reel fini ».

        Raises
        ------
        ArtefactInvalide
            Si l'appel echoue ou ne rend pas un nombre fini.
        """
        vecteur = self.vecteur_synthetique()
        try:
            sortie = self.booster.predict(vecteur)
        except Exception as erreur:  # noqa: BLE001 — remise en forme, pas absorption
            raise ArtefactInvalide(
                f"{self.strategie_code} : le Booster charge depuis {self.chemin} "
                f"refuse un appel sur un vecteur conforme a son contrat "
                f"({len(self.features)} features) : {erreur}"
            ) from erreur

        valeur = float(np.asarray(sortie).ravel()[0])
        if not np.isfinite(valeur):
            raise ArtefactInvalide(
                f"{self.strategie_code} : le Booster rend une valeur non finie "
                f"({valeur!r}) sur le controle de vie"
            )
        return valeur


def charger_modele(
    strategie_code: str,
    entrees: dict[str, EntreeRoutage] | None = None,
    racine: Path | str | None = None,
) -> ModeleCharge:
    """Charge l'artefact d'une strategie ML et le valide contre ses metadonnees.

    Parameters
    ----------
    strategie_code : str
        ``lgbm_15min`` ou ``lgbm_heure``. Toute autre valeur est refusee : les
        strategies par regle n'ont pas d'artefact, et le demander signale une
        erreur d'appel, pas un cas metier.
    entrees : dict[str, EntreeRoutage] | None
        Registre deja charge. Sert au controle croise des produits ; ``None``
        declenche un chargement depuis le YAML.
    racine : pathlib.Path | str | None
        Racine du projet, pour les tests qui pointent un repertoire d'artefacts
        de substitution.

    Returns
    -------
    ModeleCharge

    Raises
    ------
    ArtefactInvalide
        Fichier absent, illisible, ou en contradiction avec ses metadonnees ou
        avec le registre.
    """
    if strategie_code not in MODELES_ATTENDUS:
        raise ArtefactInvalide(
            f"strategie {strategie_code!r} : aucun artefact ML ne lui est associe "
            f"(strategies ML : {sorted(MODELES_ATTENDUS)})"
        )

    racine = RACINE if racine is None else Path(racine)
    chemin = racine / MODELES_ATTENDUS[strategie_code]
    chemin_meta = chemin_metadonnees(chemin)

    if not chemin.is_file():
        raise ArtefactInvalide(
            f"{strategie_code} : artefact introuvable a {chemin}. "
            f"Le registre le declare obligatoire pour cette strategie."
        )
    if not chemin_meta.is_file():
        raise ArtefactInvalide(
            f"{strategie_code} : metadonnees introuvables a {chemin_meta}. "
            f"Un artefact sans metadonnees ne peut pas etre identifie."
        )

    try:
        metadonnees = json.loads(chemin_meta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as erreur:
        raise ArtefactInvalide(
            f"{strategie_code} : metadonnees illisibles ({chemin_meta}) : {erreur}"
        ) from erreur

    try:
        booster = lgb.Booster(model_file=str(chemin))
    except Exception as erreur:  # noqa: BLE001 — LightGBM leve large sur un fichier casse
        raise ArtefactInvalide(
            f"{strategie_code} : artefact illisible ou incompatible avec "
            f"LightGBM {lgb.__version__} ({chemin}) : {erreur}"
        ) from erreur

    modele = ModeleCharge(
        strategie_code=strategie_code,
        chemin=chemin,
        booster=booster,
        metadonnees=metadonnees,
    )
    valider_modele(modele, entrees=entrees)
    return modele


def valider_modele(
    modele: ModeleCharge,
    entrees: dict[str, EntreeRoutage] | None = None,
) -> None:
    """Confronte un artefact charge a ses metadonnees et au registre.

    Les controles, du moins au plus discriminant :

    A. les metadonnees portent les cles attendues, et sont coherentes avec
       elles-memes ;
    B. le nombre de features du Booster egale celui des metadonnees ;
    C/D. ``feature_name()`` egale la liste des metadonnees, NOMS ET ORDRE. La
       comparaison porte sur la liste entiere et non sur un ensemble : deux
       modeles permutant deux colonnes passeraient une comparaison d'ensembles
       et predieraient faux ;
    E. l'objectif du Booster, quand LightGBM le restitue, egale celui declare ;
    F/G. les produits declares par les metadonnees egalent exactement ceux que
       le registre route vers cette strategie, et la maille declaree est celle
       que le registre associe a ces produits.

    Raises
    ------
    ArtefactInvalide
        Au premier controle en echec, avec le detail de l'ecart.
    """
    code = modele.strategie_code

    # A. Cles obligatoires.
    manquantes = [
        cle
        for cle in ("maille", "features", "n_features", "produits", "objective")
        if cle not in modele.metadonnees
    ]
    if manquantes:
        raise ArtefactInvalide(
            f"{code} : metadonnees incompletes, cles manquantes {manquantes} "
            f"({chemin_metadonnees(modele.chemin)})"
        )

    features_meta = modele.features
    n_declare = int(modele.metadonnees["n_features"])
    if len(features_meta) != n_declare:
        raise ArtefactInvalide(
            f"{code} : metadonnees incoherentes avec elles-memes — "
            f"n_features={n_declare} mais {len(features_meta)} noms listes"
        )

    # B. Nombre de features.
    n_booster = modele.booster.num_feature()
    if n_booster != n_declare:
        raise ArtefactInvalide(
            f"{code} : l'artefact {modele.chemin.name} porte {n_booster} features, "
            f"ses metadonnees en declarent {n_declare}. Artefact et metadonnees "
            f"ne decrivent pas le meme modele (permutation des deux fichiers ?)."
        )

    # C/D. Noms ET ordre.
    features_booster = list(modele.booster.feature_name())
    if features_booster != features_meta:
        if set(features_booster) == set(features_meta):
            positions = [
                i
                for i, (a, b) in enumerate(zip(features_booster, features_meta))
                if a != b
            ]
            raise ArtefactInvalide(
                f"{code} : memes features mais ORDRE different entre l'artefact et "
                f"ses metadonnees, aux positions {positions[:5]}"
                f"{'...' if len(positions) > 5 else ''}. LightGBM predit sur les "
                f"positions : cet ecart donnerait des previsions fausses sans erreur."
            )
        absentes = sorted(set(features_meta) - set(features_booster))
        en_trop = sorted(set(features_booster) - set(features_meta))
        raise ArtefactInvalide(
            f"{code} : features de l'artefact differentes des metadonnees — "
            f"absentes de l'artefact {absentes[:5]}, absentes des metadonnees "
            f"{en_trop[:5]}"
        )

    # E. Objectif, si LightGBM le restitue de maniere fiable.
    objectif_booster = _objectif_du_booster(modele.booster)
    if objectif_booster is not None:
        attendu = str(modele.objectif)
        # LightGBM peut suffixer l'objectif de ses parametres (« tweedie,
        # tweedie_variance_power=1.5 ») : on compare la tete.
        if objectif_booster.split(",")[0].strip() != attendu.split(",")[0].strip():
            raise ArtefactInvalide(
                f"{code} : objectif du Booster {objectif_booster!r} != "
                f"objectif declare {attendu!r}"
            )

    # F/G. Croisement avec le registre, sur les produits.
    entrees = charger_registre() if entrees is None else entrees
    produits_registre = frozenset(
        nom for nom, entree in entrees.items() if entree.strategie_code == code
    )
    if produits_registre != modele.produits:
        oublies = sorted(produits_registre - modele.produits)
        en_trop = sorted(modele.produits - produits_registre)
        raise ArtefactInvalide(
            f"{code} : le registre route {len(produits_registre)} produits vers cette "
            f"strategie, les metadonnees du modele en declarent "
            f"{len(modele.produits)}. Routes mais non entraines : {oublies} ; "
            f"entraines mais non routes : {en_trop}."
        )

    # Verrou supplementaire, celui-la lu DANS l'artefact et non dans son JSON :
    # les modalites de la colonne `produit` conservees par LightGBM doivent
    # etre les produits routes vers cette strategie. Les metadonnees peuvent
    # theoriquement se tromper ; ces modalites viennent du fichier lui-meme et
    # ferment donc le scenario des deux artefacts permutes avec leurs JSON.
    modalites = modele.modalites_apprises()
    if "produit" in modalites:
        modalites_produit = frozenset(modalites["produit"])
        if modalites_produit != produits_registre:
            raise ArtefactInvalide(
                f"{code} : les modalites de `produit` apprises par l'artefact "
                f"{modele.chemin.name} ne sont pas les produits que le registre "
                f"route vers cette strategie. Vus a l'entrainement mais non routes : "
                f"{sorted(modalites_produit - produits_registre)} ; routes mais "
                f"inconnus de l'artefact : "
                f"{sorted(produits_registre - modalites_produit)}."
            )

    # Verrou d'identite : la maille declaree doit etre celle que le registre
    # associe a ces produits. C'est ce controle qui rend impossible de servir
    # `final_heure.txt` a un produit 15 min.
    mailles_registre = {
        entree.maille for entree in entrees.values() if entree.strategie_code == code
    }
    if mailles_registre and mailles_registre != {modele.maille}:
        raise ArtefactInvalide(
            f"{code} : maille declaree par les metadonnees {modele.maille!r}, "
            f"mailles du registre pour cette strategie {sorted(mailles_registre)}"
        )


def _objectif_du_booster(booster: lgb.Booster) -> str | None:
    """Objectif restitue par LightGBM, ou ``None`` s'il ne l'est pas.

    Le controle E est conditionne a « si cette information est accessible de
    maniere fiable » : selon la version et la maniere dont le modele a ete
    sauve, ``booster.params`` peut etre vide apres un chargement depuis
    fichier. On tente alors le `dump_model`, limite a un arbre pour ne pas
    serialiser les 1100. Un objectif introuvable n'est pas une erreur — un
    objectif DIFFERENT en est une.
    """
    objectif = booster.params.get("objective")
    if objectif:
        return str(objectif)
    try:
        return str(booster.dump_model(num_iteration=1)["objective"])
    except Exception:  # noqa: BLE001 — l'absence d'information n'est pas un echec
        return None


__all__ = [
    "ArtefactInvalide",
    "ModeleCharge",
    "SUFFIXE_METADONNEES",
    "charger_modele",
    "chemin_metadonnees",
    "valider_modele",
]
