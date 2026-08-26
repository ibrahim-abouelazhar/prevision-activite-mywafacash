"""Chargement et validation des deux artefacts LightGBM (etape P3).

Ces tests ne REENTRAINENT rien, n'ecrivent aucun modele et ne lisent aucune
donnee historique. Ils lisent les deux artefacts livres, en lecture seule, et
verifient qu'ils sont bien ceux que le registre attend.

Le mode de defaillance vise est unique et silencieux : les deux fichiers ont
le meme format, le meme objectif, le meme code d'entrainement. Les permuter ne
produirait aucune erreur a l'execution — seulement des previsions fausses. Les
tests d'identite (permutation, maille, produits) sont donc le coeur de ce
fichier, et non un complement.

Les artefacts falsifies necessaires aux cas d'erreur sont ecrits dans le
`tmp_path` de pytest, jamais dans `models/`.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest

from src.inference.modeles import (
    ArtefactInvalide,
    ModeleCharge,
    charger_modele,
    chemin_metadonnees,
    valider_modele,
)
from src.inference.predictor import Predicteur
from src.models import routage as R
from src.models.routage import MODELES_ATTENDUS, charger_registre

RACINE = Path(__file__).resolve().parents[1]

#: Les deux strategies ML, lues au registre et non recopiees : si une
#: troisieme apparaissait un jour, ces tests la couvriraient d'office.
STRATEGIES_ML = sorted(MODELES_ATTENDUS)


@pytest.fixture(scope="module")
def registre():
    """Registre reel, charge une fois pour tout le module."""
    return charger_registre()


@pytest.fixture(scope="module")
def modeles(registre) -> dict[str, ModeleCharge]:
    """Les deux artefacts, charges une seule fois pour tout le module.

    La portee `module` est deliberee : relire 1100 arbres a chaque test
    couterait sans rien prouver de plus. Les tests qui doivent observer un
    CHARGEMENT construisent leur propre predicteur.
    """
    return {code: charger_modele(code, entrees=registre) for code in STRATEGIES_ML}


# ----------------------------------------------------------------------
# 1-2. Chargement des deux artefacts
# ----------------------------------------------------------------------


@pytest.mark.parametrize("code", STRATEGIES_ML)
def test_chargement_de_chaque_artefact(modeles, code):
    """Chaque strategie ML charge un Booster exploitable."""
    modele = modeles[code]
    assert isinstance(modele.booster, lgb.Booster)
    assert modele.strategie_code == code
    assert modele.chemin.is_file()
    assert modele.booster.num_trees() > 0


def test_les_deux_artefacts_sont_des_fichiers_distincts(modeles):
    """Verrou elementaire : deux strategies, deux fichiers."""
    chemins = {code: modeles[code].chemin for code in STRATEGIES_ML}
    assert len(set(chemins.values())) == len(chemins), chemins


# ----------------------------------------------------------------------
# 3-4. Fichier absent, fichier illisible
# ----------------------------------------------------------------------


def test_artefact_absent_leve_explicitement(tmp_path, registre):
    """Un artefact manquant leve : il n'est jamais absorbe en prevision nulle."""
    with pytest.raises(ArtefactInvalide, match="introuvable"):
        charger_modele("lgbm_15min", entrees=registre, racine=tmp_path)


def test_metadonnees_absentes_levent(tmp_path, registre):
    """Un artefact sans metadonnees ne peut pas etre identifie : on refuse."""
    cible = tmp_path / MODELES_ATTENDUS["lgbm_15min"]
    cible.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(RACINE / MODELES_ATTENDUS["lgbm_15min"], cible)

    with pytest.raises(ArtefactInvalide, match="metadonnees introuvables"):
        charger_modele("lgbm_15min", entrees=registre, racine=tmp_path)


def test_artefact_illisible_leve_explicitement(tmp_path, registre):
    """Un fichier present mais non parsable par LightGBM leve, sans trace muette."""
    cible = tmp_path / MODELES_ATTENDUS["lgbm_15min"]
    cible.parent.mkdir(parents=True, exist_ok=True)
    cible.write_text("ceci n'est pas un modele LightGBM\n", encoding="utf-8")
    shutil.copy(
        chemin_metadonnees(RACINE / MODELES_ATTENDUS["lgbm_15min"]),
        chemin_metadonnees(cible),
    )

    with pytest.raises(ArtefactInvalide, match="illisible ou incompatible"):
        charger_modele("lgbm_15min", entrees=registre, racine=tmp_path)


def test_metadonnees_illisibles_levent(tmp_path, registre):
    """Un JSON de metadonnees casse leve, il n'est pas ignore."""
    cible = tmp_path / MODELES_ATTENDUS["lgbm_heure"]
    cible.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(RACINE / MODELES_ATTENDUS["lgbm_heure"], cible)
    chemin_metadonnees(cible).write_text("{ pas du json", encoding="utf-8")

    with pytest.raises(ArtefactInvalide, match="illisibles"):
        charger_modele("lgbm_heure", entrees=registre, racine=tmp_path)


def test_strategie_sans_artefact_est_refusee(registre):
    """Demander l'artefact d'une regle gelee est une erreur d'appel, pas un cas metier."""
    for code in sorted(R.STRATEGIES_PAR_REGLE) + ["aucune"]:
        with pytest.raises(ArtefactInvalide, match="aucun artefact ML"):
            charger_modele(code, entrees=registre)


# ----------------------------------------------------------------------
# 5-7. Features : nombre, noms, ordre
# ----------------------------------------------------------------------


@pytest.mark.parametrize("code", STRATEGIES_ML)
def test_nombre_de_features_conforme(modeles, code):
    """Le Booster porte exactement le nombre de features declare."""
    modele = modeles[code]
    assert modele.booster.num_feature() == modele.metadonnees["n_features"]
    assert len(modele.features) == modele.metadonnees["n_features"]


@pytest.mark.parametrize("code", STRATEGIES_ML)
def test_noms_de_features_conformes(modeles, code):
    """Les noms du Booster et ceux des metadonnees forment le meme ensemble."""
    modele = modeles[code]
    assert set(modele.booster.feature_name()) == set(modele.features)


@pytest.mark.parametrize("code", STRATEGIES_ML)
def test_ordre_des_features_conforme(modeles, code):
    """L'ORDRE est identique, position par position.

    Distinct du test precedent a dessein : LightGBM predit sur des positions.
    Une permutation passerait la comparaison d'ensembles et donnerait des
    previsions fausses sans lever la moindre erreur.
    """
    modele = modeles[code]
    assert list(modele.booster.feature_name()) == modele.features


def test_les_deux_contrats_de_features_different(modeles):
    """15 min et heure n'ont pas le meme contrat : c'est ce qui les distingue."""
    quinze = modeles["lgbm_15min"]
    heure = modeles["lgbm_heure"]
    assert quinze.features != heure.features
    assert len(quinze.features) != len(heure.features)


def test_ordre_permute_est_detecte(modeles, registre):
    """Une permutation de deux colonnes doit etre REFUSEE, pas absorbee.

    On ne touche pas au fichier livre : on construit un `ModeleCharge` dont
    les metadonnees portent deux features echangees, et on verifie que la
    validation le voit. C'est le controle qui garantit que le test d'ordre
    ci-dessus n'est pas vacuellement vrai.
    """
    modele = modeles["lgbm_15min"]
    features = list(modele.features)
    features[3], features[4] = features[4], features[3]

    falsifie = ModeleCharge(
        strategie_code=modele.strategie_code,
        chemin=modele.chemin,
        booster=modele.booster,
        metadonnees={**modele.metadonnees, "features": features},
    )
    with pytest.raises(ArtefactInvalide, match="ORDRE different"):
        valider_modele(falsifie, entrees=registre)


def test_feature_manquante_est_detectee(modeles, registre):
    """Un nom de feature different, a nombre constant, est refuse."""
    modele = modeles["lgbm_heure"]
    features = list(modele.features)
    features[-1] = "colonne_qui_nexiste_pas"

    falsifie = ModeleCharge(
        strategie_code=modele.strategie_code,
        chemin=modele.chemin,
        booster=modele.booster,
        metadonnees={**modele.metadonnees, "features": features},
    )
    with pytest.raises(ArtefactInvalide, match="differentes des metadonnees"):
        valider_modele(falsifie, entrees=registre)


# ----------------------------------------------------------------------
# Objectif et maille
# ----------------------------------------------------------------------


@pytest.mark.parametrize("code", STRATEGIES_ML)
def test_objectif_conforme(modeles, code):
    """L'objectif declare est celui du Booster (poisson pour les deux modeles)."""
    modele = modeles[code]
    assert modele.objectif == "poisson"
    # Ne leve pas : la coherence est un des controles de `valider_modele`.
    valider_modele(modele, entrees=charger_registre())


def test_objectif_divergent_est_detecte(modeles, registre):
    """Des metadonnees annoncant un autre objectif que le Booster sont refusees."""
    modele = modeles["lgbm_15min"]
    falsifie = ModeleCharge(
        strategie_code=modele.strategie_code,
        chemin=modele.chemin,
        booster=modele.booster,
        metadonnees={**modele.metadonnees, "objective": "tweedie"},
    )
    with pytest.raises(ArtefactInvalide, match="objectif"):
        valider_modele(falsifie, entrees=registre)


def test_maille_de_chaque_modele(modeles):
    """Chaque artefact declare la maille de sa strategie."""
    assert modeles["lgbm_15min"].maille == "15min"
    assert modeles["lgbm_heure"].maille == "heure"


# ----------------------------------------------------------------------
# 8. Association strategie -> artefact, et croisement sur les produits
# ----------------------------------------------------------------------


@pytest.mark.parametrize("code", STRATEGIES_ML)
def test_association_strategie_fichier_vient_du_registre(modeles, code):
    """Le fichier charge est celui que le registre declare, sans table parallele."""
    assert modeles[code].chemin == RACINE / MODELES_ATTENDUS[code]


@pytest.mark.parametrize("code", STRATEGIES_ML)
def test_produits_du_modele_sont_ceux_du_registre(modeles, code, registre):
    """Les produits entraines sont EXACTEMENT ceux que le registre route ici.

    La liste attendue est derivee du YAML, jamais recopiee : c'est ce qui
    relie l'artefact au registre sans creer de troisieme source de verite.
    """
    attendus = {nom for nom, e in registre.items() if e.strategie_code == code}
    assert modeles[code].produits == attendus


def test_repartition_13_et_5(modeles, registre):
    """Les comptages annonces par P2, verifies cote artefacts.

    Ils sont recalcules depuis le registre puis confrontes aux metadonnees :
    le test echoue si l'une des deux sources bouge sans l'autre.
    """
    depuis_registre = {
        code: sum(1 for e in registre.values() if e.strategie_code == code)
        for code in STRATEGIES_ML
    }
    assert depuis_registre == {"lgbm_15min": 13, "lgbm_heure": 5}
    assert len(modeles["lgbm_15min"].produits) == 13
    assert len(modeles["lgbm_heure"].produits) == 5


def test_les_deux_modeles_ne_partagent_aucun_produit(modeles):
    """Un produit est servi par un seul des deux modeles, jamais par les deux."""
    assert not (modeles["lgbm_15min"].produits & modeles["lgbm_heure"].produits)


def test_modalites_produit_de_l_artefact_correspondent_au_registre(modeles, registre):
    """Controle d'identite lu DANS le fichier, pas dans son JSON.

    LightGBM conserve les modalites du `dtype` categoriel vues a
    l'entrainement. Elles ne peuvent pas etre falsifiees en editant les
    metadonnees : c'est le controle qui ferme le scenario « les deux artefacts
    ET leurs deux JSON ont ete permutes ensemble ».
    """
    for code in STRATEGIES_ML:
        attendus = {nom for nom, e in registre.items() if e.strategie_code == code}
        assert set(modeles[code].modalites_apprises()["produit"]) == attendus


def test_permutation_des_deux_artefacts_est_detectee(tmp_path, registre):
    """Le scenario redoute : `final_heure.txt` livre sous le nom du 15 min.

    Chaque artefact est copie a la place de l'autre, en conservant les
    metadonnees d'origine de chaque emplacement. Le chargement DOIT echouer
    des deux cotes — sans ce controle, les previsions seraient calculees sur
    les mauvaises colonnes, silencieusement.
    """
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)
    for code, autre in (("lgbm_15min", "lgbm_heure"), ("lgbm_heure", "lgbm_15min")):
        # Artefact de l'autre strategie, metadonnees de celle-ci.
        shutil.copy(RACINE / MODELES_ATTENDUS[autre], tmp_path / MODELES_ATTENDUS[code])
        shutil.copy(
            chemin_metadonnees(RACINE / MODELES_ATTENDUS[code]),
            chemin_metadonnees(tmp_path / MODELES_ATTENDUS[code]),
        )

    for code in STRATEGIES_ML:
        with pytest.raises(ArtefactInvalide):
            charger_modele(code, entrees=registre, racine=tmp_path)


def test_produits_incoherents_avec_le_registre_sont_detectes(modeles, registre):
    """Un modele entraine sur un autre perimetre que celui du registre est refuse."""
    modele = modeles["lgbm_heure"]
    produits = sorted(modele.produits)[:-1]

    falsifie = ModeleCharge(
        strategie_code=modele.strategie_code,
        chemin=modele.chemin,
        booster=modele.booster,
        metadonnees={**modele.metadonnees, "produits": produits},
    )
    with pytest.raises(ArtefactInvalide, match="route"):
        valider_modele(falsifie, entrees=registre)


def test_metadonnees_incompletes_sont_detectees(modeles, registre):
    """Une cle obligatoire absente des metadonnees leve, elle n'est pas devinee."""
    modele = modeles["lgbm_15min"]
    ampute = {k: v for k, v in modele.metadonnees.items() if k != "maille"}
    falsifie = ModeleCharge(
        strategie_code=modele.strategie_code,
        chemin=modele.chemin,
        booster=modele.booster,
        metadonnees=ampute,
    )
    with pytest.raises(ArtefactInvalide, match="incompletes"):
        valider_modele(falsifie, entrees=registre)


# ----------------------------------------------------------------------
# 9. Controle de vie : le Booster est appelable
# ----------------------------------------------------------------------


@pytest.mark.parametrize("code", STRATEGIES_ML)
def test_controle_de_vie_rend_un_reel_fini(modeles, code):
    """Le Booster accepte un vecteur SYNTHETIQUE conforme et rend un nombre.

    Ce n'est PAS une evaluation : le vecteur est fait de zeros et de la
    premiere modalite categorielle apprise, aucune donnee reelle n'entre ici,
    et la valeur obtenue n'est ni comparee, ni publiee. Le seul fait verifie
    est que l'appel aboutit.
    """
    valeur = modeles[code].controle_de_vie()
    assert isinstance(valeur, float)
    assert np.isfinite(valeur)


@pytest.mark.parametrize("code", STRATEGIES_ML)
def test_vecteur_synthetique_respecte_le_contrat(modeles, code):
    """Le vecteur de sanity a les bonnes colonnes, dans le bon ordre.

    Et ses colonnes categorielles portent les modalites de l'entrainement :
    c'est la convention que LightGBM exige (il refuse un appel dont les
    niveaux categoriels ne sont pas ceux appris) et que P5 devra respecter.
    """
    modele = modeles[code]
    vecteur = modele.vecteur_synthetique()

    assert list(vecteur.columns) == modele.features
    assert len(vecteur) == 1
    for colonne, modalites in modele.modalites_apprises().items():
        assert str(vecteur[colonne].dtype) == "category"
        assert list(vecteur[colonne].cat.categories) == list(modalites)


# ----------------------------------------------------------------------
# 9-11. Politique de chargement dans le Predicteur
# ----------------------------------------------------------------------


def test_construire_un_predicteur_ne_charge_aucun_artefact(registre):
    """Le chargement est paresseux : construire l'objet ne lit aucun fichier."""
    assert Predicteur(entrees=registre).modeles_charges() == {}


def test_produits_hors_perimetre_ne_chargent_aucun_modele(registre):
    """Les 25 produits en strategie `aucune` ne declenchent aucun chargement."""
    predicteur = Predicteur(entrees=registre)
    hors_perimetre = [n for n, e in registre.items() if e.strategie_code == "aucune"]
    assert len(hors_perimetre) == 25

    for produit in hors_perimetre:
        assert predicteur.modele_du_produit(produit) is None
    assert predicteur.modeles_charges() == {}


def test_regles_classe_2_ne_chargent_aucun_modele(registre):
    """Les trois regles gelees n'ont pas besoin d'artefact ML, et n'en lisent pas."""
    predicteur = Predicteur(entrees=registre)
    par_regle = [
        n for n, e in registre.items() if e.strategie_code in R.STRATEGIES_PAR_REGLE
    ]
    assert len(par_regle) == 3

    for produit in par_regle:
        assert predicteur.modele_du_produit(produit) is None
    assert predicteur.modeles_charges() == {}


def test_un_produit_15min_ne_charge_que_le_modele_15min(registre):
    """Servir un produit 15 min ne lit pas l'artefact horaire."""
    predicteur = Predicteur(entrees=registre)
    produit = next(n for n, e in registre.items() if e.strategie_code == "lgbm_15min")

    modele = predicteur.modele_du_produit(produit)
    assert modele.strategie_code == "lgbm_15min"
    assert modele.chemin.name == "final_15min.txt"
    assert sorted(predicteur.modeles_charges()) == ["lgbm_15min"]


def test_un_produit_horaire_ne_charge_que_le_modele_horaire(registre):
    """Reciproque : servir un produit horaire ne lit pas l'artefact 15 min."""
    predicteur = Predicteur(entrees=registre)
    produit = next(n for n, e in registre.items() if e.strategie_code == "lgbm_heure")

    modele = predicteur.modele_du_produit(produit)
    assert modele.strategie_code == "lgbm_heure"
    assert modele.chemin.name == "final_heure.txt"
    assert sorted(predicteur.modeles_charges()) == ["lgbm_heure"]


def test_chaque_produit_ml_recoit_le_modele_de_sa_maille(registre):
    """Sur les 18 produits ML, aucun ne recoit l'artefact de l'autre maille.

    Le parcours est exhaustif et derive du registre : c'est le test qui
    interdit qu'un produit 15 min soit servi par `final_heure.txt`.
    """
    predicteur = Predicteur(entrees=registre)
    vus = 0
    for produit, entree in registre.items():
        if not entree.est_ml:
            continue
        vus += 1
        modele = predicteur.modele_du_produit(produit)
        assert modele.strategie_code == entree.strategie_code
        assert modele.chemin.name == Path(entree.modele).name
        assert modele.maille == entree.maille
        assert produit in modele.produits
    assert vus == 18


def test_chargement_au_plus_une_fois_par_instance(registre, monkeypatch):
    """Un artefact est lu une fois et une seule, quelle que soit la sollicitation.

    Le compteur est pose sur le constructeur de `lightgbm.Booster` : c'est le
    seul point ou un fichier est reellement relu. Propriete indispensable au
    batch de P6, ou le meme modele sert des milliers de creneaux.
    """
    import src.inference.modeles as M

    lectures = []
    booster_reel = M.lgb.Booster

    def booster_compte(*args, **kwargs):
        lectures.append(kwargs.get("model_file", args[0] if args else None))
        return booster_reel(*args, **kwargs)

    monkeypatch.setattr(M.lgb, "Booster", booster_compte)

    predicteur = Predicteur(entrees=registre)
    produits_ml = [n for n, e in registre.items() if e.est_ml]
    for _ in range(3):
        for produit in produits_ml:
            predicteur.modele_du_produit(produit)
    predicteur.precharger_modeles()

    assert len(lectures) == 2, lectures
    assert len(set(lectures)) == 2


def test_le_meme_objet_est_rendu_a_chaque_appel(registre):
    """Identite, et pas seulement egalite : c'est le meme Booster en memoire."""
    predicteur = Predicteur(entrees=registre)
    premier = predicteur.modele_pour("lgbm_15min")
    second = predicteur.modele_pour("lgbm_15min")
    assert premier is second
    assert premier.booster is second.booster


def test_deux_predicteurs_ont_des_caches_independants(registre):
    """Le cache est porte par l'instance, jamais par le module."""
    a = Predicteur(entrees=registre)
    a.modele_pour("lgbm_heure")
    assert Predicteur(entrees=registre).modeles_charges() == {}


def test_precharger_charge_exactement_les_deux_artefacts(registre):
    """Le prechargement de tete de batch couvre les deux strategies ML, et elles seules."""
    charges = Predicteur(entrees=registre).precharger_modeles()
    assert sorted(charges) == STRATEGIES_ML


# ----------------------------------------------------------------------
# 10. Hierarchie d'erreurs
# ----------------------------------------------------------------------


def test_artefact_invalide_est_une_erreur_de_prediction():
    """`ArtefactInvalide` s'inscrit dans la hierarchie P1, tout en restant specifique."""
    from src.inference.exceptions import PredictionError

    assert issubclass(ArtefactInvalide, PredictionError)
    assert ArtefactInvalide is not PredictionError


def test_une_erreur_d_artefact_ne_devient_jamais_une_prevision(tmp_path, registre):
    """Le point non negociable : un artefact absent leve, il ne rend pas 0.

    Aucun chemin du chargeur ne doit produire une valeur de remplacement ni un
    statut `ok`. On le verifie sur le cas le plus tentant a rattraper.
    """
    with pytest.raises(ArtefactInvalide):
        charger_modele("lgbm_heure", entrees=registre, racine=tmp_path)


# ----------------------------------------------------------------------
# Non-regression : les artefacts livres ne sont pas modifies
# ----------------------------------------------------------------------


def test_le_sha256_de_l_artefact_horaire_est_inchange(modeles):
    """L'artefact horaire porte son condensat de gel : il doit encore correspondre.

    Le JSON du modele horaire declare un `artefact.sha256` calcule avant
    l'ouverture du test scelle. Le verifier ici transforme P3 en garde-fou :
    toute reecriture du fichier livre ferait echouer ce test.

    Le modele 15 min ne porte pas de bloc `artefact` dans ses metadonnees ; il
    n'y a donc rien a confronter de ce cote, et le test le signale plutot que
    de l'inventer.
    """
    import hashlib

    modele = modeles["lgbm_heure"]
    attendu = modele.metadonnees["artefact"]["sha256"]
    obtenu = hashlib.sha256(modele.chemin.read_bytes()).hexdigest()
    assert obtenu == attendu

    assert "artefact" not in modeles["lgbm_15min"].metadonnees, (
        "le modele 15 min porte desormais un bloc `artefact` : ce test doit "
        "etre etendu pour verifier aussi son condensat"
    )


@pytest.mark.parametrize("code", STRATEGIES_ML)
def test_les_metadonnees_ne_sont_pas_modifiees(modeles, code):
    """Le chargeur lit les metadonnees, il ne les reecrit pas."""
    modele = modeles[code]
    sur_disque = json.loads(
        chemin_metadonnees(modele.chemin).read_text(encoding="utf-8")
    )
    assert modele.metadonnees == sur_disque
