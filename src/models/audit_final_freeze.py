"""Audit de GEL des modeles finaux A et C — controle de conformite seul.

    python -m src.models.audit_final_freeze

CE MODULE NE FAIT RIEN D'AUTRE QUE CONSTATER
---------------------------------------------
Il n'entraine aucun modele, n'ouvre pas le test scelle, ne modifie aucun
artefact et ne corrige aucune anomalie. Il lit des fichiers deja ecrits, les
confronte entre eux, et renvoie un verdict GO / NO-GO.

Une anomalie n'est donc jamais reparee : elle est REMONTEE, et la decision
appartient a l'humain. C'est la raison d'etre d'un audit de gel — un audit qui
corrige ce qu'il trouve ne prouve plus rien sur l'etat dans lequel le modele a
ete livre.

POURQUOI RELIRE LE BOOSTER PLUTOT QUE CROIRE LES METADONNEES
-------------------------------------------------------------
Les metadonnees sont ecrites PAR le pipeline d'entrainement : elles disent ce
que le pipeline croyait faire. Le nombre d'arbres, le nombre de variables et
leur ORDRE sont donc relus dans l'artefact LightGBM lui-meme, qui dit ce qui a
reellement ete produit. Les deux sources ne peuvent se confirmer que si elles
sont independantes.

CE QUI N'EST PAS AUDITE ICI
----------------------------
Aucune metrique, sur aucun jeu. L'audit ne charge ni le test, ni meme le
developpement : verifier que ``max(train) < min(test)`` se fait sur les DATES
declarees et la frontiere de ``config.yaml``, sans lire une seule observation.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

RACINE = Path(__file__).resolve().parents[2]

CHEMIN_CONFIG = RACINE / "config" / "config.yaml"

# Les deux modeles finaux, decrits par ce que chacun DOIT etre. Ces valeurs sont
# celles des decisions D-065 (modele A) et D-067 (modele C) : elles sont ecrites
# ici pour etre CONFRONTEES aux artefacts, jamais pour les produire.
ATTENDUS: dict[str, dict] = {
    "A": {
        "modele": RACINE / "models" / "final_15min.txt",
        "metadonnees": RACINE / "models" / "final_15min_metadonnees.json",
        "maille": "15min",
        "n_produits": 13,
        "n_features": 47,
        "num_iterations": 1100,
        "objective": "poisson",
        "seed": 42,
        "decision": "D-065",
        # Le condensat de A n'est pas dans ses metadonnees : il figure, TRONQUE,
        # dans son rapport d'evaluation. La comparaison se fait donc sur prefixe.
        "rapport_hash": RACINE / "reports" / "evaluation_finale_15min.md",
    },
    "C": {
        "modele": RACINE / "models" / "final_heure.txt",
        "metadonnees": RACINE / "models" / "final_heure_metadonnees.json",
        "maille": "heure",
        "n_produits": 5,
        "n_features": 43,
        "num_iterations": 300,
        "objective": "poisson",
        "seed": 42,
        "decision": "D-067",
        "rapport_hash": RACINE / "reports" / "entrainement_final_heure.md",
    },
}

# Hyperparametres d'apprentissage figes, communs aux deux modeles : ils viennent
# de `modele_lgbm` et D-061 a ecarte les valeurs Optuna.
HYPERPARAMETRES_ATTENDUS = {
    "objective": "poisson",
    "metric": "l1",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": 42,
}

# Motifs de variables ECARTEES par les experiences precedentes. Aucune ne doit
# reapparaitre dans un modele final : leur presence signalerait qu'une variante
# abandonnee a ete reprise par accident.
MOTIFS_REJETES: tuple[str, ...] = ("ratio", "delta_", "_x_", "tweedie")

# Appels qui ouvriraient le test. Recherches TEXTUELLEMENT dans le pipeline de C.
APPELS_TEST_INTERDITS: tuple[str, ...] = (
    "charger_test(",
    "je_confirme_evaluation_finale",
    "echantillon == 'test'",
    'echantillon == "test"',
)


@dataclass
class Constat:
    """Un controle et son resultat. ``ok=False`` bloque le GO."""

    check: str
    libelle: str
    ok: bool
    detail: str = ""


@dataclass
class Rapport:
    """Ensemble des constats et verdict global."""

    constats: list[Constat] = field(default_factory=list)

    def ajouter(self, check: str, libelle: str, ok: bool, detail: str = "") -> None:
        self.constats.append(Constat(check, libelle, ok, detail))

    @property
    def anomalies(self) -> list[Constat]:
        return [c for c in self.constats if not c.ok]

    @property
    def verdict(self) -> str:
        return "GO" if not self.anomalies else "NO-GO"


def sha256_fichier(chemin: Path) -> str:
    """Condensat SHA-256 du fichier, lu par blocs."""
    condensat = hashlib.sha256()
    with open(chemin, "rb") as fichier:
        for bloc in iter(lambda: fichier.read(1 << 20), b""):
            condensat.update(bloc)
    return condensat.hexdigest()


def charger_metadonnees(chemin: Path) -> dict:
    return json.loads(chemin.read_text(encoding="utf-8"))


def lire_booster(chemin: Path):
    """Relit l'artefact LightGBM — source INDEPENDANTE des metadonnees."""
    import lightgbm as lgb

    return lgb.Booster(model_file=str(chemin))


# --- Controles ---------------------------------------------------------------


def check_artefacts(rapport: Rapport) -> None:
    """CHECK 7 — presence des fichiers necessaires a l'evaluation."""
    for tag, attendu in ATTENDUS.items():
        for cle in ("modele", "metadonnees"):
            chemin = attendu[cle]
            rapport.ajouter(
                "artefacts",
                f"{tag} — {cle} present ({chemin.name})",
                chemin.exists(),
                str(chemin),
            )
    for chemin in (
        CHEMIN_CONFIG,
        RACINE / "docs" / "decisions.md",
        RACINE / "src" / "models" / "run_final_heure.py",
        RACINE / "src" / "models" / "evaluate_final.py",
    ):
        rapport.ajouter(
            "artefacts", f"presence {chemin.name}", chemin.exists(), str(chemin)
        )


def check_sha256(rapport: Rapport) -> dict[str, str]:
    """CHECK 1 — condensat courant confronte au condensat enregistre.

    Pour C le condensat est dans les metadonnees (comparaison exacte). Pour A il
    n'y figure pas ; il est cherche, TRONQUE, dans son rapport d'evaluation, et
    la comparaison porte alors sur le prefixe reellement publie.
    """
    hashes: dict[str, str] = {}
    for tag, attendu in ATTENDUS.items():
        chemin = attendu["modele"]
        if not chemin.exists():
            rapport.ajouter("sha256", f"{tag} — artefact absent", False, str(chemin))
            continue
        courant = sha256_fichier(chemin)
        hashes[tag] = courant

        meta = charger_metadonnees(attendu["metadonnees"])
        enregistre = meta.get("artefact", {}).get("sha256")

        if enregistre:
            rapport.ajouter(
                "sha256",
                f"{tag} — condensat metadonnees identique",
                enregistre == courant,
                f"courant {courant} / enregistre {enregistre}",
            )
            continue

        # Repli : le condensat publie dans le rapport, eventuellement tronque.
        rapporte = attendu.get("rapport_hash")
        texte = rapporte.read_text(encoding="utf-8") if rapporte and rapporte.exists() else ""
        prefixe = courant[:32]
        trouve = prefixe in texte
        rapport.ajouter(
            "sha256",
            f"{tag} — condensat retrouve dans {rapporte.name if rapporte else 'aucun rapport'}",
            trouve,
            (
                f"pas de sha256 dans les metadonnees ; prefixe {prefixe}… "
                f"{'retrouve' if trouve else 'INTROUVABLE'} dans le rapport"
            ),
        )
    return hashes


def check_features(rapport: Rapport) -> None:
    """CHECK 2 — noms, ORDRE et effectif, metadonnees contre booster."""
    for tag, attendu in ATTENDUS.items():
        if not attendu["modele"].exists():
            continue
        meta = charger_metadonnees(attendu["metadonnees"])
        booster = lire_booster(attendu["modele"])
        du_modele = list(booster.feature_name())
        des_meta = list(meta["features"])

        rapport.ajouter(
            "features",
            f"{tag} — effectif = {attendu['n_features']}",
            len(des_meta) == attendu["n_features"] == booster.num_feature(),
            f"metadonnees {len(des_meta)}, booster {booster.num_feature()}",
        )
        rapport.ajouter(
            "features",
            f"{tag} — ordre metadonnees == ordre booster",
            du_modele == des_meta,
            "identique" if du_modele == des_meta else f"1er ecart : {
                next((f'rang {i}: {a} vs {b}' for i, (a, b) in enumerate(zip(des_meta, du_modele)) if a != b), 'longueurs differentes')
            }",
        )
        rapport.ajouter(
            "features",
            f"{tag} — aucun doublon",
            len(set(des_meta)) == len(des_meta),
            "",
        )
        suspectes = [
            f for f in des_meta if any(motif in f for motif in MOTIFS_REJETES)
        ]
        rapport.ajouter(
            "features",
            f"{tag} — aucune variable ecartee reintroduite",
            not suspectes,
            f"suspectes : {suspectes}" if suspectes else "aucune",
        )


def check_hyperparametres(rapport: Rapport, config: dict) -> None:
    """CHECK 3 — hyperparametres : metadonnees contre configuration figee."""
    for tag, attendu in ATTENDUS.items():
        if not attendu["metadonnees"].exists():
            continue
        meta = charger_metadonnees(attendu["metadonnees"])
        hp = meta.get("hyperparametres", {})
        for cle, valeur in HYPERPARAMETRES_ATTENDUS.items():
            obtenu = hp.get(cle, "<absent>")
            rapport.ajouter(
                "hyperparametres",
                f"{tag} — {cle} = {valeur}",
                obtenu == valeur,
                f"obtenu {obtenu!r}",
            )
        rapport.ajouter(
            "hyperparametres",
            f"{tag} — objective = {attendu['objective']}",
            meta.get("objective") == attendu["objective"],
            f"obtenu {meta.get('objective')!r}",
        )
        rapport.ajouter(
            "hyperparametres",
            f"{tag} — arret anticipe desactive",
            meta.get("early_stopping") is False,
            f"obtenu {meta.get('early_stopping')!r}",
        )
        residus = [
            c
            for c in ("early_stopping_round", "early_stopping_rounds", "n_iter_no_change")
            if c in hp
        ]
        rapport.ajouter(
            "hyperparametres",
            f"{tag} — aucun residu d'arret anticipe dans les parametres",
            not residus,
            f"residus : {residus}" if residus else "aucun",
        )

    # La configuration de C doit dire la meme chose que sa decision.
    bloc = config.get("modele_final_heure", {})
    for cle, valeur in (
        ("maille", "heure"),
        ("num_iterations", 300),
        ("early_stopping", False),
        ("objective", "poisson"),
        ("metric", "l1"),
    ):
        rapport.ajouter(
            "hyperparametres",
            f"config modele_final_heure.{cle} = {valeur!r}",
            bloc.get(cle) == valeur,
            f"obtenu {bloc.get(cle)!r}",
        )


def check_arbres(rapport: Rapport) -> None:
    """CHECK 4 — nombre d'arbres RELU dans le booster, pas dans les metadonnees."""
    for tag, attendu in ATTENDUS.items():
        if not attendu["modele"].exists():
            continue
        meta = charger_metadonnees(attendu["metadonnees"])
        booster = lire_booster(attendu["modele"])
        reels = int(booster.num_trees())
        rapport.ajouter(
            "arbres",
            f"{tag} — {attendu['num_iterations']} arbres dans l'artefact",
            reels == attendu["num_iterations"] == int(meta.get("arbres_construits", -1)),
            f"booster {reels}, metadonnees {meta.get('arbres_construits')}, "
            f"attendu {attendu['num_iterations']}",
        )
        objectif_booster = booster.dump_model().get("objective", "")
        rapport.ajouter(
            "arbres",
            f"{tag} — objective du booster = poisson",
            "poisson" in str(objectif_booster),
            f"obtenu {objectif_booster!r}",
        )


def check_dates(rapport: Rapport, config: dict) -> None:
    """CHECK 5 — frontiere train/test, SANS lire une seule observation de test."""
    debut_test = str(config["decoupage"]["date_debut_test"])
    for tag, attendu in ATTENDUS.items():
        if not attendu["metadonnees"].exists():
            continue
        meta = charger_metadonnees(attendu["metadonnees"])
        periode = meta["periode_entrainement"]
        fin = str(periode["fin"])
        rapport.ajouter(
            "dates",
            f"{tag} — max(train) {fin} < debut test {debut_test}",
            fin < debut_test,
            f"train {periode['debut']} → {fin}, test des {debut_test}",
        )
        declare = str(meta.get("test_scelle", {}).get("date_debut_test", ""))
        rapport.ajouter(
            "dates",
            f"{tag} — frontiere des metadonnees == celle de config.yaml",
            declare == debut_test,
            f"metadonnees {declare!r}, config {debut_test!r}",
        )

    meta_c = charger_metadonnees(ATTENDUS["C"]["metadonnees"])
    rapport.ajouter(
        "dates",
        "C — periode d'entrainement 2025-01-08 → 2026-05-17",
        (
            str(meta_c["periode_entrainement"]["debut"]) == "2025-01-08"
            and str(meta_c["periode_entrainement"]["fin"]) == "2026-05-17"
        ),
        f"{meta_c['periode_entrainement']['debut']} → {meta_c['periode_entrainement']['fin']}",
    )


def check_absence_acces_test(rapport: Rapport) -> None:
    """CHECK 6 — controle STATIQUE : le pipeline de C n'ouvre jamais le test."""
    source = (RACINE / "src" / "models" / "run_final_heure.py").read_text(
        encoding="utf-8"
    )
    # On ignore les docstrings et commentaires : seul le CODE compte. On les
    # retire grossierement en ne gardant que les lignes non commentees, puis on
    # cherche les appels interdits.
    lignes_code = [
        ligne for ligne in source.splitlines() if not ligne.lstrip().startswith("#")
    ]
    code = "\n".join(lignes_code)

    for appel in APPELS_TEST_INTERDITS:
        # `charger_test(` peut apparaitre dans une docstring ; on exige donc
        # qu'il soit precede d'un point ou d'un espace de code, hors texte.
        present = appel in code and not _seulement_en_docstring(source, appel)
        rapport.ajouter(
            "acces_test",
            f"C — aucun appel {appel!r} dans le pipeline",
            not present,
            "absent" if not present else "PRESENT dans le code",
        )

    meta = charger_metadonnees(ATTENDUS["C"]["metadonnees"])
    rapport.ajouter(
        "acces_test",
        "C — metadonnees declarent test_ouvert = false",
        meta.get("test_scelle", {}).get("test_ouvert") is False,
        f"obtenu {meta.get('test_scelle', {}).get('test_ouvert')!r}",
    )


def _seulement_en_docstring(source: str, motif: str) -> bool:
    """Vrai si toutes les occurrences du motif sont dans une docstring.

    Heuristique volontairement conservatrice : en cas de doute, elle renvoie
    False, ce qui fait REMONTER l'occurrence. Un audit doit se tromper du cote
    du signalement, jamais du silence.
    """
    import ast

    try:
        arbre = ast.parse(source)
    except SyntaxError:
        return False

    en_docstring = 0
    for noeud in ast.walk(arbre):
        if isinstance(noeud, (ast.Module, ast.ClassDef, ast.FunctionDef)):
            doc = ast.get_docstring(noeud) or ""
            en_docstring += doc.count(motif)

    total = source.count(motif)
    return en_docstring >= total and total > 0


def check_metadonnees(rapport: Rapport, config: dict) -> None:
    """CHECK 8 — coherence globale metadonnees / artefact / decision."""
    for tag, attendu in ATTENDUS.items():
        if not attendu["metadonnees"].exists():
            continue
        meta = charger_metadonnees(attendu["metadonnees"])
        rapport.ajouter(
            "metadonnees",
            f"{tag} — maille = {attendu['maille']}",
            meta.get("maille") == attendu["maille"],
            f"obtenu {meta.get('maille')!r}",
        )
        rapport.ajouter(
            "metadonnees",
            f"{tag} — {attendu['n_produits']} produits",
            int(meta.get("n_produits", -1)) == attendu["n_produits"]
            and len(meta.get("produits", [])) == attendu["n_produits"],
            f"obtenu {meta.get('n_produits')}",
        )
        rapport.ajouter(
            "metadonnees",
            f"{tag} — num_iterations = {attendu['num_iterations']}",
            int(meta.get("num_iterations", -1)) == attendu["num_iterations"],
            f"obtenu {meta.get('num_iterations')}",
        )
        rapport.ajouter(
            "metadonnees",
            f"{tag} — graine = 42",
            int(meta.get("reproductibilite", {}).get("seed", -1)) == attendu["seed"],
            f"obtenu {meta.get('reproductibilite', {}).get('seed')}",
        )
        rapport.ajouter(
            "metadonnees",
            f"{tag} — categorielles natives (produit, regime_tarifaire)",
            list(meta.get("features_categorielles", []))
            == ["produit", "regime_tarifaire"],
            f"obtenu {meta.get('features_categorielles')}",
        )

    # Les 5 produits de C doivent se DEDUIRE de la configuration, jamais d'une
    # liste ecrite en dur : on verifie que les deux coincident.
    meta_c = charger_metadonnees(ATTENDUS["C"]["metadonnees"])
    par_produit = config.get("maille_prevision", {}).get("par_produit") or {}
    horaires = sorted(p for p, m in par_produit.items() if m == "heure")
    rapport.ajouter(
        "metadonnees",
        "C — les 5 produits coincident avec maille_prevision",
        horaires == sorted(meta_c.get("produits", [])),
        f"config {horaires}",
    )


def check_decisions(rapport: Rapport) -> None:
    """CHECK 10 — les decisions finales sont ecrites et arretees."""
    texte = (RACINE / "docs" / "decisions.md").read_text(encoding="utf-8")
    for decision in ("D-065", "D-067", "D-064", "D-061", "D-059"):
        rapport.ajouter(
            "decisions",
            f"{decision} presente dans docs/decisions.md",
            decision in texte,
            "",
        )
    bloc = texte.split("## D-067")[1] if "## D-067" in texte else ""
    rapport.ajouter(
        "decisions",
        "D-067 au statut arretee",
        "**Statut** : arrêtée" in bloc[:400],
        "",
    )


def check_chronologie(rapport: Rapport) -> None:
    """CHECK 12 — le gel precede l'ouverture du test.

    On ne peut pas prouver une chronologie par les seuls horodatages de fichier ;
    ce qui est verifiable, c'est qu'AUCUN rapport d'evaluation du test de C
    n'existe. Si le test avait ete ouvert puis le modele modifie, la trace de
    l'ouverture existerait — le projet journalise chaque appel.
    """
    evaluation_c = list((RACINE / "reports").glob("evaluation_finale_heure*.md"))
    rapport.ajouter(
        "chronologie",
        "C — aucun rapport d'evaluation du test scelle n'existe encore",
        not evaluation_c,
        f"trouves : {[p.name for p in evaluation_c]}" if evaluation_c else "aucun",
    )
    rapport.ajouter(
        "chronologie",
        "C — le rapport d'entrainement final existe (gel trace)",
        (RACINE / "reports" / "entrainement_final_heure.md").exists(),
        "",
    )


# --- Orchestration -----------------------------------------------------------


def auditer() -> Rapport:
    """Execute tous les controles et renvoie le rapport."""
    config = yaml.safe_load(CHEMIN_CONFIG.read_text(encoding="utf-8"))
    rapport = Rapport()

    check_artefacts(rapport)
    check_sha256(rapport)
    check_features(rapport)
    check_hyperparametres(rapport, config)
    check_arbres(rapport)
    check_dates(rapport, config)
    check_absence_acces_test(rapport)
    check_metadonnees(rapport, config)
    check_decisions(rapport)
    check_chronologie(rapport)

    return rapport


def main() -> Rapport:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rapport = auditer()

    par_check: dict[str, list[Constat]] = {}
    for constat in rapport.constats:
        par_check.setdefault(constat.check, []).append(constat)

    for check, constats in par_check.items():
        reussis = sum(1 for c in constats if c.ok)
        logger.info("\n[%s] %d/%d", check.upper(), reussis, len(constats))
        for constat in constats:
            if not constat.ok:
                logger.info("  ECHEC %s — %s", constat.libelle, constat.detail)

    logger.info(
        "\n%s\nVERDICT : %s (%d controles, %d anomalie(s))",
        "=" * 60,
        rapport.verdict,
        len(rapport.constats),
        len(rapport.anomalies),
    )
    if rapport.verdict == "GO":
        logger.info("GO — le modele C est pret pour l'evaluation finale.")
        logger.info("Le test N'EST PAS ouvert par ce module : etape separee.")
    return rapport


if __name__ == "__main__":
    main()
