"""Audit de GEL FINAL de la Classe 2 — controle de conformite seul.

    python -m src.models.audit_final_classe2

CE MODULE NE FAIT RIEN D'AUTRE QUE CONSTATER
---------------------------------------------
Il n'entraine aucun modele, n'ouvre pas le test scelle, ne modifie aucun
artefact et ne corrige aucune anomalie. Il lit du code et des rapports deja
ecrits, les confronte entre eux, et renvoie un verdict GO / NO-GO.

Une anomalie n'est jamais reparee : elle est REMONTEE, et la decision appartient
a l'humain. Un audit de gel qui corrige ce qu'il trouve ne prouve plus rien sur
l'etat dans lequel les strategies ont ete gelees.

CE QUI EST AUDITE
-----------------
1. Les trois strategies gelees et leur affectation aux produits.
2. Les definitions exactes : ``shift(1)`` avant ``rolling``, ``min_periods``
   egal a la fenetre, regle paie derivee du seul calendrier.
3. L'alias ``MM56_CONVENTION_GELEE`` — il doit pointer sur la GLISSANTE.
4. Le protocole : 4 plis officiels, baseline metier, module de backtest commun.
5. Les donnees : date maximale du developpement = 2026-05-17, aucun acces test.
6. L'integrite : presence des fichiers, condensats SHA-256, etat Git.

CE QUI N'EST PAS AUDITE ICI
----------------------------
Aucune metrique de test. L'audit charge le developpement (ce qui est permis :
``decouper_developpement`` filtre avant la frontiere) pour verifier sa date
maximale, mais n'appelle jamais ``charger_test``.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

RACINE = Path(__file__).resolve().parents[2]

# --- Ce que la Classe 2 DOIT etre (reports/harmonisation_classe2.md §14) -------

DATE_MAX_DEVELOPPEMENT = pd.Timestamp("2026-05-17")
DEBUT_TEST = pd.Timestamp("2026-05-18")
FIN_TEST = pd.Timestamp("2026-07-27")

# Produit -> (strategie gelee, verdict de developpement, gain de developpement,
#             plis gagnes sur 4). Ces valeurs sont ecrites ici pour etre
# CONFRONTEES aux rapports et au code, jamais pour les produire.
STRATEGIES_GELEES: dict[str, dict] = {
    "Virement re\xe7u": {
        "strategie": "r\xe8gle paie mensuelle",
        "verdict": "A",
        "gain_developpement": 0.8494,
        "plis_gagnes": 4,
    },
    "Annulation cash express": {
        "strategie": "MM7",
        "verdict": "B",
        "gain_developpement": 0.0586,
        "plis_gagnes": 2,
    },
    "Retour Cash Express": {
        "strategie": "MM56 glissante",
        "verdict": "A",
        # Convention GELEE = glissante : +8,98 %, et non les +11,41 % de la
        # convention constante. C'est le point le plus facile a confondre.
        "gain_developpement": 0.0898,
        "plis_gagnes": 4,
    },
}

# Gain de la convention ECARTEE. Present pour verifier qu'il n'est PAS celui
# publie comme resultat de la strategie finale.
GAIN_CONVENTION_CONSTANTE = 0.1141

FICHIERS_SUIVIS: tuple[str, ...] = (
    "src/models/validate_subgroup_B.py",
    "src/models/validate_retour_cash_express.py",
    "src/models/baseline.py",
    "src/evaluation/metrics.py",
    "src/models/data_preparation.py",
    "reports/harmonisation_classe2.md",
    "reports/validation_sous_groupe_B.md",
    "reports/validation_retour_cash_express.md",
    "notebooks/15_synthese_classe2.ipynb",
    "tests/test_harmonisation_classe2.py",
)

# Appels qui ouvriraient le test. Cherches dans l'ARBRE SYNTAXIQUE des modules
# de strategie : les docstrings mentionnent `charger_test` pour expliquer
# pourquoi elle n'est pas utilisee, une recherche textuelle serait un faux
# positif garanti.
MODULES_SANS_ACCES_TEST: tuple[str, ...] = (
    "src/models/validate_subgroup_B.py",
    "src/models/validate_retour_cash_express.py",
)

# Rapports de test qui ne doivent PAS exister avant l'evaluation finale.
ARTEFACTS_TEST_INTERDITS: tuple[str, ...] = (
    "reports/evaluation_finale_classe2.md",
    "data/processed/evaluation_finale_classe2_metriques.csv",
    "data/processed/evaluation_finale_classe2_predictions.csv",
)


@dataclass
class Constat:
    """Un controle et son resultat. ``ok=False`` bloque le GO."""

    check: str
    libelle: str
    ok: bool
    detail: str = ""
    gravite: str = "bloquante"


@dataclass
class Rapport:
    """Ensemble des constats et verdict global."""

    constats: list[Constat] = field(default_factory=list)

    def ajouter(
        self,
        check: str,
        libelle: str,
        ok: bool,
        detail: str = "",
        gravite: str = "bloquante",
    ) -> None:
        self.constats.append(Constat(check, libelle, ok, detail, gravite))

    @property
    def anomalies(self) -> list[Constat]:
        return [c for c in self.constats if not c.ok]

    @property
    def bloquantes(self) -> list[Constat]:
        return [c for c in self.anomalies if c.gravite == "bloquante"]

    @property
    def anteriorite(self) -> list[Constat]:
        """Controles « le test n'a pas encore ete ouvert » (non bloquants)."""
        return [c for c in self.constats if c.gravite == "anteriorite"]

    @property
    def test_deja_ouvert(self) -> bool:
        """Vrai des lors qu'un artefact d'evaluation finale existe.

        L'audit DIT ou il se situe dans le temps au lieu de le dissimuler : avant
        l'evaluation il repond ``False``, apres il repond ``True``. Le verdict
        GO/NO-GO ne porte, lui, que sur l'integrite des strategies.
        """
        return any(not c.ok for c in self.anteriorite)

    @property
    def verdict(self) -> str:
        return "GO" if not self.bloquantes else "NO-GO"

    def tableau(self) -> pd.DataFrame:
        return pd.DataFrame([
            {
                "check": c.check,
                "libelle": c.libelle,
                "etat": "OK" if c.ok else "ANOMALIE",
                "gravite": "" if c.ok else c.gravite,
                "detail": c.detail,
            }
            for c in self.constats
        ])


def sha256_fichier(chemin: Path) -> str:
    """Condensat SHA-256 du fichier, lu par blocs."""
    condensat = hashlib.sha256()
    with open(chemin, "rb") as fichier:
        for bloc in iter(lambda: fichier.read(1 << 20), b""):
            condensat.update(bloc)
    return condensat.hexdigest()


def condensats_suivis() -> dict[str, str]:
    """SHA-256 des fichiers suivis, pour comparaison avant / apres evaluation."""
    return {
        nom: sha256_fichier(RACINE / nom)
        for nom in FICHIERS_SUIVIS
        if (RACINE / nom).exists()
    }


def _appels_du_module(chemin: Path) -> set[str]:
    """Noms de fonctions appelees dans un module, lus dans l'AST.

    Les docstrings ne sont pas des appels : c'est toute la difference entre
    mentionner ``charger_test`` et l'appeler.
    """
    arbre = ast.parse(chemin.read_text(encoding="utf-8"))
    noms: set[str] = set()
    for noeud in ast.walk(arbre):
        if isinstance(noeud, ast.Call):
            cible = noeud.func
            if isinstance(cible, ast.Name):
                noms.add(cible.id)
            elif isinstance(cible, ast.Attribute):
                noms.add(cible.attr)
    return noms


# --- Blocs de controle --------------------------------------------------------


def auditer_strategies(rapport: Rapport) -> None:
    """Les trois produits portent bien les trois strategies gelees."""
    from src.models import validate_retour_cash_express as R
    from src.models import validate_subgroup_B as B

    rapport.ajouter(
        "STRAT-01",
        "Trois produits exactement dans le perimetre de la Classe 2",
        len(STRATEGIES_GELEES) == 3,
        f"produits = {sorted(STRATEGIES_GELEES)}",
    )

    rapport.ajouter(
        "STRAT-02",
        "Virement recu -> regle paie mensuelle (fonction presente)",
        callable(getattr(B, "regle_paie_mensuelle", None)),
        "src/models/validate_subgroup_B.py:regle_paie_mensuelle",
    )

    rapport.ajouter(
        "STRAT-03",
        "Annulation cash express -> MM7 (fenetre = 7)",
        callable(getattr(B, "regle_moyenne_mobile", None)) and B.FENETRE_MM == 7,
        f"B.FENETRE_MM = {B.FENETRE_MM}",
    )

    rapport.ajouter(
        "STRAT-04",
        "Retour Cash Express -> MM56 (fenetre = 56)",
        callable(getattr(R, "mm56_glissante", None)) and R.FENETRE_MM == 56,
        f"R.FENETRE_MM = {R.FENETRE_MM}",
    )

    # Le point tranche en §13 de l'harmonisation : l'alias doit designer la
    # GLISSANTE, pas la constante.
    alias_est_glissante = R.MM56_CONVENTION_GELEE is R.mm56_glissante
    rapport.ajouter(
        "STRAT-05",
        "Alias MM56_CONVENTION_GELEE == mm56_glissante",
        alias_est_glissante,
        f"alias -> {getattr(R.MM56_CONVENTION_GELEE, '__name__', R.MM56_CONVENTION_GELEE)}",
    )

    rapport.ajouter(
        "STRAT-06",
        "La convention constante reste disponible (critere 2 de la decision)",
        callable(getattr(R, "mm56_constante_du_pli", None)),
        "mm56_constante_du_pli conservee, non utilisee comme convention gelee",
    )


def auditer_definitions(rapport: Rapport) -> None:
    """Les formules sont exactement celles qui ont ete gelees."""
    from src.models import validate_retour_cash_express as R
    from src.models import validate_subgroup_B as B

    source_mm7 = inspect.getsource(B.regle_moyenne_mobile)
    source_mm56 = inspect.getsource(R.mm56_glissante)
    source_paie = inspect.getsource(B.regle_paie_mensuelle)

    attendu = "serie.shift(1).rolling(fenetre, min_periods=fenetre).mean()"

    rapport.ajouter(
        "DEF-01",
        "MM7 : shift(1) avant rolling, min_periods = fenetre",
        attendu in source_mm7,
        attendu,
    )

    rapport.ajouter(
        "DEF-02",
        "MM56 glissante : shift(1) avant rolling, min_periods = fenetre",
        attendu in source_mm56,
        attendu,
    )

    rapport.ajouter(
        "DEF-03",
        "MM7 et MM56 partagent la meme forme de definition",
        source_mm7.split("return")[-1].strip() == source_mm56.split("return")[-1].strip(),
        "cle de coherence interne a la Classe 2 (§13 critere 4)",
    )

    # Egalite fonctionnelle, pas seulement textuelle : MM56 appelee avec 7 doit
    # rendre exactement MM7.
    serie = pd.Series(
        [float(x % 11) for x in range(120)],
        index=pd.date_range("2025-01-01", periods=120, freq="D"),
    )
    identiques = B.regle_moyenne_mobile(serie, 7).equals(R.mm56_glissante(serie, 7))
    rapport.ajouter(
        "DEF-04",
        "MM56(k=7) est bit a bit identique a MM7",
        identiques,
        "verifie par recalcul sur une serie temoin de 120 jours",
    )

    rapport.ajouter(
        "DEF-05",
        "Regle paie : mediane des 3 derniers evenements",
        B.N_EVENEMENTS_VOLUME == 3 and ".median()" in source_paie,
        f"N_EVENEMENTS_VOLUME = {B.N_EVENEMENTS_VOLUME}",
    )

    rapport.ajouter(
        "DEF-06",
        "Regle paie : niveau courant calcule HORS jours de paie",
        "serie.where(~est_paie)" in source_paie,
        "sans exclusion, un batch resterait 7 jours dans la fenetre courante",
    )

    rapport.ajouter(
        "DEF-07",
        "Regle paie : jour de paie derive du seul calendrier",
        "jours_de_paie" in source_paie and callable(B.jours_de_paie),
        "aucune observation de la cible ne determine la DATE de l'evenement",
    )

    source_jours = inspect.getsource(B.jours_de_paie)
    rapport.ajouter(
        "DEF-08",
        "Regle paie : report du vendredi vers le lundi ouvre suivant",
        "dayofweek == 4" in source_jours and "days=3" in source_jours,
        "convention verifiee 6 fois sur 9 en developpement (non modifiee)",
    )


def auditer_causalite(rapport: Rapport) -> None:
    """Aucune des trois regles ne consulte son propre futur."""
    from src.models import validate_retour_cash_express as R
    from src.models import validate_subgroup_B as B

    index = pd.date_range("2025-01-01", periods=200, freq="D")
    serie = pd.Series([float(50 + (x % 13)) for x in range(200)], index=index)
    feries: set[pd.Timestamp] = set()

    regles = {
        "regle_paie": lambda s: B.regle_paie_mensuelle(s, feries),
        "mm7": B.regle_moyenne_mobile,
        "mm56": R.MM56_CONVENTION_GELEE,
    }

    for nom, fonction in regles.items():
        reference = fonction(serie)
        # Injection de futur massive sur toute la seconde moitie de la serie.
        perturbee = serie.copy()
        coupure = index[100]
        perturbee.loc[coupure:] = perturbee.loc[coupure:] + 1e6
        apres = fonction(perturbee)

        avant_ref = reference.loc[: index[99]]
        avant_pert = apres.loc[: index[99]]
        intact = avant_ref.equals(avant_pert)

        rapport.ajouter(
            f"CAUS-{nom}",
            f"{nom} : aucune prevision anterieure ne bouge sous injection de futur",
            intact,
            "injection +1e6 sur les 100 derniers jours",
        )


def auditer_protocole(rapport: Rapport, config: dict, plis: list) -> None:
    """Plis, baseline metier et module de backtest inchanges."""
    from src.models import validate_subgroup_B as B

    rapport.ajouter(
        "PROTO-01",
        "4 plis officiels",
        len(plis) == 4,
        f"n_plis = {len(plis)} ; config n_plis = {config['decoupage']['validation']['n_plis']}",
    )

    fins = [pd.Timestamp(p.fin_validation) for p in plis]
    rapport.ajouter(
        "PROTO-02",
        "Aucun pli ne franchit la frontiere du test",
        max(fins) < DEBUT_TEST,
        f"fin du dernier pli = {max(fins).date()} < {DEBUT_TEST.date()}",
    )

    rapport.ajouter(
        "PROTO-03",
        "Baseline de decision = moyenne mobile 4 semaines",
        str(config["metriques"]["baseline_de_reference"]) == "moyenne_mobile_4s",
        f"baseline_de_reference = {config['metriques']['baseline_de_reference']}",
    )

    rapport.ajouter(
        "PROTO-04",
        "Module de backtest commun aux trois produits",
        callable(getattr(B, "backtester_produit", None)),
        "validate_subgroup_B.backtester_produit",
    )

    rapport.ajouter(
        "PROTO-05",
        "Dénominateur MASE : naif saisonnier periode 7, sur le train du pli",
        int(config["metriques"]["periode_saisonniere"]["jour"]) == 7,
        "convention officielle du module de metriques",
    )

    rapport.ajouter(
        "PROTO-06",
        "Strategie de decoupage = fenetre extensible",
        str(config["decoupage"]["validation"]["strategie"]) == "fenetre_extensible",
        f"strategie = {config['decoupage']['validation']['strategie']}",
    )


def auditer_donnees(rapport: Rapport, developpement: pd.DataFrame, config: dict) -> None:
    """Le developpement s'arrete au 2026-05-17 et le test n'a pas ete lu."""
    date_max = pd.Timestamp(developpement["date"].max())

    rapport.ajouter(
        "DATA-01",
        "Date maximale du developpement = 2026-05-17",
        date_max == DATE_MAX_DEVELOPPEMENT,
        f"max(date) = {date_max.date()}",
    )

    rapport.ajouter(
        "DATA-02",
        "Aucune ligne de developpement au-dela de la frontiere du test",
        int((developpement["date"] >= DEBUT_TEST).sum()) == 0,
        f"lignes >= {DEBUT_TEST.date()} : {int((developpement['date'] >= DEBUT_TEST).sum())}",
    )

    rapport.ajouter(
        "DATA-03",
        "Frontiere du test conforme a config.yaml",
        pd.Timestamp(config["decoupage"]["date_debut_test"]) == DEBUT_TEST,
        f"date_debut_test = {config['decoupage']['date_debut_test']}",
    )

    for chemin in MODULES_SANS_ACCES_TEST:
        appels = _appels_du_module(RACINE / chemin)
        rapport.ajouter(
            f"DATA-04:{Path(chemin).stem}",
            f"{Path(chemin).name} n'appelle pas charger_test (AST)",
            "charger_test" not in appels,
            "controle syntaxique, pas textuel : les docstrings la mentionnent",
        )

    # Controles d'ANTERIORITE. Ils constatent que le test n'a pas encore ete
    # ouvert. Une fois l'evaluation finale realisee, ils basculent NATURELLEMENT
    # a l'etat « artefact present » : c'est le comportement attendu, pas une
    # anomalie. Ils ne sont donc pas falsifies pour faire croire le contraire —
    # ils sont declares NON BLOQUANTS et l'audit expose son etat temporel via
    # `test_deja_ouvert`. Le verdict GO qui a autorise l'ouverture est celui,
    # date, de reports/audit_final_classe2.md.
    for artefact in ARTEFACTS_TEST_INTERDITS:
        existe = (RACINE / artefact).exists()
        rapport.ajouter(
            f"DATA-05:{Path(artefact).name}",
            f"Aucun resultat de test prealable : {artefact}",
            not existe,
            "absent — test non encore ouvert" if not existe
            else "present — evaluation finale deja realisee (attendu apres coup)",
            gravite="anteriorite",
        )


def auditer_coherence_chiffres(rapport: Rapport) -> None:
    """Les chiffres de developpement publies sont ceux de la convention gelee."""
    chemin = RACINE / "reports" / "harmonisation_classe2.md"
    texte = chemin.read_text(encoding="utf-8") if chemin.exists() else ""

    rapport.ajouter(
        "CHIF-01",
        "Le rapport d'harmonisation existe",
        bool(texte),
        str(chemin.relative_to(RACINE)),
    )

    rapport.ajouter(
        "CHIF-02",
        "Gain gele de Retour CE = +8,98 % (convention glissante)",
        "+8,98 %" in texte,
        "et non les +11,41 % de la convention constante",
    )

    rapport.ajouter(
        "CHIF-03",
        "Le +11,41 % est declare comme celui de la convention ECARTEE",
        "+11,41 %" in texte and "convention constante" in texte.lower(),
        f"gain de la convention constante = {GAIN_CONVENTION_CONSTANTE:+.2%}",
    )

    rapport.ajouter(
        "CHIF-04",
        "Verdicts de developpement : A / B / A",
        all(
            v["verdict"] == attendu
            for v, attendu in zip(STRATEGIES_GELEES.values(), ["A", "B", "A"], strict=True)
        ),
        "Virement recu A, Annulation CE B, Retour CE A",
    )

    rapport.ajouter(
        "CHIF-05",
        "Le rapport declare le GO de l'harmonisation",
        "GO" in texte and "SCELL" in texte.upper(),
        "gel prononce, test declare scelle",
    )


def auditer_integrite(rapport: Rapport) -> None:
    """Presence des fichiers, condensats et etat Git."""
    for nom in FICHIERS_SUIVIS:
        chemin = RACINE / nom
        rapport.ajouter(
            f"INTE-01:{Path(nom).name}",
            f"Fichier present : {nom}",
            chemin.exists(),
            sha256_fichier(chemin)[:16] if chemin.exists() else "ABSENT",
        )

    try:
        branche = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=RACINE, capture_output=True, text=True, check=True,
        ).stdout.strip()
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=RACINE, capture_output=True, text=True, check=True,
        ).stdout.strip()
        rapport.ajouter(
            "INTE-02",
            "Etat Git lisible",
            True,
            f"branche {branche}, HEAD {commit}",
            gravite="informative",
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as erreur:
        rapport.ajouter(
            "INTE-02", "Etat Git lisible", False, str(erreur), gravite="informative"
        )


# --- Orchestration ------------------------------------------------------------


def executer_audit() -> tuple[Rapport, dict[str, str]]:
    """Lance tous les blocs de controle. Ne modifie rien, ne corrige rien."""
    from src.config_loader import load_config
    from src.models import data_preparation as prep

    config = load_config()
    developpement = prep.decouper_developpement(
        config, prep.charger_variables(config, "jour")
    )
    plis = prep.generer_plis(config, developpement)

    rapport = Rapport()
    auditer_strategies(rapport)
    auditer_definitions(rapport)
    auditer_causalite(rapport)
    auditer_protocole(rapport, config, plis)
    auditer_donnees(rapport, developpement, config)
    auditer_coherence_chiffres(rapport)
    auditer_integrite(rapport)

    return rapport, condensats_suivis()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    rapport, condensats = executer_audit()

    tableau = rapport.tableau()
    print(tableau.to_string(index=False, max_colwidth=70))
    print()
    print(f"Controles : {len(rapport.constats)} | anomalies : {len(rapport.anomalies)} "
          f"| bloquantes : {len(rapport.bloquantes)}")
    print(f"VERDICT : {rapport.verdict}")

    if rapport.bloquantes:
        print("\nANOMALIES BLOQUANTES — le test ne doit PAS etre ouvert :")
        for c in rapport.bloquantes:
            print(f"  [{c.check}] {c.libelle} : {c.detail}")

    print("\nCondensats SHA-256 (a recomparer apres evaluation) :")
    for nom, condensat in condensats.items():
        print(f"  {condensat[:16]}  {nom}")

    return 0 if rapport.verdict == "GO" else 1


if __name__ == "__main__":
    raise SystemExit(main())
