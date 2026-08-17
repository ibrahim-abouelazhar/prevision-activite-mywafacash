"""Verrouille l'audit de gel des modeles finaux A et C.

Ces tests protegent un audit, pas un modele : ils constatent que
:mod:`src.models.audit_final_freeze` detecte bien ce qu'il pretend detecter, et
qu'il n'entraine ni n'ouvre rien au passage.

Un audit qu'on ne teste pas est une signature de complaisance : s'il renvoyait
GO quoi qu'il arrive, personne ne s'en apercevrait avant qu'un modele faux soit
publie. Les tests d'ANOMALIE ci-dessous sont donc les plus importants du
fichier — ils cassent volontairement une metadonnee (dans une copie temporaire,
jamais sur les artefacts reels) pour verifier que le verdict bascule en NO-GO.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.models import audit_final_freeze as audit


@pytest.fixture(scope="module")
def rapport():
    """Audit reel, execute une seule fois — il ne modifie rien."""
    return audit.auditer()


class TestVerdictReel:
    """L'etat livre du projet."""

    def test_aucune_anomalie_hors_chronologie(self, rapport):
        """Tous les controles de GEL passent — les 81 qui portent sur l'artefact.

        Le check `chronologie` est EXCLU ici, et lui seul : il ne decrit pas le
        gel du modele mais l'etat d'avancement du projet — « le test n'a pas
        encore ete ouvert ». Il etait vrai avant l'etape 14 et il est
        definitivement faux apres, puisque cette etape produit precisement le
        rapport dont il constate l'absence. Son basculement est verifie par
        :meth:`test_chronologie_bascule_apres_ouverture_du_test`.

        Tous les AUTRES controles, eux, doivent rester verts pour toujours : SHA,
        variables, hyperparametres, arbres, dates, absence d'acces au test dans
        le pipeline d'entrainement, metadonnees.
        """
        anomalies = [
            f"{c.check}: {c.libelle} — {c.detail}"
            for c in rapport.anomalies
            if c.check != "chronologie"
        ]
        assert not anomalies, "Anomalies :\n" + "\n".join(anomalies)

    def test_chronologie_bascule_apres_ouverture_du_test(self, rapport):
        """Le check `chronologie` signale que le test de C a ete ouvert.

        Ce test encode la transition irreversible de l'etape 14. Avant elle,
        aucun rapport d'evaluation de C n'existait et le check passait ; l'audit
        rendait GO. Depuis, `reports/evaluation_finale_heure.md` existe, le check
        echoue, et le verdict global est NO-GO.

        **C'est le comportement voulu, et il ne doit pas etre « repare ».** Ce
        check est la trace verifiable que le gel a PRECEDE l'ouverture du test :
        le neutraliser pour retrouver un GO effacerait justement la preuve qu'il
        porte. Le modele, lui, est inchange — son SHA-256 est verifie par les
        autres controles, qui passent tous.
        """
        chronologie = [c for c in rapport.constats if c.check == "chronologie"]
        assert chronologie, "le check `chronologie` a disparu de l'audit"

        rapport_c = Path("reports/evaluation_finale_heure.md")
        if not rapport_c.exists():
            pytest.skip("Le test scelle de C n'a pas encore ete ouvert.")

        assert not all(c.ok for c in chronologie), (
            "Le rapport d'evaluation finale de C existe : le check `chronologie` "
            "doit le signaler."
        )
        assert rapport.verdict == "NO-GO", (
            "Apres l'ouverture du test, l'audit de GEL PRE-TEST ne peut plus "
            "rendre GO : son role etait de constater que le test n'avait pas ete "
            "ouvert."
        )

    def test_tous_les_checks_sont_couverts(self, rapport):
        checks = {c.check for c in rapport.constats}
        assert checks >= {
            "artefacts", "sha256", "features", "hyperparametres", "arbres",
            "dates", "acces_test", "metadonnees", "decisions", "chronologie",
        }

    def test_l_audit_produit_un_nombre_substantiel_de_constats(self, rapport):
        # Un audit qui ne constate presque rien passerait toujours.
        assert len(rapport.constats) >= 50


class TestArtefactsC:
    """Ce que le modele C doit etre, verifie sur l'artefact lui-meme."""

    def test_300_arbres_dans_le_booster(self):
        booster = audit.lire_booster(audit.ATTENDUS["C"]["modele"])
        assert booster.num_trees() == 300

    def test_43_variables_dans_le_booster(self):
        booster = audit.lire_booster(audit.ATTENDUS["C"]["modele"])
        assert booster.num_feature() == 43

    def test_ordre_des_variables_identique_aux_metadonnees(self):
        booster = audit.lire_booster(audit.ATTENDUS["C"]["modele"])
        meta = audit.charger_metadonnees(audit.ATTENDUS["C"]["metadonnees"])
        assert list(booster.feature_name()) == list(meta["features"])

    def test_condensat_identique_a_celui_des_metadonnees(self):
        courant = audit.sha256_fichier(audit.ATTENDUS["C"]["modele"])
        meta = audit.charger_metadonnees(audit.ATTENDUS["C"]["metadonnees"])
        assert meta["artefact"]["sha256"] == courant

    def test_test_declare_non_ouvert(self):
        meta = audit.charger_metadonnees(audit.ATTENDUS["C"]["metadonnees"])
        assert meta["test_scelle"]["test_ouvert"] is False


class TestArtefactsA:
    """Le modele A est deja evalue : on constate qu'il n'a pas bouge."""

    def test_1100_arbres_dans_le_booster(self):
        booster = audit.lire_booster(audit.ATTENDUS["A"]["modele"])
        assert booster.num_trees() == 1100

    def test_47_variables_dans_le_booster(self):
        booster = audit.lire_booster(audit.ATTENDUS["A"]["modele"])
        assert booster.num_feature() == 47

    def test_condensat_retrouve_dans_le_rapport_d_evaluation(self):
        courant = audit.sha256_fichier(audit.ATTENDUS["A"]["modele"])
        texte = audit.ATTENDUS["A"]["rapport_hash"].read_text(encoding="utf-8")
        assert courant[:32] in texte


class TestFrontiereDuTest:
    """La frontiere train/test, sans lire une observation."""

    def test_max_train_strictement_avant_debut_test(self):
        import yaml

        config = yaml.safe_load(audit.CHEMIN_CONFIG.read_text(encoding="utf-8"))
        debut = str(config["decoupage"]["date_debut_test"])
        for tag in ("A", "C"):
            meta = audit.charger_metadonnees(audit.ATTENDUS[tag]["metadonnees"])
            assert str(meta["periode_entrainement"]["fin"]) < debut

    def test_periode_de_c(self):
        meta = audit.charger_metadonnees(audit.ATTENDUS["C"]["metadonnees"])
        assert str(meta["periode_entrainement"]["debut"]) == "2025-01-08"
        assert str(meta["periode_entrainement"]["fin"]) == "2026-05-17"


class TestAucuneVariableEcartee:
    """Les variables rejetees par les experiences ne sont pas revenues."""

    @pytest.mark.parametrize("tag", ["A", "C"])
    def test_aucun_motif_rejete(self, tag):
        meta = audit.charger_metadonnees(audit.ATTENDUS[tag]["metadonnees"])
        suspectes = [
            f for f in meta["features"]
            if any(motif in f for motif in audit.MOTIFS_REJETES)
        ]
        assert suspectes == []


class TestDetectionDesAnomalies:
    """L'audit doit BASCULER en NO-GO quand quelque chose cloche.

    Les artefacts reels ne sont jamais touches : on redirige
    :data:`audit.ATTENDUS` vers une copie temporaire, que l'on abime.
    """

    @staticmethod
    def _copier_c(tmp_path: Path) -> tuple[Path, Path]:
        source_modele = audit.ATTENDUS["C"]["modele"]
        source_meta = audit.ATTENDUS["C"]["metadonnees"]
        modele = tmp_path / source_modele.name
        meta = tmp_path / source_meta.name
        modele.write_bytes(source_modele.read_bytes())
        meta.write_text(source_meta.read_text(encoding="utf-8"), encoding="utf-8")
        return modele, meta

    def test_un_condensat_faux_declenche_no_go(self, tmp_path, monkeypatch):
        modele, meta = self._copier_c(tmp_path)
        contenu = json.loads(meta.read_text(encoding="utf-8"))
        contenu["artefact"]["sha256"] = "0" * 64
        meta.write_text(json.dumps(contenu, ensure_ascii=False), encoding="utf-8")

        attendus = {k: dict(v) for k, v in audit.ATTENDUS.items()}
        attendus["C"]["modele"] = modele
        attendus["C"]["metadonnees"] = meta
        monkeypatch.setattr(audit, "ATTENDUS", attendus)

        rapport = audit.auditer()
        assert rapport.verdict == "NO-GO"
        assert any(c.check == "sha256" for c in rapport.anomalies)

    def test_un_nombre_d_arbres_faux_declenche_no_go(self, tmp_path, monkeypatch):
        modele, meta = self._copier_c(tmp_path)
        contenu = json.loads(meta.read_text(encoding="utf-8"))
        contenu["arbres_construits"] = 250
        meta.write_text(json.dumps(contenu, ensure_ascii=False), encoding="utf-8")

        attendus = {k: dict(v) for k, v in audit.ATTENDUS.items()}
        attendus["C"]["modele"] = modele
        attendus["C"]["metadonnees"] = meta
        monkeypatch.setattr(audit, "ATTENDUS", attendus)

        rapport = audit.auditer()
        assert rapport.verdict == "NO-GO"
        assert any(c.check == "arbres" for c in rapport.anomalies)

    def test_un_ordre_de_variables_permute_declenche_no_go(self, tmp_path, monkeypatch):
        modele, meta = self._copier_c(tmp_path)
        contenu = json.loads(meta.read_text(encoding="utf-8"))
        features = list(contenu["features"])
        features[1], features[4] = features[4], features[1]
        contenu["features"] = features
        meta.write_text(json.dumps(contenu, ensure_ascii=False), encoding="utf-8")

        attendus = {k: dict(v) for k, v in audit.ATTENDUS.items()}
        attendus["C"]["modele"] = modele
        attendus["C"]["metadonnees"] = meta
        monkeypatch.setattr(audit, "ATTENDUS", attendus)

        rapport = audit.auditer()
        assert rapport.verdict == "NO-GO"
        assert any(c.check == "features" for c in rapport.anomalies)

    def test_une_date_de_fin_dans_le_test_declenche_no_go(self, tmp_path, monkeypatch):
        modele, meta = self._copier_c(tmp_path)
        contenu = json.loads(meta.read_text(encoding="utf-8"))
        contenu["periode_entrainement"]["fin"] = "2026-05-20"
        meta.write_text(json.dumps(contenu, ensure_ascii=False), encoding="utf-8")

        attendus = {k: dict(v) for k, v in audit.ATTENDUS.items()}
        attendus["C"]["modele"] = modele
        attendus["C"]["metadonnees"] = meta
        monkeypatch.setattr(audit, "ATTENDUS", attendus)

        rapport = audit.auditer()
        assert rapport.verdict == "NO-GO"
        assert any(c.check == "dates" for c in rapport.anomalies)

    def test_test_ouvert_a_true_declenche_no_go(self, tmp_path, monkeypatch):
        modele, meta = self._copier_c(tmp_path)
        contenu = json.loads(meta.read_text(encoding="utf-8"))
        contenu["test_scelle"]["test_ouvert"] = True
        meta.write_text(json.dumps(contenu, ensure_ascii=False), encoding="utf-8")

        attendus = {k: dict(v) for k, v in audit.ATTENDUS.items()}
        attendus["C"]["modele"] = modele
        attendus["C"]["metadonnees"] = meta
        monkeypatch.setattr(audit, "ATTENDUS", attendus)

        rapport = audit.auditer()
        assert rapport.verdict == "NO-GO"
        assert any(c.check == "acces_test" for c in rapport.anomalies)

    def test_un_hyperparametre_modifie_declenche_no_go(self, tmp_path, monkeypatch):
        modele, meta = self._copier_c(tmp_path)
        contenu = json.loads(meta.read_text(encoding="utf-8"))
        contenu["hyperparametres"]["learning_rate"] = 0.1
        meta.write_text(json.dumps(contenu, ensure_ascii=False), encoding="utf-8")

        attendus = {k: dict(v) for k, v in audit.ATTENDUS.items()}
        attendus["C"]["modele"] = modele
        attendus["C"]["metadonnees"] = meta
        monkeypatch.setattr(audit, "ATTENDUS", attendus)

        rapport = audit.auditer()
        assert rapport.verdict == "NO-GO"
        assert any(c.check == "hyperparametres" for c in rapport.anomalies)


class TestLAuditNeTouchePasAuTest:
    """L'audit lui-meme ne doit ni entrainer, ni ouvrir le test."""

    def test_le_module_n_appelle_ni_lgb_train_ni_charger_test(self):
        """Controle par l'AST, et non par recherche de texte.

        Le module cite forcement ``charger_test(`` : c'est le motif qu'il
        recherche, stocke dans :data:`audit.APPELS_TEST_INTERDITS`. Une
        recherche textuelle confondrait donc la CHAINE cherchee avec un APPEL
        reel. Seuls les noeuds d'appel de l'arbre syntaxique font foi.
        """
        import ast

        arbre = ast.parse(Path(audit.__file__).read_text(encoding="utf-8"))

        appeles: set[str] = set()
        for noeud in ast.walk(arbre):
            if isinstance(noeud, ast.Call):
                cible = noeud.func
                if isinstance(cible, ast.Name):
                    appeles.add(cible.id)
                elif isinstance(cible, ast.Attribute):
                    appeles.add(cible.attr)

        assert "train" not in appeles
        assert "charger_test" not in appeles
        assert "decouper_test" not in appeles

    def test_l_audit_ne_modifie_pas_les_artefacts(self):
        avant = audit.sha256_fichier(audit.ATTENDUS["C"]["modele"])
        audit.auditer()
        apres = audit.sha256_fichier(audit.ATTENDUS["C"]["modele"])
        assert avant == apres
