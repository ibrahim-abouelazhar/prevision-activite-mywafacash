"""Garde-fous de l'ablation de l'interaction RAMADAN x CRENEAU.

Ces tests encodent le PROTOCOLE de l'experience, pas son resultat. Ils doivent
echouer si quelqu'un — y compris une execution future — modifie la definition de
l'interaction, retire une variable, laisse filer un hyperparametre, rend la
construction dependante du lot ou du produit, ou ouvre le test scelle. Ils ne se
realignent pas sur le code : c'est le code qui suit le protocole.

Quatre familles meritent une lecture attentive :

* :class:`TestNonFuite` — l'interaction est PUREMENT calendaire. Les tests
  detruisent la cible et toutes les variables qui en derivent, et exigent que
  l'interaction ne bouge pas d'un bit ;
* :class:`TestIndependanceAuLot` — la propriete qui avait manque a l'encodage
  cyclique initial, dont l'origine etait lue dans le lot. Le defaut ne se
  manifestait qu'au SERVICE. Les tests comparent six lots au panel complet ;
* :class:`TestIsolationProduit` — l'interaction ne doit dependre d'aucun
  produit, d'aucun volume, d'aucune observation ;
* :class:`TestControleDesControles` — un garde-fou qu'on n'a jamais vu echouer
  ne prouve rien. De VRAIES violations sont injectees et doivent etre attrapees.
"""

from __future__ import annotations

import ast
import inspect

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.features.temporal_features import PERIODE_INTRA_JOURNALIERE
from src.models import run_ablation_ramadan_creneau as abl


@pytest.fixture(scope="module")
def config():
    return load_config("config/config.yaml")


def _jeu_factice(maille: str) -> pd.DataFrame:
    """Jeu minimal portant les colonnes sources, avec une periode de Ramadan.

    La geometrie temporelle est CELLE DE LA MAILLE : `date` avance d'un jour tous
    les `periode` creneaux, et `creneau` balaie la journee entiere. C'est
    indispensable — un jeu ou `date` et `creneau` avanceraient ensemble ne
    testerait ni le balayage des creneaux, ni le basculement de regime.

    Le Ramadan couvre un bloc de jours contigus, comme dans le referentiel reel,
    et il est place de facon que TOUS les creneaux soient vus dans les deux
    regimes : sans quoi les controles de sensibilite ne prouveraient rien.
    """
    generateur = np.random.default_rng(42)
    periode = PERIODE_INTRA_JOURNALIERE[maille]
    origine = 1 if maille == "15min" else 0
    n_jours = 40
    jours_ramadan = set(range(10, 25))  # 15 jours contigus, comme un vrai Ramadan

    origine_date = pd.Timestamp("2025-01-01")
    lignes = []
    for produit in ("A", "B", "C"):
        for jour in range(n_jours):
            for pas in range(periode):
                lignes.append({
                    "produit": produit,
                    "date": origine_date + pd.Timedelta(days=jour),
                    "slot" if maille == "15min" else "heure": pas + origine,
                    "creneau": pas + origine,
                    "est_ramadan": int(jour in jours_ramadan),
                    "nb_transactions": float(generateur.poisson(5)),
                })
    df = pd.DataFrame(lignes)

    # Quelques variables derivees de la cible, pour que les tests de non-fuite
    # aient de quoi randomiser.
    groupes = df.groupby("produit", observed=True)["nb_transactions"]
    df["lag_1"] = groupes.shift(1)
    df["moy_4"] = (
        groupes.shift(1).groupby(df["produit"], observed=True)
        .rolling(4, min_periods=2).mean().reset_index(level=0, drop=True)
    )
    return df


@pytest.fixture(scope="module")
def jeux_factices():
    return {maille: _jeu_factice(maille) for maille in abl.MAILLES}


# --- Definition de l'interaction ------------------------------------------------


class TestDefinition:
    """L'interaction vaut exactement sa definition annoncee."""

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_hors_ramadan_l_interaction_vaut_le_creneau(self, jeux_factices, maille):
        enrichi = abl.ajouter_interaction(jeux_factices[maille], maille)
        hors = enrichi[enrichi["est_ramadan"] == 0]
        assert np.array_equal(
            hors[abl.INTERACTION].to_numpy(dtype="int64"),
            hors["creneau"].to_numpy(dtype="int64"),
        )

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_en_ramadan_l_interaction_vaut_le_creneau_decale(
        self, jeux_factices, maille
    ):
        periode = abl.periode_de_la_maille(maille)
        enrichi = abl.ajouter_interaction(jeux_factices[maille], maille)
        dedans = enrichi[enrichi["est_ramadan"] == 1]
        assert np.array_equal(
            dedans[abl.INTERACTION].to_numpy(dtype="int64"),
            dedans["creneau"].to_numpy(dtype="int64") + periode,
        )

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_les_deux_plages_sont_disjointes(self, jeux_factices, maille):
        """Sans disjonction, la variable serait ambigue et inexploitable."""
        enrichi = abl.ajouter_interaction(jeux_factices[maille], maille)
        hors = enrichi.loc[enrichi["est_ramadan"] == 0, abl.INTERACTION]
        dedans = enrichi.loc[enrichi["est_ramadan"] == 1, abl.INTERACTION]
        assert int(hors.max()) < int(dedans.min())

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_la_periode_vient_du_module_temporel(self, maille):
        """Le decalage n'est jamais redefini ici : les grilles doivent coincider."""
        assert abl.periode_de_la_maille(maille) == PERIODE_INTRA_JOURNALIERE[maille]

    def test_la_maille_jour_est_refusee(self):
        """Sans creneau intra-journalier, l'interaction n'est pas definie.

        La refuser explicitement vaut mieux que d'inventer une substitution —
        ce que le protocole interdit.
        """
        assert PERIODE_INTRA_JOURNALIERE["jour"] is None
        assert "jour" not in abl.MAILLES
        with pytest.raises(ValueError, match="pas de creneau intra-journalier"):
            abl.periode_de_la_maille("jour")

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_aucune_valeur_manquante(self, jeux_factices, maille):
        enrichi = abl.ajouter_interaction(jeux_factices[maille], maille)
        assert enrichi[abl.INTERACTION].notna().all()

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_verifier_definition_passe(self, jeux_factices, maille):
        table = abl.verifier_definition(jeux_factices[maille], maille)
        assert bool(table["conforme"].all())
        assert bool(table["plages_disjointes"].all())

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_une_seule_variable_est_ajoutee(self, jeux_factices, maille):
        """Le protocole impose UNE definition, donc UNE colonne."""
        avant = set(jeux_factices[maille].columns)
        apres = set(abl.ajouter_interaction(jeux_factices[maille], maille).columns)
        assert apres - avant == {abl.INTERACTION}

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_la_configuration_a_ne_change_rien(self, jeux_factices, maille):
        """A passe par la MEME fonction que B, avec ``actif=False``."""
        jeu = jeux_factices[maille]
        assert abl.ajouter_interaction(jeu, maille, actif=False) is jeu

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_les_sources_ne_sont_pas_modifiees(self, jeux_factices, maille):
        jeu = jeux_factices[maille]
        enrichi = abl.ajouter_interaction(jeu, maille)
        for colonne in (abl.SOURCE_CRENEAU, abl.SOURCE_RAMADAN):
            assert jeu[colonne].equals(enrichi[colonne])

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_source_absente_leve_une_erreur(self, jeux_factices, maille):
        """Aucune valeur par defaut : une source manquante doit BLOQUER."""
        ampute = jeux_factices[maille].drop(columns=[abl.SOURCE_RAMADAN])
        with pytest.raises(KeyError, match="sources absentes"):
            abl.ajouter_interaction(ampute, maille)


# --- Determinisme et sensibilite (protocole §9) ----------------------------------


class TestDeterminisme:
    """Memes (Ramadan, creneau) -> meme representation. Toujours."""

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_meme_couple_meme_valeur(self, jeux_factices, maille):
        enrichi = abl.ajouter_interaction(jeux_factices[maille], maille)
        cles = enrichi.groupby(
            [abl.SOURCE_RAMADAN, abl.SOURCE_CRENEAU], observed=True
        )[abl.INTERACTION].nunique()
        assert (cles == 1).all()

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_changer_seulement_ramadan_change_la_valeur(self, maille):
        """Exige au §9 : la variable doit porter l'information de regime."""
        periode = abl.periode_de_la_maille(maille)
        creneau = pd.Series([5, 5])
        ramadan = pd.Series([0, 1])
        valeurs = abl.construire_interaction(creneau, ramadan, maille)
        assert int(valeurs.iloc[1]) - int(valeurs.iloc[0]) == periode

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_changer_seulement_le_creneau_change_la_valeur(self, maille):
        for regime in (0, 1):
            valeurs = abl.construire_interaction(
                pd.Series([3, 7]), pd.Series([regime, regime]), maille
            )
            assert int(valeurs.iloc[0]) != int(valeurs.iloc[1])

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_tous_les_creneaux_restent_distincts_dans_chaque_regime(self, maille):
        """Aucun creneau ne doit etre confondu avec un autre, dans aucun regime."""
        periode = abl.periode_de_la_maille(maille)
        origine = 1 if maille == "15min" else 0
        for regime in (0, 1):
            creneaux = pd.Series(range(origine, origine + periode))
            valeurs = abl.construire_interaction(
                creneaux, pd.Series([regime] * periode), maille
            )
            assert valeurs.nunique() == periode

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_verifier_determinisme_passe(self, jeux_factices, maille):
        table = abl.verifier_determinisme(jeux_factices[maille], maille)
        assert bool(table["conforme"].all())
        assert int(table["n_couples_ambigus"].iloc[0]) == 0

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_un_indicateur_non_binaire_est_traite_comme_ramadan(self, maille):
        """`est_ramadan` est un 0/1, mais la comparaison ne doit pas en dependre.

        Toute valeur non nulle vaut « Ramadan ». C'est ce qui rend la fonction
        insensible au dtype de la colonne (int8, float, nullable).
        """
        periode = abl.periode_de_la_maille(maille)
        valeurs = abl.construire_interaction(
            pd.Series([4, 4, 4]), pd.Series([0.0, 1.0, np.nan]), maille
        )
        assert int(valeurs.iloc[0]) == 4
        assert int(valeurs.iloc[1]) == 4 + periode
        assert int(valeurs.iloc[2]) == 4  # NA -> hors Ramadan, jamais inventer


# --- Independance au lot (protocole §11) -----------------------------------------


class TestIndependanceAuLot:
    """La propriete qui avait manque a l'encodage cyclique initial.

    L'origine y etait lue dans le lot (``valeurs.min()``) : sur un panel complet
    le defaut etait invisible, mais scorer un seul creneau donnait a 18 h 00
    l'encodage de minuit. Le defaut ne se manifestait qu'au SERVICE.
    """

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_sous_ensemble_donne_les_memes_valeurs(self, jeux_factices, maille):
        jeu = jeux_factices[maille]
        complet = abl.ajouter_interaction(jeu, maille)[abl.INTERACTION]
        lot = jeu.sample(n=200, random_state=7)
        partiel = abl.ajouter_interaction(lot, maille)[abl.INTERACTION]
        assert np.array_equal(
            partiel.to_numpy(), complet.loc[partiel.index].to_numpy()
        )

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_matin_seul_et_apres_midi_seul(self, jeux_factices, maille):
        jeu = jeux_factices[maille]
        complet = abl.ajouter_interaction(jeu, maille)[abl.INTERACTION]
        milieu = abl.periode_de_la_maille(maille) // 2
        for lot in (jeu[jeu["creneau"] < milieu], jeu[jeu["creneau"] >= milieu]):
            partiel = abl.ajouter_interaction(lot, maille)[abl.INTERACTION]
            assert np.array_equal(
                partiel.to_numpy(), complet.loc[partiel.index].to_numpy()
            )

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_un_seul_creneau(self, jeux_factices, maille):
        jeu = jeux_factices[maille]
        complet = abl.ajouter_interaction(jeu, maille)[abl.INTERACTION]
        origine = 1 if maille == "15min" else 0
        lot = jeu[jeu["creneau"] == origine + 3]
        partiel = abl.ajouter_interaction(lot, maille)[abl.INTERACTION]
        assert np.array_equal(
            partiel.to_numpy(), complet.loc[partiel.index].to_numpy()
        )

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_une_seule_ligne(self, jeux_factices, maille):
        """Le cas du SERVICE : scorer un creneau isole.

        C'est exactement la situation ou l'ancien encodage cyclique se
        trompait.
        """
        jeu = jeux_factices[maille]
        complet = abl.ajouter_interaction(jeu, maille)[abl.INTERACTION]
        for position in (0, len(jeu) // 2, len(jeu) - 1):
            lot = jeu.iloc[[position]]
            partiel = abl.ajouter_interaction(lot, maille)[abl.INTERACTION]
            assert int(partiel.iloc[0]) == int(complet.iloc[position])

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_une_seule_ligne_de_ramadan(self, jeux_factices, maille):
        """Une ligne de Ramadan isolee garde son decalage, sans contexte."""
        jeu = jeux_factices[maille]
        ligne = jeu[jeu["est_ramadan"] == 1].iloc[[0]]
        valeur = abl.ajouter_interaction(ligne, maille)[abl.INTERACTION].iloc[0]
        attendu = int(ligne["creneau"].iloc[0]) + abl.periode_de_la_maille(maille)
        assert int(valeur) == attendu

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_un_lot_sans_aucun_ramadan_ne_deplace_pas_l_echelle(
        self, jeux_factices, maille
    ):
        """Le piege exact de l'origine mobile.

        Sur un lot ou `est_ramadan` vaut 0 partout, une implementation qui
        normaliserait par le minimum ou le maximum OBSERVE produirait les memes
        valeurs qu'un lot mixte — et se tromperait des qu'un Ramadan apparait.
        """
        jeu = jeux_factices[maille]
        complet = abl.ajouter_interaction(jeu, maille)[abl.INTERACTION]
        lot = jeu[jeu["est_ramadan"] == 0]
        partiel = abl.ajouter_interaction(lot, maille)[abl.INTERACTION]
        assert np.array_equal(
            partiel.to_numpy(), complet.loc[partiel.index].to_numpy()
        )

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_un_lot_entierement_en_ramadan(self, jeux_factices, maille):
        jeu = jeux_factices[maille]
        complet = abl.ajouter_interaction(jeu, maille)[abl.INTERACTION]
        lot = jeu[jeu["est_ramadan"] == 1]
        partiel = abl.ajouter_interaction(lot, maille)[abl.INTERACTION]
        assert np.array_equal(
            partiel.to_numpy(), complet.loc[partiel.index].to_numpy()
        )

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_l_ordre_des_lignes_est_sans_effet(self, jeux_factices, maille):
        jeu = jeux_factices[maille]
        complet = abl.ajouter_interaction(jeu, maille)[abl.INTERACTION]
        melange = jeu.sample(frac=1.0, random_state=3)
        partiel = abl.ajouter_interaction(melange, maille)[abl.INTERACTION]
        assert np.array_equal(
            partiel.sort_index().to_numpy(), complet.sort_index().to_numpy()
        )

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_verifier_independance_batch_passe(self, jeux_factices, maille):
        table = abl.verifier_independance_batch(jeux_factices[maille], maille)
        assert bool(table["identique_au_panel_complet"].all())
        assert len(table) >= 5


# --- Isolation par produit (protocole §10) ---------------------------------------


class TestIsolationProduit:
    """L'interaction ne depend ni du produit, ni du volume, ni des observations."""

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_meme_instant_meme_valeur_pour_tous_les_produits(
        self, jeux_factices, maille
    ):
        enrichi = abl.ajouter_interaction(jeux_factices[maille], maille)
        par_instant = enrichi.groupby(
            ["date", abl.SOURCE_CRENEAU], observed=True
        )[abl.INTERACTION].nunique()
        assert (par_instant == 1).all()

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_retirer_un_produit_ne_change_rien_aux_autres(
        self, jeux_factices, maille
    ):
        jeu = jeux_factices[maille]
        complet = abl.ajouter_interaction(jeu, maille)[abl.INTERACTION]
        reduit = jeu[jeu["produit"] != "C"]
        partiel = abl.ajouter_interaction(reduit, maille)[abl.INTERACTION]
        assert np.array_equal(
            partiel.to_numpy(), complet.loc[partiel.index].to_numpy()
        )

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_ajouter_un_produit_ne_change_rien_aux_autres(
        self, jeux_factices, maille
    ):
        jeu = jeux_factices[maille]
        deux = jeu[jeu["produit"].isin(["A", "B"])]
        avant = abl.ajouter_interaction(deux, maille)[abl.INTERACTION]
        apres = abl.ajouter_interaction(jeu, maille)[abl.INTERACTION]
        assert np.array_equal(
            avant.to_numpy(), apres.loc[avant.index].to_numpy()
        )

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_multiplier_le_volume_d_un_produit_ne_change_rien(
        self, jeux_factices, maille
    ):
        """L'interaction ne lit aucun volume : elle doit y etre insensible."""
        jeu = jeux_factices[maille]
        avant = abl.ajouter_interaction(jeu, maille)[abl.INTERACTION]
        gonfle = jeu.copy()
        masque = gonfle["produit"] == "A"
        gonfle.loc[masque, "nb_transactions"] *= 1000
        apres = abl.ajouter_interaction(gonfle, maille)[abl.INTERACTION]
        assert np.array_equal(avant.to_numpy(), apres.to_numpy())

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_verifier_independance_produit_passe(self, jeux_factices, maille):
        table = abl.verifier_independance_produit(jeux_factices[maille], maille)
        assert bool(table["conforme"].all())
        assert int(table["n_instants_divergents"].iloc[0]) == 0


# --- Non-fuite (protocole §8 et §12) ---------------------------------------------


class TestNonFuite:
    """L'interaction est PUREMENT calendaire — la preuve est directe."""

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_modifier_y_t_ne_change_pas_l_interaction(self, jeux_factices, maille):
        """Exige au §8 : modifier y(t) ne doit rien changer."""
        jeu = jeux_factices[maille]
        avant = abl.ajouter_interaction(jeu, maille)[abl.INTERACTION]
        modifie = jeu.copy()
        modifie["nb_transactions"] = modifie["nb_transactions"] * 3 + 17
        apres = abl.ajouter_interaction(modifie, maille)[abl.INTERACTION]
        assert np.array_equal(avant.to_numpy(), apres.to_numpy())

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_modifier_y_t_plus_1_ne_change_pas_l_interaction(
        self, jeux_factices, maille
    ):
        """Exige au §8 : la cible FUTURE ne doit avoir aucun effet."""
        jeu = jeux_factices[maille]
        avant = abl.ajouter_interaction(jeu, maille)[abl.INTERACTION]
        modifie = jeu.copy()
        # On decale la cible d'un cran vers le passe : chaque ligne voit donc
        # une valeur future differente. L'interaction ne doit pas bouger.
        modifie["nb_transactions"] = modifie.groupby(
            "produit", observed=True
        )["nb_transactions"].shift(-1).fillna(0)
        apres = abl.ajouter_interaction(modifie, maille)[abl.INTERACTION]
        assert np.array_equal(avant.to_numpy(), apres.to_numpy())

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_detruire_toutes_les_variables_derivees_ne_change_rien(
        self, jeux_factices, maille
    ):
        """Le controle le plus large : cible, lags et moyennes randomises."""
        jeu = jeux_factices[maille]
        avant = abl.ajouter_interaction(jeu, maille)[abl.INTERACTION]
        generateur = np.random.default_rng(99)
        saccage = jeu.copy()
        for colonne in ("nb_transactions", "lag_1", "moy_4"):
            saccage[colonne] = generateur.normal(size=len(saccage))
        apres = abl.ajouter_interaction(saccage, maille)[abl.INTERACTION]
        assert np.array_equal(avant.to_numpy(), apres.to_numpy())

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_troncature(self, jeux_factices, maille):
        jeu = jeux_factices[maille]
        complet = abl.ajouter_interaction(jeu, maille)[abl.INTERACTION]
        coupure = jeu["date"].quantile(0.7)
        tronque = abl.ajouter_interaction(jeu[jeu["date"] < coupure], maille)
        assert np.array_equal(
            tronque[abl.INTERACTION].to_numpy(),
            complet[jeu["date"] < coupure].to_numpy(),
        )

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_l_interaction_ne_lit_que_deux_colonnes_calendaires(self, maille):
        """Preuve par le CODE : la construction ne cite aucune colonne de cible.

        Une preuve statique complete la preuve empirique : elle resterait
        valable meme si un jeu de test cessait de couvrir un cas.
        """
        source = inspect.getsource(abl.construire_interaction)
        arbre = ast.parse(inspect.cleandoc(source))
        noms = {n.id for n in ast.walk(arbre) if isinstance(n, ast.Name)}
        interdits = {"nb_transactions", "lag_1", "moy_4", "y", "cible"}
        assert not (noms & interdits)

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_verifier_non_fuite_passe(self, jeux_factices, maille):
        table = abl.verifier_non_fuite(jeux_factices[maille], maille)
        assert bool(table["conforme"].all())
        controles = set(table["controle"])
        assert "cible et derivees randomisees" in controles
        assert "troncature" in controles
        assert "disponibilite a l'avance" in controles


# --- Controle des controles ------------------------------------------------------


class TestControleDesControles:
    """Un garde-fou qu'on n'a jamais vu echouer ne prouve rien.

    De VRAIES violations sont injectees, et chaque garde-fou doit les attraper.
    Sans ces tests, un garde-fou casse passerait pour un garde-fou satisfait.
    """

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_une_definition_faussee_est_detectee(
        self, jeux_factices, maille, monkeypatch
    ):
        def faux(creneau, est_ramadan, maille_):
            # Multiplication arbitraire : exactement la representation que le
            # protocole ecarte au §4.
            return (creneau.astype("int32") * (1 + (est_ramadan != 0))).astype("int16")

        monkeypatch.setattr(abl, "construire_interaction", faux)
        with pytest.raises(AssertionError, match="ne vaut pas sa definition"):
            abl.verifier_definition(jeux_factices[maille], maille)

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_des_plages_chevauchantes_sont_detectees(
        self, jeux_factices, maille, monkeypatch
    ):
        """Un decalage trop petit ferait se recouvrir les deux regimes."""
        def faux(creneau, est_ramadan, maille_):
            return (
                creneau.astype("int32")
                + (est_ramadan.fillna(0).astype("int32") != 0).astype("int32") * 2
            ).astype("int16")

        monkeypatch.setattr(abl, "construire_interaction", faux)
        with pytest.raises(AssertionError):
            abl.verifier_definition(jeux_factices[maille], maille)

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_une_dependance_au_lot_est_detectee(
        self, jeux_factices, maille, monkeypatch
    ):
        """LE test central : on reintroduit le defaut de l'encodage cyclique.

        L'origine est lue dans le LOT (``creneau.min()``). Sur le panel complet
        le resultat est correct ; sur un sous-ensemble qui ne contient pas le
        premier creneau, il se decale. C'est exactement le bug corrige, et le
        garde-fou doit le voir.
        """
        def faux(creneau, est_ramadan, maille_):
            periode = abl.periode_de_la_maille(maille_)
            origine = creneau.min()  # <- statistique du LOT : le defaut
            return (
                creneau.astype("int32") - int(origine)
                + (est_ramadan.fillna(0).astype("int32") != 0).astype("int32") * periode
            ).astype("int16")

        monkeypatch.setattr(abl, "construire_interaction", faux)
        with pytest.raises(AssertionError, match="DEPENDANCE AU LOT"):
            abl.verifier_independance_batch(jeux_factices[maille], maille)

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_une_dependance_au_produit_est_detectee(
        self, jeux_factices, maille, monkeypatch
    ):
        """Une interaction qui varierait selon le PRODUIT doit etre attrapee.

        Le sabotage decale l'interaction d'une quantite propre au produit : au
        meme instant, deux produits portent alors deux valeurs differentes, ce
        que le §10 interdit.
        """
        def ajouter_dependant(travail, maille_, actif=True):
            if not actif:
                return travail
            periode = abl.periode_de_la_maille(maille_)
            enrichi = travail.copy()
            decalage = enrichi["produit"].astype(str).map(
                {"A": 0, "B": 1, "C": 2}
            ).fillna(0).astype("int32")
            enrichi[abl.INTERACTION] = (
                enrichi[abl.SOURCE_CRENEAU].astype("int32")
                + (enrichi[abl.SOURCE_RAMADAN].fillna(0).astype("int32") != 0)
                .astype("int32") * periode
                + decalage
            ).astype("int16")
            return enrichi

        monkeypatch.setattr(abl, "ajouter_interaction", ajouter_dependant)
        with pytest.raises(AssertionError, match="depend du produit"):
            abl.verifier_independance_produit(jeux_factices[maille], maille)

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_une_fuite_par_la_cible_est_detectee(
        self, jeux_factices, maille, monkeypatch
    ):
        """Une interaction qui lirait la cible doit etre attrapee."""
        def faux(creneau, est_ramadan, maille_):
            periode = abl.periode_de_la_maille(maille_)
            base = (
                creneau.astype("int32")
                + (est_ramadan.fillna(0).astype("int32") != 0).astype("int32") * periode
            )
            return base.astype("int16")

        # On fabrique une fuite en faisant dependre l'ajout de la cible.
        def ajouter_fuyant(travail, maille_, actif=True):
            if not actif:
                return travail
            enrichi = travail.copy()
            enrichi[abl.INTERACTION] = (
                faux(enrichi[abl.SOURCE_CRENEAU], enrichi[abl.SOURCE_RAMADAN], maille_)
                + enrichi["nb_transactions"].fillna(0).astype("int16")
            ).astype("int16")
            return enrichi

        monkeypatch.setattr(abl, "ajouter_interaction", ajouter_fuyant)
        with pytest.raises(AssertionError, match="FUITE DETECTEE"):
            abl.verifier_non_fuite(jeux_factices[maille], maille)

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_une_insensibilite_au_ramadan_est_detectee(
        self, jeux_factices, maille, monkeypatch
    ):
        """Une interaction qui ignorerait le Ramadan est une constante deguisee."""
        def faux(creneau, est_ramadan, maille_):
            return creneau.astype("int16")

        monkeypatch.setattr(abl, "construire_interaction", faux)
        with pytest.raises(AssertionError, match="Basculer Ramadan"):
            abl.verifier_determinisme(jeux_factices[maille], maille)


# --- Isolation du protocole ------------------------------------------------------


class TestIsolationProtocole:
    """Rien d'autre que l'interaction ne doit changer entre A et B."""

    def test_verifier_isolation_passe(self, config, jeux_factices):
        """Sur le jeu factice, l'isolation doit etre verifiee sans erreur."""
        for maille in abl.MAILLES:
            jeu = jeux_factices[maille].copy()
            table = abl.verifier_isolation(config, jeu, maille)
            assert bool(table["hyperparametres_identiques"].all())
            assert bool(table["aucune_variable_retiree"].all())
            assert bool(table["aucune_variable_modifiee"].all())

    def test_b_a_exactement_une_variable_de_plus_que_a(self, config, jeux_factices):
        for maille in abl.MAILLES:
            table = abl.verifier_isolation(config, jeux_factices[maille], maille)
            n_a = int(table.loc[table["configuration"] == "A", "n_variables"].iloc[0])
            n_b = int(table.loc[table["configuration"] == "B", "n_variables"].iloc[0])
            assert n_b == n_a + 1

    def test_une_variable_retiree_est_detectee(self, config, jeux_factices):
        def ampute(travail, maille_, actif=True):
            enrichi = travail.copy()
            if actif:
                enrichi[abl.INTERACTION] = 1
            return enrichi.drop(columns=["creneau"])

        maille = abl.MAILLES[0]
        original = abl.ajouter_interaction
        abl.ajouter_interaction = ampute
        try:
            with pytest.raises(AssertionError, match="RETIREES"):
                abl.verifier_isolation(config, jeux_factices[maille], maille)
        finally:
            abl.ajouter_interaction = original

    def test_une_variable_supplementaire_est_detectee(self, config, jeux_factices):
        """Le protocole impose UNE seule feature nouvelle."""
        def trop(travail, maille_, actif=True):
            enrichi = travail.copy()
            if actif:
                enrichi[abl.INTERACTION] = 1
                enrichi["bonus_interdit"] = 2
            return enrichi

        maille = abl.MAILLES[0]
        original = abl.ajouter_interaction
        abl.ajouter_interaction = trop
        try:
            with pytest.raises(AssertionError, match="inattendues"):
                abl.verifier_isolation(config, jeux_factices[maille], maille)
        finally:
            abl.ajouter_interaction = original

    def test_une_variable_existante_modifiee_est_detectee(self, config, jeux_factices):
        def modifie(travail, maille_, actif=True):
            enrichi = travail.copy()
            enrichi["creneau"] = enrichi["creneau"] + 1  # sabotage
            if actif:
                enrichi[abl.INTERACTION] = 1
            return enrichi

        maille = abl.MAILLES[0]
        original = abl.ajouter_interaction
        abl.ajouter_interaction = modifie
        try:
            with pytest.raises(AssertionError, match="modifiee"):
                abl.verifier_isolation(config, jeux_factices[maille], maille)
        finally:
            abl.ajouter_interaction = original


# --- Conformite au protocole (interdictions absolues) ----------------------------


class TestConformiteAuProtocole:
    """Les interdictions du §28, verifiees sur le CODE lui-meme."""

    @pytest.fixture(scope="class")
    @classmethod
    def arbre(cls):
        return ast.parse(inspect.getsource(abl))

    def test_optuna_n_est_jamais_importe(self, arbre):
        for noeud in ast.walk(arbre):
            if isinstance(noeud, ast.Import):
                assert all("optuna" not in a.name for a in noeud.names)
            if isinstance(noeud, ast.ImportFrom):
                assert "optuna" not in (noeud.module or "")

    def test_le_test_scelle_n_est_jamais_ouvert(self, arbre):
        """Ni appel ni import de ``charger_test``."""
        for noeud in ast.walk(arbre):
            if isinstance(noeud, ast.ImportFrom):
                assert all(a.name != "charger_test" for a in noeud.names)
            if isinstance(noeud, ast.Call):
                cible = noeud.func
                nom = getattr(cible, "attr", None) or getattr(cible, "id", None)
                assert nom != "charger_test"

    def test_aucun_autre_modele_n_est_importe(self, arbre):
        """Ni XGBoost, ni CatBoost, ni Tweedie : LightGBM seul."""
        interdits = ("xgboost", "catboost", "prophet", "deepar", "chronos", "rnn")
        for noeud in ast.walk(arbre):
            if isinstance(noeud, ast.ImportFrom):
                assert not any(m in (noeud.module or "") for m in interdits)
            if isinstance(noeud, ast.Import):
                for alias in noeud.names:
                    assert not any(m in alias.name for m in interdits)

    def test_la_maille_jour_est_absente(self):
        assert abl.MAILLES == ("15min", "heure")

    def test_les_folds_sont_ceux_de_reference(self):
        """Les constantes viennent de ``run_backtest_objectifs``, jamais redefinies."""
        from src.models import run_backtest_objectifs as ref

        assert abl.JOURS_VALIDATION is ref.JOURS_VALIDATION
        assert abl.PAS_JOURS is ref.PAS_JOURS
        assert abl.JOURS_TRAIN_MINIMUM is ref.JOURS_TRAIN_MINIMUM
        assert abl.generer_fenetres is ref.generer_fenetres

    def test_l_objectif_poisson_est_inchange(self, config):
        assert config["modele_lgbm"]["objective"] == "poisson"

    def test_la_graine_est_42(self, config):
        assert int(config["modele_lgbm"]["seed"]) == 42

    def test_la_cible_est_inchangee(self, arbre):
        source = inspect.getsource(abl)
        assert "nb_transactions" in source

    def test_les_metriques_exigees_sont_presentes(self):
        """Le §15 exige au minimum MAE, MASE, RMSE et biais signe."""
        for metrique in ("mae", "mase", "rmse", "biais"):
            assert metrique in abl.METRIQUES

    def test_la_zone_morte_est_celle_du_projet(self):
        assert abl.ZONE_MORTE_PCT == 2.0

    def test_l_encodage_cyclique_n_est_pas_touche(self, arbre):
        """Le §7 interdit de modifier ``_cyclique``. On ne l'importe meme pas."""
        source = inspect.getsource(abl)
        assert "_cyclique" not in source
        assert "ORIGINE_CRENEAU" not in source

    def test_une_seule_interaction_est_definie(self):
        """Le §4 interdit les representations concurrentes."""
        assert isinstance(abl.INTERACTION, str)

    def test_le_pipeline_principal_n_est_pas_ecrit(self, arbre):
        """Aucune ecriture dans ``features_*.parquet`` ni dans ``src/features``."""
        source = inspect.getsource(abl)
        assert "features_15min" not in source
        assert "to_parquet(CHEMIN_RESULTATS" in source.replace(" ", "")


# --- Verdict ---------------------------------------------------------------------


class TestVerdict:
    """La grille de decision du §22, verifiee sur des cas construits."""

    @staticmethod
    def _ensemble(gain_global, gain_ramadan, gagnees=6, ameliores=0, degrades=0,
                  ecart_type=0.05, gain_absolu=0.001):
        bloc = {
            "global": pd.DataFrame([
                {"configuration": "A", "gain_mae_pct": 0.0},
                {
                    "configuration": "B",
                    "gain_mae_pct": gain_global,
                    "fenetres_gagnees": gagnees,
                    "fenetres_total": 11,
                    "produits_ameliores": ameliores,
                    "produits_degrades": degrades,
                    "ecart_type_delta_inter_fenetres": ecart_type,
                    "gain_mae_absolu": gain_absolu,
                },
            ]),
            "par_regime": pd.DataFrame([
                {"regime": "Ramadan", "gain_mae_pct": gain_ramadan},
                {"regime": "hors Ramadan", "gain_mae_pct": 0.0},
            ]),
            "couverture": pd.DataFrame([{"fenetre_testable": True}] * 2),
        }
        return {"blocs": {"15min": bloc}}

    def test_aucun_apport(self):
        v = abl.verdict_global(self._ensemble(0.1, 0.3))["15min"]
        assert v["verdict"].startswith("C")

    def test_degradation(self):
        v = abl.verdict_global(
            self._ensemble(-4.0, -3.0, gagnees=2, gain_absolu=0.5)
        )["15min"]
        assert v["verdict"].startswith("D")

    def test_amelioration_robuste_exige_un_gain_en_ramadan(self):
        """LE critere propre a cette experience.

        Un gain global fort mais NEGATIF pendant le Ramadan est incoherent avec
        l'hypothese : il ne peut pas venir de l'information ajoutee. Il ne doit
        donc jamais donner le verdict A.
        """
        v = abl.verdict_global(
            self._ensemble(3.0, -1.0, gagnees=8, ameliores=3, gain_absolu=0.5)
        )["15min"]
        assert not v["verdict"].startswith("A")
        assert v["gain_coherent_avec_hypothese"] is False

    def test_amelioration_robuste(self):
        v = abl.verdict_global(
            self._ensemble(3.0, 5.0, gagnees=8, ameliores=3, gain_absolu=0.5)
        )["15min"]
        assert v["verdict"].startswith("A")
        assert v["gain_coherent_avec_hypothese"] is True

    def test_le_verdict_rapporte_les_deux_gains(self):
        v = abl.verdict_global(self._ensemble(0.1, 4.2))["15min"]
        assert "gain_mae_pct_global" in v
        assert "gain_mae_pct_ramadan" in v
        assert "gain_mae_pct_hors_ramadan" in v
