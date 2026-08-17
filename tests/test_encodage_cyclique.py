"""Correction de l'encodage cyclique — determinisme et independance du lot.

CE QUE CES TESTS DEMONTRENT
---------------------------
L'audit du feature engineering avait identifie un defaut latent : ``_cyclique``
prenait pour origine du cycle ``valeurs.min()``, c'est-a-dire le **minimum present
dans le lot**. La representation d'un instant dependait donc des autres lignes
presentes a cote de lui.

Le defaut etait invisible a l'entrainement — le panel complet contient toujours
l'origine reelle — et se manifestait au **service**, ou l'on score un seul creneau
a l'horizon t+1 : le creneau 73 (18 h 00) recevait ``sin = 0``, l'encodage de
minuit.

Ces tests etablissent la propriete qui remplace ce comportement :

    Pour un meme instant, l'encodage est identique quel que soit le lot.

    complet(18:00) == partiel(18:00) == ligne_unique(18:00)

et ils verifient qu'aucune autre variable n'a bouge.

CONVENTION DU PROJET, NON INVENTEE
----------------------------------
Les origines sont celles du domaine, constatees dans la configuration et dans les
jeux deja construits — la correction les DECLARE, elle ne les change pas :

* ``creneau`` a 15 min : 1 a 96 (``config.grille.convention_slot = "1-96"``),
  origine **1**, periode **96** ;
* ``creneau`` a l'heure : 0 a 23, origine **0**, periode **24** ;
* ``jour_semaine`` : ``dt.dayofweek``, lundi = 0, origine **0**, periode **7**.

Consequence verifiee par ``TestNonRegressionValeurs`` : sur un lot complet, les
valeurs produites sont **identiques au bit pres** a celles d'avant correction.
Les jeux ``features_*.parquet`` et les resultats publies restent valides.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from src.features import temporal_features as tf

CONFIG = {"grille": {"slots_par_jour": 96}}

# Tolerance des comparaisons. Les colonnes sont en float32 : deux calculs du meme
# angle doivent donner le MEME bit, on exige donc l'egalite exacte partout ou
# c'est possible, et cette tolerance ne sert qu'aux comparaisons a une valeur
# theorique calculee en float64.
TOLERANCE = 1e-6


def _panel_15min(jours: int = 2, produits: tuple[str, ...] = ("A",)) -> pd.DataFrame:
    """Panel 15 minutes complet : les 96 creneaux de chaque journee."""
    lignes = []
    for produit in produits:
        for jour in range(jours):
            for slot in range(1, 97):
                date = pd.Timestamp("2025-06-02") + pd.Timedelta(days=jour)
                lignes.append({
                    "produit": produit,
                    "date": date,
                    "slot": slot,
                    "horodatage": date + pd.Timedelta(minutes=15 * (slot - 1)),
                    "nb_transactions": float(slot),
                })
    return pd.DataFrame(lignes)


def _panel_horaire(jours: int = 2) -> pd.DataFrame:
    lignes = []
    for jour in range(jours):
        for heure in range(24):
            date = pd.Timestamp("2025-06-02") + pd.Timedelta(days=jour)
            lignes.append({
                "produit": "A", "date": date, "heure": heure,
                "horodatage": date + pd.Timedelta(hours=heure),
                "nb_transactions": float(heure),
            })
    return pd.DataFrame(lignes)


def _cycliques(df: pd.DataFrame, maille: str) -> pd.DataFrame:
    return tf.ajouter_variables_temporelles(df.copy(), maille, CONFIG)


# --- 1. Le defaut corrige : independance du lot ---------------------------------


class TestIndependanceDuLot:
    """La propriete fondamentale : meme instant -> meme encodage, toujours."""

    def test_encoding_cyclique_independant_du_batch(self):
        """Lot complet contre sous-ensemble, sur les instants remarquables.

        Couvre le debut du cycle (00:00), le milieu (12:00), la fin (23:45) et
        les valeurs qui encadrent la frontiere — c'est la ou une erreur d'origine
        se voit le mieux.
        """
        complet = _cycliques(_panel_15min(), "15min")
        reference = complet.drop_duplicates("creneau").set_index("creneau")

        # Sous-ensemble : uniquement l'apres-midi.
        partiel_source = _panel_15min()
        partiel_source = partiel_source[partiel_source["slot"] >= 49]
        partiel = _cycliques(partiel_source, "15min").drop_duplicates(
            "creneau"
        ).set_index("creneau")

        for slot in (49, 73, 96):
            for colonne in ("creneau_sin", "creneau_cos"):
                assert partiel.loc[slot, colonne] == reference.loc[slot, colonne], (
                    f"creneau {slot} : {colonne} depend du lot"
                )

    @pytest.mark.parametrize("slot,libelle", [
        (1, "00:00 — debut du cycle"),
        (25, "06:00"),
        (49, "12:00 — milieu du cycle"),
        (73, "18:00"),
        (96, "23:45 — fin du cycle"),
    ])
    def test_chaque_instant_remarquable_est_stable(self, slot, libelle):
        """Chaque creneau isole doit valoir ce qu'il vaut dans le panel complet."""
        reference = _cycliques(_panel_15min(), "15min")
        attendu = reference[reference["slot"] == slot].iloc[0]

        seul = _panel_15min()
        seul = seul[seul["slot"] == slot]
        obtenu = _cycliques(seul, "15min").iloc[0]

        assert obtenu["creneau_sin"] == attendu["creneau_sin"], libelle
        assert obtenu["creneau_cos"] == attendu["creneau_cos"], libelle

    def test_lots_disjoints_matin_et_soir(self):
        """Deux lots disjoints ne partagent aucun creneau : leurs encodages
        doivent malgre tout coincider avec ceux du panel complet."""
        complet = _cycliques(_panel_15min(), "15min")
        reference = complet.drop_duplicates("creneau").set_index("creneau")

        source = _panel_15min()
        matin = _cycliques(source[source["slot"] <= 48], "15min")
        soir = _cycliques(source[source["slot"] > 48], "15min")

        for bloc in (matin, soir):
            for _, ligne in bloc.drop_duplicates("creneau").iterrows():
                slot = int(ligne["creneau"])
                assert ligne["creneau_sin"] == reference.loc[slot, "creneau_sin"]
                assert ligne["creneau_cos"] == reference.loc[slot, "creneau_cos"]

    def test_ordre_des_lignes_sans_effet(self):
        """Melanger les lignes ne doit rien changer."""
        source = _panel_15min()
        attendu = _cycliques(source, "15min")
        melange = source.sample(frac=1.0, random_state=7)
        obtenu = _cycliques(melange, "15min").loc[attendu.index]
        for colonne in ("creneau_sin", "creneau_cos",
                        "jour_semaine_sin", "jour_semaine_cos"):
            assert np.array_equal(
                attendu[colonne].to_numpy(), obtenu[colonne].to_numpy()
            ), colonne

    @pytest.mark.parametrize("graine", [0, 1, 2, 3, 4])
    def test_invariance_sur_sous_ensembles_aleatoires(self, graine):
        """Sur des sous-ensembles tires au hasard, toutes les lignes communes
        doivent porter exactement le meme encodage."""
        source = _panel_15min(jours=3)
        complet = _cycliques(source, "15min")
        echantillon = source.sample(frac=0.3, random_state=graine)
        partiel = _cycliques(echantillon, "15min")

        commun = complet.loc[echantillon.index]
        for colonne in ("creneau_sin", "creneau_cos",
                        "jour_semaine_sin", "jour_semaine_cos"):
            assert np.allclose(
                commun[colonne].to_numpy(), partiel[colonne].to_numpy(),
                rtol=0, atol=0,
            ), f"{colonne} varie selon le sous-ensemble (graine {graine})"

    def test_jour_semaine_independant_du_lot(self):
        """Le cycle hebdomadaire souffrait du meme defaut, en pire : scorer une
        seule journee faussait les 96 lignes de ce jour."""
        semaine = pd.concat([
            _panel_15min().assign(date=pd.Timestamp("2025-06-02") + pd.Timedelta(days=d))
            for d in range(7)
        ], ignore_index=True)
        complet = _cycliques(semaine, "15min")
        reference = complet.drop_duplicates("jour_semaine").set_index("jour_semaine")

        for decalage in range(7):
            un_jour = semaine[
                semaine["date"] == pd.Timestamp("2025-06-02") + pd.Timedelta(days=decalage)
            ]
            obtenu = _cycliques(un_jour, "15min").iloc[0]
            jour = int(obtenu["jour_semaine"])
            assert obtenu["jour_semaine_sin"] == reference.loc[jour, "jour_semaine_sin"]
            assert obtenu["jour_semaine_cos"] == reference.loc[jour, "jour_semaine_cos"]


# --- 2. Train contre scoring -----------------------------------------------------


class TestTrainContreScoring:
    """Reproduction exacte du scenario decrit par l'audit."""

    def test_scoring_une_seule_ligne_egale_le_train(self):
        """LE test du defaut : une ligne unique a l'horizon t+1.

        Avant correction, ``creneau_sin`` valait 0 pour 18 h 00 — l'encodage de
        minuit — parce que le minimum du lot valait 73. Apres correction, la
        valeur est celle du train.
        """
        train = _cycliques(_panel_15min(jours=30), "15min")
        attendu = train[train["slot"] == 73].iloc[0]

        scoring = pd.DataFrame([{
            "produit": "A",
            "date": pd.Timestamp("2026-06-02"),
            "slot": 73,
            "horodatage": pd.Timestamp("2026-06-02 18:00"),
            "nb_transactions": np.nan,
        }])
        obtenu = _cycliques(scoring, "15min").iloc[0]

        assert obtenu["creneau"] == 73
        assert obtenu["creneau_sin"] == attendu["creneau_sin"]
        assert obtenu["creneau_cos"] == attendu["creneau_cos"]
        # Et la valeur est bien celle de 18 h 00, pas celle de minuit.
        assert float(obtenu["creneau_sin"]) == pytest.approx(
            np.sin(2 * np.pi * 72 / 96), abs=TOLERANCE
        )
        assert float(obtenu["creneau_sin"]) != pytest.approx(0.0, abs=1e-3)

    def test_scoring_d_une_journee_entiere_egale_le_train(self):
        """Cas intermediaire : 96 lignes, mais un seul jour de semaine."""
        semaine = pd.concat([
            _panel_15min().assign(date=pd.Timestamp("2025-06-02") + pd.Timedelta(days=d))
            for d in range(7)
        ], ignore_index=True)
        train = _cycliques(semaine, "15min")
        cible = pd.Timestamp("2025-06-05")  # un jeudi
        attendu = train[train["date"] == cible]

        scoring = _cycliques(semaine[semaine["date"] == cible], "15min")
        for colonne in ("creneau_sin", "creneau_cos",
                        "jour_semaine_sin", "jour_semaine_cos"):
            assert np.array_equal(
                attendu[colonne].to_numpy(), scoring[colonne].to_numpy()
            ), colonne

    def test_maille_horaire_aussi(self):
        """Le defaut touchait les trois mailles ; la correction aussi."""
        train = _cycliques(_panel_horaire(jours=10), "heure")
        attendu = train[train["heure"] == 18].iloc[0]

        seule = pd.DataFrame([{
            "produit": "A", "date": pd.Timestamp("2026-06-02"), "heure": 18,
            "horodatage": pd.Timestamp("2026-06-02 18:00"), "nb_transactions": np.nan,
        }])
        obtenu = _cycliques(seule, "heure").iloc[0]
        assert obtenu["creneau_sin"] == attendu["creneau_sin"]
        assert obtenu["creneau_cos"] == attendu["creneau_cos"]
        assert float(obtenu["creneau_sin"]) == pytest.approx(
            np.sin(2 * np.pi * 18 / 24), abs=TOLERANCE
        )


# --- 3. Proprietes mathematiques -------------------------------------------------


class TestProprietesMathematiques:
    """Ce qu'un encodage cyclique doit verifier, independamment de la convention."""

    @pytest.mark.parametrize("maille", ["15min", "heure"])
    def test_cercle_unite(self, maille):
        source = _panel_15min() if maille == "15min" else _panel_horaire()
        out = _cycliques(source, maille)
        for prefixe in ("creneau", "jour_semaine"):
            norme = out[f"{prefixe}_sin"] ** 2 + out[f"{prefixe}_cos"] ** 2
            assert np.allclose(norme, 1.0, atol=1e-5), prefixe

    def test_bornes(self):
        out = _cycliques(_panel_15min(jours=7), "15min")
        for colonne in ("creneau_sin", "creneau_cos",
                        "jour_semaine_sin", "jour_semaine_cos"):
            assert out[colonne].min() >= -1.0 - TOLERANCE
            assert out[colonne].max() <= 1.0 + TOLERANCE

    def test_continuite_a_la_frontiere_du_cycle(self):
        """23:45 doit etre plus proche de 00:00 que de midi.

        C'est la raison d'etre de l'encodage : sans lui, 96 et 1 sont aux deux
        extremites d'une echelle ordinale.
        """
        out = _cycliques(_panel_15min(), "15min").drop_duplicates("creneau")
        table = out.set_index("creneau")[["creneau_sin", "creneau_cos"]]
        minuit = table.loc[1].to_numpy(dtype=float)
        dernier = table.loc[96].to_numpy(dtype=float)
        midi = table.loc[49].to_numpy(dtype=float)
        assert np.hypot(*(dernier - minuit)) < np.hypot(*(dernier - midi))

    def test_origine_du_cycle_recoit_l_angle_zero(self):
        """La convention du projet : creneau 1 = 00 h 00 -> sin 0, cos 1."""
        out = _cycliques(_panel_15min(), "15min")
        premier = out[out["creneau"] == 1].iloc[0]
        assert float(premier["creneau_sin"]) == pytest.approx(0.0, abs=TOLERANCE)
        assert float(premier["creneau_cos"]) == pytest.approx(1.0, abs=TOLERANCE)

    def test_periodicite_le_meme_creneau_deux_jours_de_suite(self):
        """La variable represente une POSITION dans le cycle, pas une date."""
        out = _cycliques(_panel_15min(jours=2), "15min")
        for slot in (1, 49, 73, 96):
            valeurs = out[out["creneau"] == slot][["creneau_sin", "creneau_cos"]]
            assert valeurs.nunique().sum() == 2, (
                f"creneau {slot} : l'encodage varie d'un jour a l'autre"
            )

    def test_periodicite_le_meme_jour_deux_semaines_de_suite(self):
        """Le cycle hebdomadaire se referme aussi."""
        deux_semaines = pd.concat([
            _panel_15min(jours=1).assign(
                date=pd.Timestamp("2025-06-02") + pd.Timedelta(days=d)
            )
            for d in range(14)
        ], ignore_index=True)
        out = _cycliques(deux_semaines, "15min")
        for jour in range(7):
            bloc = out[out["jour_semaine"] == jour]
            assert bloc["jour_semaine_sin"].nunique() == 1
            assert bloc["jour_semaine_cos"].nunique() == 1


# --- 4. Le calcul ne depend que du temps -----------------------------------------


class TestDependanceUniquementTemporelle:
    """L'encodage ne doit dependre d'aucune autre colonne."""

    def test_changer_la_cible_ne_change_rien(self):
        source = _panel_15min()
        avant = _cycliques(source, "15min")
        modifie = source.copy()
        modifie["nb_transactions"] = modifie["nb_transactions"] * 1000 + 7
        apres = _cycliques(modifie, "15min")
        for colonne in ("creneau_sin", "creneau_cos",
                        "jour_semaine_sin", "jour_semaine_cos"):
            assert np.array_equal(avant[colonne].to_numpy(), apres[colonne].to_numpy())

    def test_changer_le_produit_ne_change_rien(self):
        source = _panel_15min()
        avant = _cycliques(source, "15min")
        modifie = source.copy()
        modifie["produit"] = "AUTRE"
        apres = _cycliques(modifie, "15min")
        for colonne in ("creneau_sin", "creneau_cos"):
            assert np.array_equal(avant[colonne].to_numpy(), apres[colonne].to_numpy())

    def test_isolation_par_produit(self):
        """Retirer un produit ne doit pas changer l'encodage de l'autre."""
        deux = _panel_15min(produits=("A", "B"))
        avec = _cycliques(deux, "15min")
        avec_a = avec[avec["produit"] == "A"].reset_index(drop=True)

        seul = _cycliques(deux[deux["produit"] == "A"], "15min").reset_index(drop=True)
        for colonne in ("creneau_sin", "creneau_cos",
                        "jour_semaine_sin", "jour_semaine_cos"):
            assert np.array_equal(
                avec_a[colonne].to_numpy(), seul[colonne].to_numpy()
            ), colonne

    def test_changer_le_timestamp_change_l_encodage(self):
        """Controle du controle : l'encodage doit bien SUIVRE le temps.

        Un encodage constant passerait tous les tests d'invariance precedents.
        """
        source = _panel_15min()
        out = _cycliques(source, "15min")
        # Le sinus est symetrique : 96 creneaux donnent 50 valeurs distinctes
        # (et non 96). Le couple (sin, cos) est en revanche injectif.
        assert out["creneau_sin"].nunique() == 50
        assert len(out[["creneau_sin", "creneau_cos"]].drop_duplicates()) == 96
        assert out.loc[out["creneau"] == 1, "creneau_sin"].iloc[0] != (
            out.loc[out["creneau"] == 49, "creneau_sin"].iloc[0]
        )


# --- 5. Reproductibilite et non-regression ---------------------------------------


class TestReproductibilite:
    def test_deux_executions_donnent_le_meme_resultat(self):
        source = _panel_15min(jours=3)
        premier = _cycliques(source, "15min")
        second = _cycliques(source, "15min")
        pd.testing.assert_frame_equal(premier, second)


class TestNonRegressionValeurs:
    """La correction ne doit RIEN changer sur un lot complet.

    C'est ce qui garantit que ``features_*.parquet`` et tous les resultats deja
    publies restent valides : l'ancienne implementation, sur un lot complet,
    calculait exactement ces valeurs.
    """

    def test_valeurs_identiques_a_l_ancienne_convention_sur_lot_complet(self):
        source = _panel_15min(jours=7)
        obtenu = _cycliques(source, "15min")

        # Ancienne implementation, reproduite a l'identique.
        creneau = source["slot"].astype("int16")
        angle = 2 * np.pi * (creneau - creneau.min()) / 96
        assert np.array_equal(
            obtenu["creneau_sin"].to_numpy(), np.sin(angle).astype("float32").to_numpy()
        )
        assert np.array_equal(
            obtenu["creneau_cos"].to_numpy(), np.cos(angle).astype("float32").to_numpy()
        )

        jsem = pd.to_datetime(source["date"]).dt.dayofweek.astype("int8")
        angle_j = 2 * np.pi * (jsem - jsem.min()) / 7
        assert np.array_equal(
            obtenu["jour_semaine_sin"].to_numpy(),
            np.sin(angle_j).astype("float32").to_numpy(),
        )

    def test_colonnes_produites_inchangees(self):
        source = _panel_15min()
        out = _cycliques(source, "15min")
        ajoutees = [c for c in out.columns if c not in source.columns]
        assert ajoutees == tf.colonnes_produites("15min")

    def test_correction_cyclique_ne_modifie_pas_les_autres_features(self):
        """Aucune variable non cyclique ne doit avoir bouge.

        Comparaison exhaustive : nombre de lignes, index, ordre, noms, types et
        valeurs de toutes les colonnes hors ``*_sin``/``*_cos``.
        """
        source = _panel_15min(jours=5, produits=("A", "B"))
        out = _cycliques(source, "15min")

        assert len(out) == len(source)
        assert out.index.equals(source.index)
        for colonne in source.columns:
            assert out[colonne].dtype == source[colonne].dtype, colonne
            if pd.api.types.is_numeric_dtype(source[colonne]):
                assert np.array_equal(
                    out[colonne].to_numpy(), source[colonne].to_numpy(), equal_nan=True
                ), colonne
            else:
                assert out[colonne].equals(source[colonne]), colonne

        non_cycliques = [c for c in tf.colonnes_produites("15min")
                         if not c.endswith(("_sin", "_cos"))]
        attendus = {
            "creneau": source["slot"].astype("int16"),
            "jour_semaine": pd.to_datetime(source["date"]).dt.dayofweek.astype("int8"),
            "jour_du_mois": pd.to_datetime(source["date"]).dt.day.astype("int8"),
            "mois": pd.to_datetime(source["date"]).dt.month.astype("int8"),
        }
        for colonne, attendu in attendus.items():
            assert colonne in non_cycliques
            assert np.array_equal(out[colonne].to_numpy(), attendu.to_numpy()), colonne


# --- 6. Le code ne doit plus dependre du lot -------------------------------------


class TestCodeSansStatistiqueDuLot:
    """Verification structurelle, en plus des verifications de comportement."""

    def test_cyclique_n_utilise_aucune_statistique_du_lot(self):
        """``_cyclique`` ne doit plus appeler min/max/mean/std sur les donnees.

        Un test de comportement peut passer par chance sur un jeu bien choisi ;
        celui-ci lit le code et interdit la construction fautive elle-meme.
        """
        source = inspect.getsource(tf._cyclique)
        corps = source.split('"""')[-1]  # apres la docstring
        for interdit in (".min()", ".max()", ".mean()", ".std()", ".median()"):
            assert interdit not in corps, (
                f"_cyclique utilise {interdit} : la phase du cycle redevient "
                "dependante du lot"
            )

    def test_origine_est_un_parametre_explicite(self):
        signature = inspect.signature(tf._cyclique)
        assert "origine" in signature.parameters

    def test_origines_declarees_conformes_au_domaine(self):
        """Les origines sont celles de la convention du projet.

        ``convention_slot: "1-96"`` impose l'origine 1 a 15 minutes ; ``heure``
        est un numero d'heure de 0 a 23 ; ``dayofweek`` place lundi a 0.
        """
        assert tf.ORIGINE_CRENEAU == {"15min": 1, "heure": 0}
        assert tf.ORIGINE_JOUR_SEMAINE == 0
        assert tf.PERIODE_INTRA_JOURNALIERE == {"15min": 96, "heure": 24, "jour": None}
        assert tf.PERIODE_HEBDOMADAIRE == 7
