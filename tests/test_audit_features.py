"""Audit du feature engineering existant — tests de PROPRIETES du pipeline.

Ces tests n'ajoutent aucune variable et n'en modifient aucune. Ils verifient que
les variables **deja construites** possedent bien les proprietes que le projet
leur prete. Ils sont ecrits pour echouer si une evolution future casse l'une de
ces proprietes.

CE QUI EST VERIFIE, ET POURQUOI CHAQUE CONTROLE EXISTE
------------------------------------------------------
1. **Semantique TEMPORELLE des decalages.** ``lag_96`` doit signifier « 96
   creneaux de 15 minutes plus tot », c'est-a-dire 24 heures — et non « 96 lignes
   plus haut dans le tableau ». La distinction n'est pas theorique : le jeu
   15 minutes contient **734 discontinuites** de grille, creees par le filtre de
   montee en charge. Sur un panel troue, un decalage positionnel et un decalage
   temporel ne designent pas le meme instant.

2. **Passe strict des fenetres glissantes.** ``moy_4(t)`` doit valoir la moyenne
   de ``y(t-4)…y(t-1)`` et jamais inclure ``y(t)``.

3. **Isolation des produits.** Sur un panel multi-produits, les dernieres
   periodes du produit A ne doivent jamais fuir dans les premieres du produit B.

4. **Horizon t+1.** Modifier ``y(t+1)`` ne doit modifier aucune variable de t.

5. **Disponibilite des variables calendaires.** Elles decrivent des dates connues
   a l'avance : leur valeur ne doit pas dependre de la longueur de l'historique.

Les tests portent sur des donnees SYNTHETIQUES deterministes, ce qui les rend
rapides et independants des artefacts locaux. Les controles equivalents menes sur
les 2 020 182 lignes reelles sont rapportes dans
``reports/audit_feature_engineering.md`` — ils ne sont pas rejoues ici, ou ils
prendraient plusieurs minutes et dependraient de fichiers non versionnes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import lag_rolling_features as lrf
from src.features import temporal_features as tf


# --- Fabriques de jeux synthetiques ---------------------------------------------


def _panel(n_periodes: int = 900, produits: tuple[str, ...] = ("A",),
           valeurs: dict[str, float] | None = None) -> pd.DataFrame:
    """Panel 15 minutes SANS trou, trie comme le pipeline l'exige.

    La grille est reconstituee exactement comme le pipeline : ``date`` avance
    d'un jour tous les 96 creneaux, ``slot`` cycle de 1 a 96, et
    ``_horodatage`` est l'instant reel. C'est cet horodatage qui sert de cle de
    tri dans ``build_features``.
    """
    generateur = np.random.default_rng(42)
    lignes = []
    for produit in produits:
        for i in range(n_periodes):
            if valeurs is not None:
                y = valeurs[produit]
            else:
                y = float(generateur.poisson(5))
            lignes.append({
                "produit": produit,
                "date": pd.Timestamp("2025-01-01") + pd.Timedelta(days=i // 96),
                "slot": i % 96 + 1,
                "_horodatage": pd.Timestamp("2025-01-01") + pd.Timedelta(minutes=15 * i),
                "nb_transactions": y,
            })
    return pd.DataFrame(lignes).sort_values(
        ["produit", "_horodatage"], kind="mergesort"
    ).reset_index(drop=True)


def _construire(df: pd.DataFrame, decalages, fenetres, meme_creneau=(7,)) -> pd.DataFrame:
    """Applique la chaine de variables du pipeline, dans son ordre reel."""
    resultat = lrf.ajouter_decalages(df, list(decalages))
    resultat = lrf.ajouter_fenetres_glissantes(resultat, list(fenetres))
    resultat = lrf.ajouter_fenetres_meme_creneau(resultat, list(meme_creneau), "15min")
    return resultat


# --- 1. Semantique temporelle des decalages -------------------------------------


class TestSemantiqueDesLags:
    """``lag_k(t)`` doit valoir ``y(t-k)``, pour la bonne definition de « t-k »."""

    @pytest.mark.parametrize("k", [1, 2, 3, 4, 96, 672])
    def test_lag_k_vaut_y_de_t_moins_k(self, k):
        """Le controle nominal, sur grille complete."""
        df = _panel(n_periodes=1500)
        construit = _construire(df, [k], [4])
        attendu = df["nb_transactions"].shift(k)
        assert np.array_equal(
            construit[f"lag_{k}"].astype("float64").to_numpy(),
            attendu.astype("float64").to_numpy(),
            equal_nan=True,
        ), f"lag_{k} ne vaut pas y(t-{k})"

    def test_lag_96_correspond_a_24_heures(self):
        """``lag_96`` doit designer le MEME CRENEAU la veille.

        Formulation en duree et non en nombre de lignes : c'est la propriete
        metier, et c'est elle qui casse si la grille se troue.
        """
        df = _panel(n_periodes=1500)
        construit = _construire(df, [96], [4])
        horodatage = df["_horodatage"]
        valide = construit["lag_96"].notna()

        # L'instant source doit etre exactement 24 h avant l'instant courant.
        source = horodatage.shift(96)
        ecart = (horodatage - source)[valide]
        assert (ecart == pd.Timedelta(hours=24)).all()
        # Et le creneau du jour doit etre identique.
        assert (df["slot"].shift(96)[valide] == df["slot"][valide]).all()

    def test_lag_672_correspond_a_7_jours(self):
        """``lag_672`` doit designer le meme creneau, meme jour de la semaine."""
        df = _panel(n_periodes=2200)
        construit = _construire(df, [672], [4])
        valide = construit["lag_672"].notna()
        ecart = (df["_horodatage"] - df["_horodatage"].shift(672))[valide]
        assert (ecart == pd.Timedelta(days=7)).all()
        assert (df["slot"].shift(672)[valide] == df["slot"][valide]).all()

    def test_trou_de_grille_decale_le_lag_positionnel(self):
        """**Le controle le plus important de cet audit.**

        Le pipeline calcule ses decalages par ``groupby(...).shift(k)``, qui est
        POSITIONNEL. Sur une grille complete, position et temps coincident. Si
        des lignes sont retirees AVANT le calcul, ils divergent.

        Ce test documente et verrouille ce comportement : il montre qu'un trou
        creuse AVANT le calcul fait pointer ``lag_1`` sur un instant plus ancien
        que ``t-1``. C'est la raison pour laquelle l'ordre du pipeline —
        variables construites sur la grille COMPLETE, lignes retirees ENSUITE —
        est une propriete de correction et non un detail d'implementation.
        """
        complet = _panel(n_periodes=400)
        # On retire 5 creneaux au milieu, AVANT de construire les variables.
        troue = complet.drop(complet.index[200:205]).reset_index(drop=True)
        construit = _construire(troue, [1], [4])

        # La ligne qui suit immediatement le trou.
        apres_trou = construit.index[200]
        ecart = (
            construit.loc[apres_trou, "_horodatage"]
            - troue.loc[apres_trou - 1, "_horodatage"]
        )
        assert ecart == pd.Timedelta(minutes=90), (
            "le trou devrait faire pointer lag_1 sur t-6 creneaux"
        )
        # lag_1 vaut la valeur de la ligne precedente, pas celle de t-1 reel.
        assert construit.loc[apres_trou, "lag_1"] == troue.loc[apres_trou - 1, "nb_transactions"]

    def test_ordre_du_pipeline_preserve_la_semantique_temporelle(self):
        """L'ordre reel du pipeline neutralise le piege precedent.

        ``build_features`` construit les decalages sur la grille COMPLETE (etape
        6) et ne retire les lignes de montee en charge qu'ENSUITE (etape 7). Les
        valeurs stockees restent donc temporellement exactes, meme sur les lignes
        qui bordent un trou apparu apres coup.
        """
        complet = _panel(n_periodes=400)
        construit = _construire(complet, [1, 96], [4])
        # Retrait APRES construction, comme le fait le pipeline.
        filtre = construit.drop(construit.index[200:205]).reset_index(drop=True)

        attendu = complet["nb_transactions"].shift(1)
        attendu = attendu.drop(attendu.index[200:205]).reset_index(drop=True)
        assert np.array_equal(
            filtre["lag_1"].astype("float64").to_numpy(),
            attendu.astype("float64").to_numpy(),
            equal_nan=True,
        ), "lag_1 doit rester temporellement exact apres retrait posterieur"


# --- 2. Fenetres glissantes ------------------------------------------------------


class TestFenetresGlissantes:
    """``moy_k(t)`` porte ``y(t-k)…y(t-1)`` et jamais ``y(t)``."""

    @pytest.mark.parametrize("fenetre", [4, 24, 96])
    def test_moyenne_exclut_la_periode_courante(self, fenetre):
        df = _panel(n_periodes=1200)
        construit = _construire(df, [1], [fenetre])
        y = df["nb_transactions"].to_numpy()
        t = len(df) - 1
        attendu = float(np.mean(y[t - fenetre:t]))
        assert float(construit.loc[t, f"moy_{fenetre}"]) == pytest.approx(attendu)

    def test_valeur_enorme_en_t_ne_change_pas_la_feature_de_t(self):
        """Le test synthetique exige au paragraphe 4 de l'audit.

        On remplace ``y(t)`` par une valeur enorme : si une variable de t
        bougeait, elle inclurait la periode courante.
        """
        df = _panel(n_periodes=900)
        avant = _construire(df, [1, 2, 4, 96], [4, 96])
        t = 500
        modifie = df.copy()
        modifie.loc[t, "nb_transactions"] = 1e9
        apres = _construire(modifie, [1, 2, 4, 96], [4, 96])

        colonnes = [c for c in avant.columns if c.startswith(("lag_", "moy_", "ect_"))]
        for colonne in colonnes:
            assert np.array_equal(
                avant.loc[:t, colonne].astype("float64").to_numpy(),
                apres.loc[:t, colonne].astype("float64").to_numpy(),
                equal_nan=True,
            ), f"{colonne} a l'instant t depend de y(t) — fuite"

    def test_ecart_type_exclut_aussi_la_periode_courante(self):
        df = _panel(n_periodes=600)
        construit = _construire(df, [1], [4])
        y = df["nb_transactions"].to_numpy()
        t = len(df) - 1
        attendu = float(np.std(y[t - 4:t], ddof=1))
        assert float(construit.loc[t, "ect_4"]) == pytest.approx(attendu)

    def test_min_periods_documente_la_zone_de_chauffe(self):
        """``min_periods = max(2, k//4)`` : la fenetre n'est pas pleine au debut.

        Ce n'est pas un defaut, mais il faut le connaitre : les premieres valeurs
        d'une moyenne longue reposent sur moins d'observations que son nom ne le
        suggere.
        """
        df = _panel(n_periodes=300)
        construit = _construire(df, [1], [96])
        moy = construit["moy_96"]
        # min_periods = 24 : la premiere valeur definie est en position 24.
        assert moy.iloc[:24].isna().all()
        assert moy.iloc[24:].notna().all()


# --- 3. Isolation des produits ---------------------------------------------------


class TestIsolationDesProduits:
    """Aucune valeur du produit A ne doit atteindre une variable du produit B."""

    def test_produit_A_ne_contamine_pas_produit_B(self):
        """Controle par contraste maximal : A vaut 1000 partout, B vaut 0.

        Toute contamination rendrait une variable de B strictement positive.
        """
        df = _panel(n_periodes=800, produits=("A", "B"), valeurs={"A": 1000.0, "B": 0.0})
        construit = _construire(df, [1, 2, 96, 672], [4, 96, 672])
        bloc_b = construit[construit["produit"] == "B"]

        for colonne in ("lag_1", "lag_2", "lag_96", "lag_672",
                        "moy_4", "moy_96", "moy_672", "moy_meme_creneau_7j"):
            valeurs = bloc_b[colonne].dropna()
            assert (valeurs == 0).all(), (
                f"{colonne} du produit B porte une valeur du produit A"
            )

    def test_premiere_ligne_de_chaque_produit_a_un_lag_manquant(self):
        """La frontiere de produit doit produire un NA, jamais une valeur voisine."""
        df = _panel(n_periodes=400, produits=("A", "B"))
        construit = _construire(df, [1], [4])
        premieres = construit.groupby("produit", observed=True).head(1)
        assert premieres["lag_1"].isna().all()

    def test_tri_non_conforme_est_refuse(self):
        """``verifier_tri`` doit refuser un panel mal trie.

        Un ``shift`` sur un panel mal trie decale des valeurs sans rapport et ne
        leve aucune erreur : la verification est indispensable, pas defensive.
        """
        df = _panel(n_periodes=200, produits=("A", "B"))
        melange = df.sample(frac=1.0, random_state=0)
        with pytest.raises(ValueError, match="pas trie"):
            lrf.ajouter_decalages(melange, [1])


# --- 4. Horizon de prevision t+1 -------------------------------------------------


class TestHorizonTPlusUn:
    """Contrat : les variables de t servent a predire ``y(t+1)``."""

    def test_modifier_y_t_plus_1_ne_change_aucune_feature_de_t(self):
        df = _panel(n_periodes=900)
        avant = _construire(df, [1, 2, 4, 96], [4, 96])
        t = 500
        modifie = df.copy()
        modifie.loc[t + 1, "nb_transactions"] = 1e9
        apres = _construire(modifie, [1, 2, 4, 96], [4, 96])

        colonnes = [c for c in avant.columns if c.startswith(("lag_", "moy_", "ect_"))]
        for colonne in colonnes:
            assert np.array_equal(
                avant.loc[:t, colonne].astype("float64").to_numpy(),
                apres.loc[:t, colonne].astype("float64").to_numpy(),
                equal_nan=True,
            ), f"{colonne} de t depend de y(t+1) — horizon viole"

    def test_toutes_les_variables_derivees_sont_disponibles_a_t(self):
        """Aucune variable derivee de la cible ne doit utiliser un decalage negatif.

        Un ``shift`` de signe inverse est la fuite la plus classique ; elle se
        detecte en verifiant qu'aucune variable n'est mieux correlee au futur
        qu'au present.
        """
        df = _panel(n_periodes=1200)
        construit = _construire(df, [1, 2, 4, 96], [4, 96])
        futur = construit["nb_transactions"].shift(-1)
        present = construit["nb_transactions"]

        for colonne in [c for c in construit.columns
                        if c.startswith(("lag_", "moy_", "ect_"))]:
            serie = construit[colonne].astype("float64")
            valides = serie.notna() & futur.notna()
            if valides.sum() < 50:
                continue
            vers_futur = abs(serie[valides].corr(futur[valides]))
            vers_present = abs(serie[valides].corr(present[valides]))
            if np.isfinite(vers_futur) and np.isfinite(vers_present):
                assert vers_futur <= vers_present + 0.10, (
                    f"{colonne} est plus correlee au futur qu'au present"
                )


# --- 5. Variables temporelles et calendaires -------------------------------------


class TestVariablesTemporelles:
    """Elles se deduisent de l'horodatage : aucune ne peut fuir."""

    def test_encodage_cyclique_est_sur_le_cercle_unite(self):
        df = _panel(n_periodes=400)
        config = {"grille": {"slots_par_jour": 96}}
        construit = tf.ajouter_variables_temporelles(df, "15min", config)
        norme = construit["creneau_sin"] ** 2 + construit["creneau_cos"] ** 2
        assert np.allclose(norme, 1.0, atol=1e-5)

    def test_encodage_cyclique_rend_voisins_les_creneaux_extremes(self):
        """Le creneau 96 doit etre proche du creneau 1 — c'est tout l'objet."""
        df = _panel(n_periodes=400)
        config = {"grille": {"slots_par_jour": 96}}
        construit = tf.ajouter_variables_temporelles(df, "15min", config)
        table = construit.drop_duplicates("creneau").set_index("creneau")
        premier = table.loc[1, ["creneau_sin", "creneau_cos"]].to_numpy(dtype=float)
        dernier = table.loc[96, ["creneau_sin", "creneau_cos"]].to_numpy(dtype=float)
        milieu = table.loc[48, ["creneau_sin", "creneau_cos"]].to_numpy(dtype=float)
        assert np.hypot(*(premier - dernier)) < np.hypot(*(premier - milieu))

    def test_variables_temporelles_non_cycliques_ne_dependent_pas_du_lot(self):
        """Une variable de calendrier est connue a l'avance.

        Restreindre le lot ne doit changer aucune valeur : c'est ce qui distingue
        une information future CONNUE d'une fuite. Les variables ENTIERES
        (``creneau``, ``jour_semaine``, positions dans le mois) satisfont cette
        propriete — elles sont de pures fonctions de l'horodatage.

        Les encodages sinus/cosinus, eux, ne la satisfont PAS : voir le test
        suivant, qui documente le defaut.
        """
        df = _panel(n_periodes=800)
        config = {"grille": {"slots_par_jour": 96}}
        complet = tf.ajouter_variables_temporelles(df, "15min", config)
        tronque = tf.ajouter_variables_temporelles(
            df.iloc[:400].copy(), "15min", config
        )
        entieres = [c for c in tf.colonnes_produites("15min")
                    if not c.endswith(("_sin", "_cos"))]
        for colonne in entieres:
            assert np.array_equal(
                complet[colonne].iloc[:400].to_numpy(),
                tronque[colonne].to_numpy(),
            ), f"{colonne} depend de la composition du lot"

    def test_encodage_cyclique_ne_depend_plus_du_lot_score(self):
        """✅ DEFAUT CORRIGE — l'origine du cycle est desormais DECLAREE.

        Historique de ce test. Il verrouillait a l'origine le **constat du
        defaut** : ``_cyclique`` normalisait par ``valeurs.min()``, le minimum
        present dans le lot, et le creneau 73 (18 h 00) score seul recevait
        ``sin = 0`` — l'encodage de minuit. Sa docstring annoncait qu'il
        echouerait a la correction et devrait alors etre inverse ; c'est ce qui
        a ete fait.

        Il verifie maintenant la propriete inverse, et sert de non-regression :
        scorer un seul creneau donne exactement l'encodage vu a l'entrainement.

        La batterie complete est dans ``tests/test_encodage_cyclique.py``.
        """
        config = {"grille": {"slots_par_jour": 96}}
        complet = _panel(n_periodes=96)
        reference = tf.ajouter_variables_temporelles(complet, "15min", config)
        attendu = reference.drop_duplicates("creneau").set_index("creneau")["creneau_sin"]

        # Scoring d'un seul creneau, comme le ferait un service a l'horizon t+1.
        un_seul = complet[complet["slot"] == 73].copy()
        obtenu = tf.ajouter_variables_temporelles(un_seul, "15min", config)

        assert float(obtenu["creneau_sin"].iloc[0]) == pytest.approx(
            np.sin(2 * np.pi * 72 / 96), abs=1e-6
        ), "18 h 00 score seul doit valoir sin(2*pi*72/96), pas l'origine"
        assert float(obtenu["creneau_sin"].iloc[0]) == float(attendu.loc[73]), (
            "l'encodage du service doit etre identique a celui de l'entrainement"
        )

    def test_jours_depuis_debut_mois_est_exactement_jour_du_mois_moins_un(self):
        """Redondance EXACTE, constatee sur le jeu reel (r = 1,0000).

        Ce n'est pas un defaut de correction — LightGBM tolere la redondance —
        mais c'est une information nulle, et le test la documente pour qu'elle
        soit connue plutot que redecouverte.
        """
        df = _panel(n_periodes=400)
        config = {"grille": {"slots_par_jour": 96}}
        construit = tf.ajouter_variables_temporelles(df, "15min", config)
        ecart = (
            construit["jour_du_mois"].astype("int16")
            - construit["jours_depuis_debut_mois"].astype("int16")
        )
        assert (ecart == 1).all()


# --- 6. Contrat de la maille jour ------------------------------------------------


class TestMailleJour:
    """La maille jour n'a pas de creneau : les variables intra-journalieres
    ne doivent pas y etre construites."""

    def test_pas_de_moyenne_meme_creneau_au_jour(self):
        df = _panel(n_periodes=200)
        avant = list(df.columns)
        construit = lrf.ajouter_fenetres_meme_creneau(df, [7, 28], "jour")
        assert list(construit.columns) == avant

    def test_colonnes_produites_annonce_la_verite(self):
        """La liste declaree doit correspondre aux colonnes reellement creees."""
        df = _panel(n_periodes=1000)
        construit = _construire(df, [1, 96], [4, 96], meme_creneau=(7, 28))
        annoncees = set(lrf.colonnes_produites([1, 96], [4, 96], [7, 28], "15min"))
        reelles = set(construit.columns) - set(df.columns)
        assert annoncees == reelles
