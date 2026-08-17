"""Garde-fous de l'ablation des variables de NIVEAU RELATIF (ratios).

Ces tests encodent le PROTOCOLE de l'experience, pas son resultat. Ils doivent
echouer si quelqu'un — y compris une execution future — modifie la
configuration, retire une variable, laisse filer un hyperparametre, substitue
une valeur a un denominateur nul, ou ouvre le test scelle. Ils ne se realignent
pas sur le code : c'est le code qui suit le protocole.

Deux familles de tests meritent une lecture attentive :

* :class:`TestNonFuite` — la propriete de passe strict, verifiee jusqu'au bout
  de la chaine. Un ratio herite de ses sources : si ``lag_1`` fuit, le ratio
  fuit. Les tests injectent donc de VRAIES fuites et exigent que les garde-fous
  les attrapent. Un garde-fou qu'on n'a jamais vu echouer ne prouve rien.
* :class:`TestDivisionParZero` — la regle « denominateur non strictement
  positif -> NA », verifiee dans les deux sens : aucun NA fabrique, aucun NA
  oublie, aucune sentinelle, aucun infini.
"""

from __future__ import annotations

import ast
import inspect

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.models import run_ablation_ratios as abl


@pytest.fixture(scope="module")
def config():
    return load_config("config/config.yaml")


def _jeu_factice(maille: str) -> pd.DataFrame:
    """Jeu minimal portant les colonnes sources de la maille demandee.

    Les tests de definition, de division par zero, de troncature et d'isolation
    n'ont pas besoin du jeu complet : ils portent sur la MECANIQUE de
    construction. Un jeu factice les rend rapides et deterministes.

    Les colonnes sources sont construites ici EXACTEMENT comme le pipeline
    (``features/lag_rolling_features.py``) : ``groupby(produit)``, decalage
    positionnel, et ``shift(1)`` AVANT ``rolling`` pour les moyennes. Les
    reproduire fidelement est indispensable — une autre convention ferait
    signaler des fuites inexistantes.
    """
    generateur = np.random.default_rng(42)
    fenetres = sorted(
        {int(c.removeprefix("moy_")) for _, n, d in abl.RATIOS[maille]
         for c in (n, d) if c.startswith("moy_")}
    )
    decalages = sorted(
        {int(c.removeprefix("lag_")) for _, n, d in abl.RATIOS[maille]
         for c in (n, d) if c.startswith("lag_")}
    )
    # Assez de periodes pour que la plus grande fenetre se remplisse plusieurs
    # fois, sinon les moyennes longues sont toutes manquantes et les tests ne
    # testent plus rien.
    n_periodes = max(fenetres) * 4 + 50

    # La geometrie temporelle doit etre CELLE DE LA MAILLE, pas une suite
    # d'entiers : le garde-fou de non-fuite reconstruit un index temporel absolu
    # (jour x 96 + slot a 15 min, jour x 24 + heure a l'heure) pour reperer les
    # trous de grille. Un jeu factice ou `date` et `slot` avancent tous les deux
    # ferait voir une rupture a chaque ligne, et le garde-fou ne testerait plus
    # rien — c'est exactement le faux negatif qu'on veut eviter.
    origine = pd.Timestamp("2025-01-01")
    lignes = []
    for produit in ("A", "B"):
        for i in range(n_periodes):
            if maille == "15min":
                horodatage = {"date": origine + pd.Timedelta(days=i // 96),
                              "slot": i % 96}
            elif maille == "heure":
                horodatage = {"date": origine + pd.Timedelta(days=i // 24),
                              "heure": i % 24}
            else:
                horodatage = {"date": origine + pd.Timedelta(days=i)}
            lignes.append({
                "produit": produit,
                **horodatage,
                "creneau": i % 8,
                "nb_transactions": float(generateur.poisson(5)),
            })
    df = pd.DataFrame(lignes)

    groupes = df.groupby("produit", observed=True)["nb_transactions"]
    decale = groupes.shift(1)
    par_produit = decale.groupby(df["produit"], observed=True)
    for pas in decalages:
        df[f"lag_{pas}"] = groupes.shift(pas)
    for fenetre in fenetres:
        df[f"moy_{fenetre}"] = (
            par_produit.rolling(fenetre, min_periods=max(2, fenetre // 4))
            .mean().reset_index(level=0, drop=True)
        )
    return df


@pytest.fixture(scope="module")
def jeux_factices():
    return {maille: _jeu_factice(maille) for maille in abl.MAILLES}


# --- Definition -----------------------------------------------------------------


class TestDefinitionDesRatios:
    """Les ratios valent exactement leur definition annoncee."""

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_chaque_ratio_vaut_son_quotient(self, jeux_factices, maille):
        enrichi = abl.ajouter_ratios(jeux_factices[maille], maille)
        for nom, num, den in abl.RATIOS[maille]:
            attendu = abl._ratio_sans_fabrication(enrichi[num], enrichi[den])
            assert np.array_equal(
                enrichi[nom].to_numpy(), attendu.to_numpy(), equal_nan=True,
            ), f"{nom} ne vaut pas {num} / {den}"

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_verifier_definition_passe(self, jeux_factices, maille):
        table = abl.verifier_definition(jeux_factices[maille], maille)
        assert bool(table["conforme"].all())
        assert set(table["variable"]) == set(abl.noms_ratios(maille))

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_numerateur_et_denominateur_non_intervertis(self, jeux_factices, maille):
        """Un ratio inverse passerait tous les autres controles.

        C'est l'erreur silencieuse type : la colonne existe, elle n'a ni infini
        ni NA anormal, et seul le sens de la comparaison a change.
        """
        enrichi = abl.ajouter_ratios(jeux_factices[maille], maille)
        for nom, num, den in abl.RATIOS[maille]:
            inverse = abl._ratio_sans_fabrication(enrichi[den], enrichi[num])
            comparable = enrichi[nom].notna() & inverse.notna()
            # Les deux ne peuvent pas coincider partout, sauf ratio identiquement 1.
            assert not np.allclose(
                enrichi.loc[comparable, nom], inverse[comparable],
            ), f"{nom} est indiscernable de son inverse"

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_les_ratios_sont_sans_dimension(self, jeux_factices, maille):
        """LA propriete qui distingue cette experience de l'ablation delta_*.

        Un ratio est invariant par changement d'echelle : multiplier toute la
        serie d'un produit par 10 ne doit pas changer ses ratios. C'est
        exactement la propriete que l'hypothese reclame, et que les differences
        ``delta_*`` n'ont pas.
        """
        base = jeux_factices[maille]
        echelle = base.copy()
        colonnes = ["nb_transactions", *abl.sources_ratios(maille)]
        masque = echelle["produit"] == "A"
        for colonne in colonnes:
            echelle.loc[masque, colonne] = echelle.loc[masque, colonne] * 10.0

        avant = abl.ajouter_ratios(base, maille)
        apres = abl.ajouter_ratios(echelle, maille)
        for nom in abl.noms_ratios(maille):
            gauche = avant.loc[masque, nom].to_numpy()
            droite = apres.loc[masque, nom].to_numpy()
            comparable = ~np.isnan(gauche) & ~np.isnan(droite)
            assert np.allclose(
                gauche[comparable], droite[comparable]
            ), f"{nom} n'est pas invariant par changement d'echelle"


# --- Division par zero ----------------------------------------------------------


class TestDivisionParZero:
    """La regle « denominateur non strictement positif -> NA », a la lettre."""

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_aucun_infini_produit(self, jeux_factices, maille):
        base = jeux_factices[maille].copy()
        # On force des denominateurs nuls sur un echantillon de lignes.
        for _, _, den in abl.RATIOS[maille]:
            base.loc[base.index[::7], den] = 0.0
        enrichi = abl.ajouter_ratios(base, maille)
        for nom in abl.noms_ratios(maille):
            assert not np.isinf(enrichi[nom].to_numpy()).any(), f"{nom} produit un infini"

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_denominateur_nul_donne_na_et_pas_une_sentinelle(
        self, jeux_factices, maille
    ):
        base = jeux_factices[maille].copy()
        nom, num, den = abl.RATIOS[maille][0]
        cibles = base.index[::7]
        base.loc[cibles, den] = 0.0
        base.loc[cibles, num] = 3.0  # numerateur non nul : 3/0, pas 0/0
        enrichi = abl.ajouter_ratios(base, maille)
        valeurs = enrichi.loc[cibles, nom]
        assert valeurs.isna().all(), (
            "un denominateur nul doit donner NA, pas une valeur de remplacement"
        )

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_zero_sur_zero_donne_na(self, jeux_factices, maille):
        """``0/0`` ne doit pas produire un NaN de calcul, mais un NA de regle.

        La distinction compte : un NaN de calcul signalerait que la division a
        bien eu lieu, donc que le masque n'a pas ete applique en amont.
        """
        base = jeux_factices[maille].copy()
        nom, num, den = abl.RATIOS[maille][0]
        cibles = base.index[::7]
        base.loc[cibles, den] = 0.0
        base.loc[cibles, num] = 0.0
        enrichi = abl.ajouter_ratios(base, maille)
        assert enrichi.loc[cibles, nom].isna().all()

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_denominateur_manquant_donne_na(self, jeux_factices, maille):
        base = jeux_factices[maille].copy()
        nom, _, den = abl.RATIOS[maille][0]
        cibles = base.index[::11]
        base.loc[cibles, den] = np.nan
        enrichi = abl.ajouter_ratios(base, maille)
        assert enrichi.loc[cibles, nom].isna().all()

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_numerateur_manquant_donne_na(self, jeux_factices, maille):
        base = jeux_factices[maille].copy()
        nom, num, den = abl.RATIOS[maille][0]
        cibles = base.index[::11]
        base.loc[cibles, num] = np.nan
        base.loc[cibles, den] = 5.0
        enrichi = abl.ajouter_ratios(base, maille)
        assert enrichi.loc[cibles, nom].isna().all()

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_denominateur_positif_donne_bien_le_quotient(self, jeux_factices, maille):
        """Symetrique du precedent : aucun NA ne doit etre FABRIQUE.

        Une regle trop large — « NA des que quelque chose ressemble a zero » —
        detruirait de l'information sans que rien ne le signale.
        """
        base = jeux_factices[maille].copy()
        nom, num, den = abl.RATIOS[maille][0]
        base[num] = 6.0
        base[den] = 3.0
        enrichi = abl.ajouter_ratios(base, maille)
        assert (enrichi[nom] == 2.0).all()

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_verifier_division_par_zero_passe(self, jeux_factices, maille):
        table = abl.verifier_division_par_zero(jeux_factices[maille], maille)
        assert bool(table["aucun_infini"].all())
        assert bool(table["na_conformes_a_la_regle"].all())

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_une_sentinelle_injectee_est_detectee(self, jeux_factices, maille):
        """Controle du controle : le garde-fou attrape-t-il une substitution ?

        On simule le comportement interdit — remplacer un ratio indefini par une
        valeur — et on exige que ``verifier_division_par_zero`` echoue.
        """
        base = jeux_factices[maille].copy()
        nom, _, den = abl.RATIOS[maille][0]
        base.loc[base.index[::7], den] = 0.0

        original = abl._ratio_sans_fabrication

        def fabrique(numerateur, denominateur):
            return original(numerateur, denominateur).fillna(1.0)

        abl._ratio_sans_fabrication = fabrique
        try:
            with pytest.raises(AssertionError):
                abl.verifier_division_par_zero(base, maille)
        finally:
            abl._ratio_sans_fabrication = original


# --- Non-fuite ------------------------------------------------------------------


class TestNonFuite:
    """Les ratios ne doivent porter que du passe strict."""

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_troncature_ne_change_pas_le_passe(self, jeux_factices, maille):
        """Exigence du protocole (paragraphe 4).

        Si une construction regardait le futur — moyenne globale, normalisation
        par une statistique de l'echantillon entier — tronquer l'historique
        changerait les valeurs passees.
        """
        table = abl.verifier_non_fuite(jeux_factices[maille], maille)
        assert bool(table["conforme"].all())

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_modifier_y_t_ne_change_pas_la_feature_de_t(self, jeux_factices, maille):
        """LE test central du protocole : modifier ``y[t]`` ne doit pas modifier
        la variable qui sert a predire ``y[t]``.

        Le controle est fait de bout en bout : on modifie la cible a un instant
        t, on RECONSTRUIT toutes les colonnes sources par le pipeline, puis les
        ratios — et on exige que la ligne t soit inchangee. Seules les lignes
        POSTERIEURES a t ont le droit de bouger.
        """
        base = jeux_factices[maille]
        cible = len(base) // 2

        def reconstruire(df: pd.DataFrame) -> pd.DataFrame:
            """Refait lags et moyennes comme le pipeline, puis les ratios."""
            refait = df.copy()
            groupes = refait.groupby("produit", observed=True)["nb_transactions"]
            decale = groupes.shift(1)
            par_produit = decale.groupby(refait["produit"], observed=True)
            for colonne in abl.sources_ratios(maille):
                if colonne.startswith("lag_"):
                    refait[colonne] = groupes.shift(int(colonne.removeprefix("lag_")))
                else:
                    fenetre = int(colonne.removeprefix("moy_"))
                    refait[colonne] = (
                        par_produit.rolling(fenetre, min_periods=max(2, fenetre // 4))
                        .mean().reset_index(level=0, drop=True)
                    )
            return abl.ajouter_ratios(refait, maille)

        avant = reconstruire(base)
        modifie = base.copy()
        modifie.loc[modifie.index[cible], "nb_transactions"] += 1000.0
        apres = reconstruire(modifie)

        for nom in abl.noms_ratios(maille):
            gauche = avant[nom].to_numpy()[: cible + 1]
            droite = apres[nom].to_numpy()[: cible + 1]
            assert np.array_equal(gauche, droite, equal_nan=True), (
                f"{nom} a l'instant t (ou avant) depend de y[t] — fuite temporelle"
            )

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_lag_1_utilise_bien_t_moins_1(self, jeux_factices, maille):
        """Verification directe de la composante ``lag_1`` (protocole, §4)."""
        base = jeux_factices[maille]
        if "lag_1" not in base.columns:
            pytest.skip("lag_1 n'entre dans aucun ratio de cette maille")
        attendu = base.groupby("produit", observed=True)["nb_transactions"].shift(1)
        assert np.array_equal(
            base["lag_1"].to_numpy(), attendu.to_numpy(), equal_nan=True,
        )

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_les_moyennes_n_utilisent_que_le_passe(self, jeux_factices, maille):
        """``moy_k`` a t doit valoir la moyenne de ``y[t-k] .. y[t-1]``.

        Le controle est explicite et ne fait pas confiance a ``rolling`` : la
        valeur attendue est recalculee a la main sur une ligne bien remplie, ce
        qui attrape aussi bien un ``shift`` oublie qu'une fenetre decalee d'un
        cran.
        """
        base = jeux_factices[maille].copy()
        # La derniere valeur est rendue ENORME : si elle entrait dans sa propre
        # fenetre, la moyenne exploserait. Sans ce marqueur, la preuve negative
        # serait fragile — sur des donnees aleatoires, deux fenetres decalees
        # d'un cran peuvent coincider par hasard.
        base.loc[base.index[-1], "nb_transactions"] = 1e6

        groupes = base.groupby("produit", observed=True)["nb_transactions"]
        decale = groupes.shift(1)
        par_produit = decale.groupby(base["produit"], observed=True)

        bloc = base[base["produit"] == "B"].reset_index(drop=True)
        y = bloc["nb_transactions"].to_numpy()

        for colonne in abl.sources_ratios(maille):
            if not colonne.startswith("moy_"):
                continue
            fenetre = int(colonne.removeprefix("moy_"))
            recalcule = (
                par_produit.rolling(fenetre, min_periods=max(2, fenetre // 4))
                .mean().reset_index(level=0, drop=True)
            )
            serie = recalcule[base["produit"] == "B"].reset_index(drop=True)

            t = len(bloc) - 1  # derniere ligne : fenetre pleine
            attendu = float(np.mean(y[t - fenetre : t]))
            obtenu = float(serie.iloc[t])
            assert obtenu == pytest.approx(attendu), (
                f"{colonne} n'est pas la moyenne stricte de [t-{fenetre}, t-1]"
            )
            # Preuve negative : y[t], rendu enorme, n'entre pas dans moy_k(t).
            avec_present = float(np.mean(y[t - fenetre + 1 : t + 1]))
            assert obtenu != pytest.approx(avec_present), (
                f"{colonne} inclut la periode courante"
            )
            assert obtenu < 1e5, f"{colonne} a absorbe la valeur de l'instant t"

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_grille_de_reference_absente_se_rabat_sans_planter(
        self, jeux_factices, maille
    ):
        """Sans configuration, le controle doit se rabattre, pas echouer.

        Le jeu factice n'a pas de grille de pipeline derriere lui : le garde-fou
        doit alors reconstruire sur le jeu fourni, avec la tolerance de rupture.
        """
        assert abl._grille_de_reference(jeux_factices[maille], maille, None) is None
        table = abl.verifier_non_fuite(jeux_factices[maille], maille, None)
        assert bool(table["conforme"].all())

    @pytest.mark.parametrize("maille", ["15min", "heure"])
    def test_rupture_de_grille_n_est_pas_prise_pour_une_fuite(
        self, jeux_factices, maille
    ):
        """Un trou de grille ne doit PAS declencher le garde-fou.

        Le filtre d'anomalies retire des creneaux entiers du panel. Aux abords
        d'un trou, la ligne precedente n'est plus la periode precedente reelle :
        une reconstruction positionnelle y diverge legitimement. Le garde-fou
        doit exclure ces lignes — sinon il crie sur des donnees saines, ce qui
        finit toujours par faire desactiver le controle.
        """
        troue = jeux_factices[maille].copy()
        # On retire un bloc de periodes au milieu, comme le fait le filtre.
        milieu = len(troue) // 2
        troue = troue.drop(troue.index[milieu : milieu + 20]).reset_index(drop=True)
        table = abl.verifier_non_fuite(troue, maille, None)
        assert bool(table["conforme"].all())

    @pytest.mark.parametrize("maille", ["15min", "heure"])
    def test_fuite_detectee_meme_en_presence_de_trous(self, jeux_factices, maille):
        """L'exclusion des ruptures ne doit pas devenir une porte de sortie.

        Symetrique du test precedent, et c'est lui qui compte : on troue la
        grille ET on injecte une vraie fuite. Le garde-fou doit toujours
        l'attraper. Sans ce test, une exclusion trop large passerait inapercue.
        """
        piege = jeux_factices[maille].copy()
        milieu = len(piege) // 2
        piege = piege.drop(piege.index[milieu : milieu + 20]).reset_index(drop=True)
        piege[abl.sources_ratios(maille)[0]] = piege["nb_transactions"]
        with pytest.raises(AssertionError, match="FUITE DETECTEE"):
            abl.verifier_non_fuite(piege, maille, None)

    def test_tolerance_de_rupture_reste_petite(self):
        """La tolerance ne doit jamais devenir un tapis sous lequel balayer.

        Elle n'existe que pour absorber les ruptures de grille d'un jeu FILTRE
        (0,01 % des lignes). Sur la grille du pipeline, le controle exige une
        concordance exacte. Une valeur laxiste ici viderait le garde-fou de son
        sens sans que rien ne le signale.
        """
        assert abl.TOLERANCE_RUPTURES_GRILLE <= 0.01

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_fuite_par_decalage_negatif_detectee(self, jeux_factices, maille):
        """Controle du controle : une vraie fuite doit faire echouer le garde-fou.

        Un garde-fou qu'on n'a jamais vu echouer ne prouve rien. On injecte la
        fuite la plus classique — un ``shift`` du mauvais signe, qui regarde la
        valeur SUIVANTE — sur une source du ratio.
        """
        piege = jeux_factices[maille].copy()
        source = abl.sources_ratios(maille)[0]
        piege[source] = piege.groupby("produit", observed=True)[
            "nb_transactions"
        ].shift(-1)
        with pytest.raises(AssertionError, match="FUITE DETECTEE"):
            abl.verifier_non_fuite(piege, maille)

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_fuite_par_recopie_de_la_cible_detectee(self, jeux_factices, maille):
        """La fuite la plus grossiere : la source EST la cible."""
        piege = jeux_factices[maille].copy()
        piege[abl.sources_ratios(maille)[0]] = piege["nb_transactions"]
        with pytest.raises(AssertionError, match="FUITE DETECTEE"):
            abl.verifier_non_fuite(piege, maille)

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_moyenne_globale_detectee_par_troncature(self, jeux_factices, maille):
        """Une statistique calculee sur TOUT l'historique depend du futur.

        Elle ne se voit pas dans la correlation — une constante n'est correlee a
        rien — mais la troncature la revele : la moyenne d'un historique tronque
        n'est pas celle de l'historique complet.
        """
        piege = jeux_factices[maille].copy()
        moyennes = [c for c in abl.sources_ratios(maille) if c.startswith("moy_")]
        piege[moyennes[0]] = piege["nb_transactions"].mean()
        with pytest.raises(AssertionError, match="FUITE DETECTEE"):
            abl.verifier_non_fuite(piege, maille)


# --- Isolation du protocole -----------------------------------------------------


class TestIsolationDuProtocole:
    """La seule difference entre A et B doit etre les ratios ajoutes."""

    def test_deux_configurations_declarees(self):
        assert abl.CONFIGURATIONS == ("A", "B")
        assert abl.REFERENCE == "A"
        assert abl.VARIANTE == "B"

    def test_les_trois_mailles_sont_couvertes(self):
        assert abl.MAILLES == ("15min", "heure", "jour")
        assert set(abl.RATIOS) == set(abl.MAILLES)

    @pytest.mark.parametrize(
        "maille,attendus",
        [
            ("15min", ["ratio_lag1_moy96", "ratio_moy4_moy96",
                       "ratio_moy96_moy672", "ratio_lag1_moy672"]),
            ("heure", ["ratio_lag1_moy24", "ratio_moy3_moy24",
                       "ratio_moy24_moy168", "ratio_lag1_moy168"]),
            ("jour", ["ratio_lag1_moy7", "ratio_moy7_moy14", "ratio_lag1_moy14"]),
        ],
    )
    def test_ratios_exiges_par_le_protocole(self, maille, attendus):
        """Le protocole (§2) enumere les ratios. Ce test les verrouille."""
        assert abl.noms_ratios(maille) == attendus

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_les_sources_existent_dans_le_jeu_de_variables(self, config, maille):
        """Aucun ratio ne doit reposer sur une fenetre qui n'existe pas.

        Les denominateurs sont pris dans ``features.rolling_windows`` et les
        numerateurs dans ``rolling_windows`` ou ``lags_slots`` : l'experience
        n'introduit AUCUNE nouvelle fenetre, elle ne fait que combiner
        l'existant.
        """
        fenetres = set(config["features"]["rolling_windows"][maille])
        decalages = set(config["features"]["lags_slots"][maille])
        for colonne in abl.sources_ratios(maille):
            if colonne.startswith("moy_"):
                assert int(colonne.removeprefix("moy_")) in fenetres, colonne
            else:
                assert int(colonne.removeprefix("lag_")) in decalages, colonne

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_aucune_variable_existante_retiree(self, jeux_factices, maille):
        base = jeux_factices[maille]
        enrichi = abl.ajouter_ratios(base, maille)
        assert set(base.columns) <= set(enrichi.columns)
        assert set(enrichi.columns) - set(base.columns) == set(abl.noms_ratios(maille))

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_aucune_valeur_existante_modifiee(self, jeux_factices, maille):
        """Les colonnes existantes doivent etre bit a bit identiques."""
        base = jeux_factices[maille]
        enrichi = abl.ajouter_ratios(base, maille)
        for colonne in base.columns:
            gauche, droite = base[colonne], enrichi[colonne]
            if pd.api.types.is_numeric_dtype(gauche):
                assert np.array_equal(
                    gauche.to_numpy(), droite.to_numpy(), equal_nan=True,
                ), colonne
            else:
                assert gauche.equals(droite), colonne

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_construction_ne_modifie_pas_le_jeu_source(self, jeux_factices, maille):
        base = jeux_factices[maille]
        colonnes = list(base.columns)
        abl.ajouter_ratios(base, maille)
        assert list(base.columns) == colonnes, "le jeu source a ete modifie en place"

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_configuration_a_est_le_jeu_inchange(self, jeux_factices, maille):
        base = jeux_factices[maille]
        assert abl.ajouter_ratios(base, maille, actif=False) is base

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_hyperparametres_identiques_entre_a_et_b(self, config, jeux_factices, maille):
        table = abl.verifier_isolation(config, jeux_factices[maille], maille)
        assert bool(table["hyperparametres_identiques"].all())
        assert bool(table["aucune_variable_retiree"].all())
        ecart = int(table.loc[table["configuration"] == "B", "n_variables"].iloc[0]) - int(
            table.loc[table["configuration"] == "A", "n_variables"].iloc[0]
        )
        assert ecart == len(abl.noms_ratios(maille))

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_objectif_poisson_inchange(self, config, maille):
        from src.models import lightgbm_model as lgbm

        assert lgbm.parametres_lgbm(config, maille)["objective"] == "poisson"

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_perimetre_entrainement_inchange(self, config, maille):
        """Le perimetre est une DECISION (D-059/D-063) : l'experience le subit."""
        attendu = {"15min": "produits_servis", "heure": "produits_servis",
                   "jour": "tous_produits"}
        assert config["modele_lgbm"]["perimetre_entrainement"][maille] == attendu[maille]

    def test_seed_inchangee(self, config):
        assert config["modele_lgbm"]["seed"] == 42
        assert config["modelisation"]["random_state"] == 42

    def test_folds_inchanges(self):
        """L'experience reutilise la geometrie de fenetres du projet, sans la toucher."""
        from src.models import run_backtest_objectifs as bo

        assert abl.JOURS_VALIDATION is bo.JOURS_VALIDATION
        assert abl.PAS_JOURS is bo.PAS_JOURS
        assert abl.JOURS_TRAIN_MINIMUM is bo.JOURS_TRAIN_MINIMUM

    def test_metriques_exigees_par_le_protocole(self):
        """§6 : MAE et MASE en principal, RMSE, biais, deviance en secondaire."""
        assert {"mae", "mase", "rmse", "biais", "deviance_poisson"} <= set(abl.METRIQUES)
        assert "rmsse" in abl.METRIQUES

    def test_zone_morte_deux_pourcent(self):
        """Reprise de D-026 : les lectures doivent rester comparables."""
        assert abl.ZONE_MORTE_PCT == 2.0


# --- Test scelle ----------------------------------------------------------------


class TestTestScelle:
    """Le jeu de test ne doit jamais etre ouvert."""

    def test_date_debut_test_inchangee(self, config):
        assert config["decoupage"]["date_debut_test"] == "2026-05-18"

    def test_module_n_appelle_jamais_charger_test(self):
        """Le CODE ne doit pas appeler ``charger_test``.

        La docstring du module, elle, le mentionne — pour dire precisement
        qu'il n'est jamais appele. On analyse donc l'arbre syntaxique plutot que
        le texte brut : seuls les appels reels comptent.
        """
        arbre = ast.parse(inspect.getsource(abl))
        appels = {
            noeud.func.attr if isinstance(noeud.func, ast.Attribute)
            else getattr(noeud.func, "id", None)
            for noeud in ast.walk(arbre) if isinstance(noeud, ast.Call)
        }
        assert "charger_test" not in appels

        importes = {
            alias.name
            for noeud in ast.walk(arbre) if isinstance(noeud, ast.ImportFrom)
            for alias in noeud.names
        }
        assert "charger_test" not in importes

    def test_module_ne_lance_jamais_optuna(self):
        """Aucune optimisation d'hyperparametres, sous aucune forme.

        Meme lecture par l'AST : ce qui compte est ce que le module IMPORTE et
        APPELLE, pas ce que sa documentation nomme.
        """
        arbre = ast.parse(inspect.getsource(abl))
        modules = {
            noeud.module
            for noeud in ast.walk(arbre) if isinstance(noeud, ast.ImportFrom)
        } | {
            alias.name
            for noeud in ast.walk(arbre) if isinstance(noeud, ast.Import)
            for alias in noeud.names
        }
        for interdit in ("optuna", "src.models.optimize_lgbm"):
            assert not any(
                m and m.startswith(interdit) for m in modules
            ), f"le module importe {interdit}"

    def test_export_refuse_une_ligne_dans_le_test(self, config):
        piege = pd.DataFrame({"fin_validation": [pd.Timestamp("2026-06-01")]})
        with pytest.raises(ValueError, match="Export refuse"):
            abl._verifier_export_hors_test(config, piege)

    def test_export_accepte_le_developpement(self, config):
        bon = pd.DataFrame({"fin_validation": [pd.Timestamp("2026-05-17")]})
        assert abl._verifier_export_hors_test(config, bon) == pd.Timestamp("2026-05-17")


# --- Sources absentes -----------------------------------------------------------


class TestSourcesAbsentes:
    """Une source manquante doit lever une erreur explicite, pas produire un NA."""

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_erreur_explicite_si_source_absente(self, jeux_factices, maille):
        ampute = jeux_factices[maille].drop(columns=[abl.sources_ratios(maille)[0]])
        with pytest.raises(KeyError, match="sources absentes"):
            abl.ajouter_ratios(ampute, maille)

    @pytest.mark.parametrize("maille", abl.MAILLES)
    def test_configuration_a_ne_demande_aucune_source(self, jeux_factices, maille):
        ampute = jeux_factices[maille].drop(columns=[abl.sources_ratios(maille)[0]])
        assert abl.ajouter_ratios(ampute, maille, actif=False) is ampute


# --- Classification des produits ------------------------------------------------


class TestClassementDesProduits:
    """La ventilation par comportement du niveau (§8) doit etre fidele."""

    def _serie(self, valeurs: list[float]) -> pd.DataFrame:
        return pd.DataFrame({
            "produit": "P",
            "date": pd.date_range("2025-01-01", periods=len(valeurs), freq="D"),
            "nb_transactions": [float(v) for v in valeurs],
        })

    def test_croissance_reconnue(self):
        valeurs = list(np.linspace(10, 40, 180))
        table = abl.classer_produits(self._serie(valeurs), "jour")
        assert table.iloc[0]["classe_niveau"] == "croissance"

    def test_decroissance_reconnue(self):
        valeurs = list(np.linspace(40, 10, 180))
        table = abl.classer_produits(self._serie(valeurs), "jour")
        assert table.iloc[0]["classe_niveau"] == "decroissance"

    def test_produit_stable_reconnu(self):
        generateur = np.random.default_rng(0)
        valeurs = list(20 + generateur.normal(0, 0.5, 180))
        table = abl.classer_produits(self._serie(valeurs), "jour")
        assert table.iloc[0]["classe_niveau"] == "stable"

    def test_rupture_reconnue(self):
        valeurs = [10.0] * 90 + [60.0] * 90
        table = abl.classer_produits(self._serie(valeurs), "jour")
        assert table.iloc[0]["classe_niveau"] == "rupture"

    def test_intermittent_reconnu(self):
        valeurs = [0.0, 0.0, 0.0, 5.0] * 45
        table = abl.classer_produits(self._serie(valeurs), "jour")
        assert table.iloc[0]["classe_niveau"] == "intermittent"

    def test_intermittence_prime_sur_la_tendance(self):
        """Un produit majoritairement nul rend les autres mesures peu fiables.

        L'ordre d'attribution est une decision du protocole, pas un hasard
        d'implementation : ce test l'encode.
        """
        valeurs = [0.0] * 3 * 45 + [0.0, 0.0, 0.0, 50.0] * 45
        table = abl.classer_produits(self._serie(valeurs), "jour")
        assert table.iloc[0]["classe_niveau"] == "intermittent"
