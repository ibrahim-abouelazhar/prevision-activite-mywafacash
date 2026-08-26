"""Historique journalier dense pour les regles de Classe 2 (etape P9-4).

Ce module demontre les proprietes A..J exigees par P9-4. Il tourne SANS base :
la source est une `SourceMemoire`, ce qui permet de deplacer le watermark a
volonte et d'observer une journee passer de `NaN` a `0` — la propriete F, qui
serait invisible contre une base figee.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src.data.adaptateur_sql import COLONNES_SOURCE
from src.inference.exceptions import DonneesInvalides
from src.inference.historique_jour import (
    COLONNES_HISTORIQUE,
    historique_jour_dense,
)
from src.inference.source_activite import SourceMemoire

#: Produit fictif isole : les proprietes de densification ne dependent d'aucune
#: donnee reelle, et les tester sur un produit invente evite de dependre d'un
#: etat de base qui bouge.
PRODUIT_ID = 7
PREMIERE = pd.Timestamp("2026-03-02")


@pytest.fixture(scope="module")
def referentiel() -> pd.DataFrame:
    return pd.DataFrame(
        {"produit_id": [PRODUIT_ID, 28], "produit": ["P_TEST", "P_AUTRE"]}
    )


def _ligne(produit_id: int, date: str, nb: float) -> dict:
    """Une ligne au format exact de `monitoring_activite_produits`, maille jour."""
    base = {colonne: None for colonne in COLONNES_SOURCE}
    base.update(
        {
            "produit_id": produit_id,
            "date_plage": pd.Timestamp(date).normalize(),
            "niveau_agregation": "jour",
            "plage_horaire_id": None,
            "heure_debut": None,
            "heure_fin": None,
            "nb_transactions": nb,
        }
    )
    return base


def _source(lignes: list[dict]) -> SourceMemoire:
    return SourceMemoire(pd.DataFrame(lignes, columns=list(COLONNES_SOURCE)))


@pytest.fixture()
def source_simple() -> SourceMemoire:
    """Trois observations trouees : 03-02, 03-05 puis 03-08."""
    return _source(
        [
            _ligne(PRODUIT_ID, "2026-03-02", 10.0),
            _ligne(PRODUIT_ID, "2026-03-05", 4.0),
            _ligne(PRODUIT_ID, "2026-03-08", 7.0),
        ]
    )


def _serie(historique: pd.DataFrame, produit: str = "P_TEST") -> pd.Series:
    bloc = historique[historique["produit"] == produit]
    return bloc.set_index("date")["nb_transactions"]


# --- A. Borne gauche = premiere observation ----------------------------------


def test_a_grille_commence_a_la_premiere_observation(source_simple, referentiel):
    historique, rapport = historique_jour_dense(
        [PRODUIT_ID],
        source=source_simple,
        watermark=dt.datetime(2026, 3, 9, 0, 0),
        referentiel=referentiel,
    )
    serie = _serie(historique)
    assert serie.index.min() == PREMIERE
    assert rapport.premiere_observation["P_TEST"] == PREMIERE


# --- B. Rien avant la premiere observation -----------------------------------


def test_b_aucune_valeur_fabriquee_avant_la_premiere_observation(
    source_simple, referentiel
):
    """Le watermark est tres posterieur : la tentation de reculer est maximale."""
    historique, _ = historique_jour_dense(
        [PRODUIT_ID],
        source=source_simple,
        watermark=dt.datetime(2027, 1, 1, 0, 0),
        referentiel=referentiel,
    )
    assert (historique["date"] >= PREMIERE).all()
    assert historique["date"].min() == PREMIERE


# --- C. Jour observe = valeur reelle exacte ----------------------------------


def test_c_les_valeurs_reelles_sont_conservees_exactement(source_simple, referentiel):
    historique, _ = historique_jour_dense(
        [PRODUIT_ID],
        source=source_simple,
        watermark=dt.datetime(2026, 3, 9, 0, 0),
        referentiel=referentiel,
    )
    serie = _serie(historique)
    assert serie.loc[pd.Timestamp("2026-03-02")] == 10.0
    assert serie.loc[pd.Timestamp("2026-03-05")] == 4.0
    assert serie.loc[pd.Timestamp("2026-03-08")] == 7.0


# --- D. Jour sans transaction mais clôture = 0 -------------------------------


def test_d_jour_clos_sans_transaction_vaut_zero(source_simple, referentiel):
    historique, rapport = historique_jour_dense(
        [PRODUIT_ID],
        source=source_simple,
        watermark=dt.datetime(2026, 3, 9, 0, 0),
        referentiel=referentiel,
    )
    serie = _serie(historique)
    for jour in ("2026-03-03", "2026-03-04", "2026-03-06", "2026-03-07"):
        assert serie.loc[pd.Timestamp(jour)] == 0.0, jour
    assert rapport.jours_zeros["P_TEST"] == 4


# --- E. Jour non clôture = NaN -----------------------------------------------


def test_e_jour_non_cloture_reste_inconnu(referentiel):
    """La grille va au-dela du watermark : la zone non traitee doit rester NaN."""
    source = _source(
        [
            _ligne(PRODUIT_ID, "2026-03-02", 10.0),
            # Observation tardive : le batch ecrit au fil de l'eau. Elle est
            # conservee, mais n'autorise pas a combler le trou qui la precede.
            _ligne(PRODUIT_ID, "2026-03-08", 7.0),
        ]
    )
    historique, rapport = historique_jour_dense(
        [PRODUIT_ID],
        source=source,
        watermark=dt.datetime(2026, 3, 5, 9, 10),  # dernier jour clos : 03-04
        referentiel=referentiel,
    )
    serie = _serie(historique)
    assert serie.loc[pd.Timestamp("2026-03-03")] == 0.0
    assert serie.loc[pd.Timestamp("2026-03-04")] == 0.0
    for jour in ("2026-03-05", "2026-03-06", "2026-03-07"):
        assert pd.isna(serie.loc[pd.Timestamp(jour)]), jour
    assert rapport.jours_inconnus["P_TEST"] == 3


# --- F. Deplacer le watermark : NaN -> 0 -------------------------------------


def test_f_avancer_le_watermark_transforme_un_nan_en_zero(source_simple, referentiel):
    """Le meme jour, la meme donnee : seule la borne de traitement change."""
    jour = pd.Timestamp("2026-03-06")

    avant, _ = historique_jour_dense(
        [PRODUIT_ID],
        source=source_simple,
        watermark=dt.datetime(2026, 3, 6, 0, 0),  # 03-06 pas encore clos
        referentiel=referentiel,
    )
    assert pd.isna(_serie(avant).loc[jour])

    apres, _ = historique_jour_dense(
        [PRODUIT_ID],
        source=source_simple,
        watermark=dt.datetime(2026, 3, 7, 0, 0),  # 03-06 desormais clos
        referentiel=referentiel,
    )
    assert _serie(apres).loc[jour] == 0.0


def test_f_bis_watermark_absent_ne_fabrique_aucun_zero(source_simple, referentiel):
    """Sans borne connue, rien n'est affirme traite : aucune mesure inventee."""
    historique, rapport = historique_jour_dense(
        [PRODUIT_ID],
        source=source_simple,
        watermark=None,
        referentiel=referentiel,
    )
    assert rapport.jours_zeros["P_TEST"] == 0
    serie = _serie(historique)
    assert pd.isna(serie.loc[pd.Timestamp("2026-03-03")])


# --- G. Aucune donnee future utilisee ----------------------------------------


def test_g_aucun_zero_fabrique_au_dela_du_watermark(source_simple, referentiel):
    """Frontiere exacte : minuit(j) + 1j <= watermark."""
    historique, _ = historique_jour_dense(
        [PRODUIT_ID],
        source=source_simple,
        watermark=dt.datetime(2026, 3, 6, 23, 59),  # 03-06 NON clos (il faut 03-07 00:00)
        referentiel=referentiel,
    )
    serie = _serie(historique)
    assert serie.loc[pd.Timestamp("2026-03-05")] == 4.0
    assert pd.isna(serie.loc[pd.Timestamp("2026-03-06")])

    juste, _ = historique_jour_dense(
        [PRODUIT_ID],
        source=source_simple,
        watermark=dt.datetime(2026, 3, 7, 0, 0),  # 03-06 tout juste clos
        referentiel=referentiel,
    )
    assert _serie(juste).loc[pd.Timestamp("2026-03-06")] == 0.0


def test_g_bis_une_valeur_posterieure_au_watermark_n_est_pas_diffusee(referentiel):
    """Une observation tardive reste isolee : elle ne comble pas ses voisins."""
    source = _source(
        [
            _ligne(PRODUIT_ID, "2026-03-02", 10.0),
            _ligne(PRODUIT_ID, "2026-03-10", 99.0),
        ]
    )
    historique, _ = historique_jour_dense(
        [PRODUIT_ID],
        source=source,
        watermark=dt.datetime(2026, 3, 4, 0, 0),
        referentiel=referentiel,
    )
    serie = _serie(historique)
    assert serie.loc[pd.Timestamp("2026-03-10")] == 99.0
    assert pd.isna(serie.loc[pd.Timestamp("2026-03-09")])


# --- H. Aucun fillna(0) global -----------------------------------------------


def test_h_aucun_fillna_zero_dans_le_module():
    """Controle textuel : la doctrine interdit le raccourci, pas seulement son effet."""
    import pathlib

    import src.inference.historique_jour as module

    code = pathlib.Path(module.__file__).read_text(encoding="utf-8")
    # On retire les commentaires et la docstring d'entete, qui NOMMENT le
    # raccourci pour l'interdire : c'est le code executable qui est controle.
    executable = "\n".join(
        ligne for ligne in code.splitlines() if not ligne.strip().startswith("#")
    )
    executable = executable.split('"""', 2)[-1]
    assert "fillna" not in executable


def test_h_bis_la_coexistence_nan_zero_est_effective(source_simple, referentiel):
    """La preuve par l'effet : les deux etats coexistent dans une meme grille."""
    historique, _ = historique_jour_dense(
        [PRODUIT_ID],
        source=source_simple,
        watermark=dt.datetime(2026, 3, 6, 0, 0),
        referentiel=referentiel,
    )
    valeurs = _serie(historique)
    assert (valeurs == 0.0).any()
    assert valeurs.isna().any()


# --- I. Un vrai zero SQL reste un vrai zero ----------------------------------


def test_i_un_zero_ecrit_en_base_est_conserve_tel_quel(referentiel):
    """Indistinguable du 0 fabrique en valeur, mais compte comme jour REEL."""
    source = _source(
        [
            _ligne(PRODUIT_ID, "2026-03-02", 10.0),
            _ligne(PRODUIT_ID, "2026-03-03", 0.0),  # vrai zero SQL
            _ligne(PRODUIT_ID, "2026-03-04", 5.0),
        ]
    )
    historique, rapport = historique_jour_dense(
        [PRODUIT_ID],
        source=source,
        watermark=dt.datetime(2026, 3, 5, 0, 0),
        referentiel=referentiel,
    )
    assert _serie(historique).loc[pd.Timestamp("2026-03-03")] == 0.0
    # Aucun jour n'a eu besoin d'etre fabrique : les trois sont ecrits.
    assert rapport.jours_reels["P_TEST"] == 3
    assert rapport.jours_zeros["P_TEST"] == 0


# --- Proprietes de forme et garde-fous ---------------------------------------


def test_format_conforme_au_contrat_du_predicteur(source_simple, referentiel):
    historique, _ = historique_jour_dense(
        [PRODUIT_ID],
        source=source_simple,
        watermark=dt.datetime(2026, 3, 9, 0, 0),
        referentiel=referentiel,
    )
    assert tuple(historique.columns) == COLONNES_HISTORIQUE
    assert historique["nb_transactions"].dtype == np.dtype("float64")
    assert pd.api.types.is_datetime64_any_dtype(historique["date"])


def test_serie_journaliere_relit_la_grille_sans_perte(source_simple, referentiel):
    """L'historique doit traverser la fonction gelee que consomme le predicteur."""
    from src.models.validate_subgroup_B import serie_journaliere

    historique, _ = historique_jour_dense(
        [PRODUIT_ID],
        source=source_simple,
        watermark=dt.datetime(2026, 3, 9, 0, 0),
        referentiel=referentiel,
    )
    serie = serie_journaliere(historique, "P_TEST")
    assert serie.notna().sum() == 7
    assert serie.loc[pd.Timestamp("2026-03-03")] == 0.0


def test_produit_sans_observation_ne_fabrique_rien(referentiel):
    source = _source([_ligne(PRODUIT_ID, "2026-03-02", 10.0)])
    historique, rapport = historique_jour_dense(
        [PRODUIT_ID, 28],
        source=source,
        watermark=dt.datetime(2026, 3, 9, 0, 0),
        referentiel=referentiel,
    )
    assert "P_AUTRE" in rapport.produits_absents
    assert (historique["produit"] == "P_AUTRE").sum() == 0


def test_produit_hors_referentiel_est_refuse(source_simple, referentiel):
    with pytest.raises(DonneesInvalides, match="referentiel"):
        historique_jour_dense(
            [999],
            source=source_simple,
            watermark=dt.datetime(2026, 3, 9, 0, 0),
            referentiel=referentiel,
        )


def test_perimetre_vide_est_refuse(source_simple, referentiel):
    with pytest.raises(DonneesInvalides):
        historique_jour_dense(
            [], source=source_simple, watermark=None, referentiel=referentiel
        )
