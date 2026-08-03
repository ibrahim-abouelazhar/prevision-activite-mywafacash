"""Fixtures pytest partagées par tous les tests du projet.

RÈGLE ABSOLUE : les tests ne dépendent JAMAIS du fichier source de 801 Mo
(data/raw/MyWafacash.csv). Toutes les données de test sont synthétiques et
générées ici, au même schéma que le vrai fichier :
MN_ref_op ; MN_date_op ; MN_id_carte ; Libelle_service_B3G ; MN_montant_source_M
"""

import numpy as np
import pandas as pd
import pytest

# Squelette à enrichir dans les conversations dédiées (davantage de produits,
# de cas limites : jours vides, créneaux sans transaction, doublons, etc.)

_PRODUITS_FACTICES = [
    "EMISSION CASH EXPRESS",
    "RECEPTION CASH EXPRESS",
    "PAIEMENT FACTURE",
]


@pytest.fixture
def df_transactions_factice() -> pd.DataFrame:
    """Petit DataFrame de transactions unitaires synthétiques.

    Quelques produits sur quelques jours, au même schéma (noms et ordre de
    colonnes) que le fichier réel, pour tester l'agrégation, le filtrage par
    seuil et la construction de la grille 15 min sans toucher aux vraies
    données.
    """
    rng = np.random.default_rng(42)
    n_lignes = 500

    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(
        rng.integers(0, 5 * 24 * 60 * 60, size=n_lignes), unit="s"
    )

    return pd.DataFrame(
        {
            "MN_ref_op": [f"OP{i:07d}" for i in range(n_lignes)],
            "MN_date_op": dates.strftime("%Y-%m-%d %H:%M:%S"),
            "MN_id_carte": rng.integers(1_000_000, 9_999_999, size=n_lignes),
            "Libelle_service_B3G": rng.choice(_PRODUITS_FACTICES, size=n_lignes),
            "MN_montant_source_M": rng.uniform(50, 5000, size=n_lignes).round(2),
        }
    )
