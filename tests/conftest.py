"""Fixtures pytest partagées par tous les tests du projet.

RÈGLE ABSOLUE : les tests ne dépendent JAMAIS du fichier source de 801 Mo
(data/raw/MyWafacash.csv). Toutes les données de test sont synthétiques et
générées ici, au même schéma que le vrai fichier :
MN_ref_op ; MN_date_op ; MN_id_carte ; Libelle_service_B3G ; MN_montant_source_M

Le schéma est calqué sur l'inspection réelle du fichier (cf.
`reports/qualite_donnees.md` §1), y compris ses défauts : identifiants
alphanumériques et libellés porteurs d'espaces parasites en fin de chaîne.
Une fixture « propre » masquerait précisément les cas que le pipeline doit
savoir traiter.
"""

import numpy as np
import pandas as pd
import pytest


def pytest_configure(config):
    """Déclare les marqueurs personnalisés du projet.

    `lent` marque les tests qui entraînent réellement un modèle sur les données
    de développement. Ils vérifient le DISPOSITIF (le modèle apprend-il, reçoit-il
    les bonnes variables) et non la performance, mais coûtent plusieurs minutes.

        pytest -m "not lent"    # suite rapide
    """
    config.addinivalue_line(
        "markers", "lent: test entraînant un vrai modèle (plusieurs minutes)",
    )


# Format d'horodatage du fichier réel, appliqué explicitement (jamais inféré).
FORMAT_DATE_SOURCE = "%Y-%m-%d %H:%M:%S"

# Libellés calqués sur le fichier réel. Deux d'entre eux portent des espaces
# de fin, comme `mobile to mobile réception  ` et `versement propre ` dans la
# source : c'est le risque n°1 du CDC §10, il doit être représenté ici.
_PRODUITS_FACTICES = [
    "mobile to mobile emission",
    "mobile to mobile réception  ",
    "versement propre ",
    "PAIEMENT FACTURE",
]


def _references_factices(n: int, rng: np.random.Generator) -> list[str]:
    """Références au format réel : `WFCMAR` + horodatage + séquence."""
    return [f"WFCMAR2025010{i % 9 + 1}{rng.integers(10**9, 10**10)}" for i in range(n)]


def _cartes_factices(n: int, rng: np.random.Generator) -> list[str]:
    """Identifiants de carte au format réel : préfixe alphabétique + 17 chiffres.

    Le fichier réel contient des valeurs comme `WF23073154539269042` et
    `CO25240123659881952` : ce sont des CHAÎNES, jamais des entiers. Une
    fixture générant des entiers laisserait passer un typage erroné.
    """
    prefixes = rng.choice(["WF", "CO"], size=n)
    return [f"{p}{rng.integers(10**16, 10**17)}" for p in prefixes]


@pytest.fixture
def df_transactions_factice() -> pd.DataFrame:
    """Petit DataFrame de transactions unitaires synthétiques.

    Quelques produits sur cinq jours, au même schéma (noms, ordre et types de
    colonnes) que le fichier réel, pour tester l'agrégation, la complétion de
    grille et le nettoyage des libellés sans toucher aux vraies données.
    """
    rng = np.random.default_rng(42)
    n_lignes = 500

    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(
        rng.integers(0, 5 * 24 * 60 * 60, size=n_lignes), unit="s"
    )

    return pd.DataFrame(
        {
            "MN_ref_op": pd.Series(_references_factices(n_lignes, rng), dtype="string"),
            "MN_date_op": pd.Series(
                dates.strftime(FORMAT_DATE_SOURCE), dtype="string"
            ),
            "MN_id_carte": pd.Series(_cartes_factices(n_lignes, rng), dtype="string"),
            "Libelle_service_B3G": pd.Series(
                rng.choice(_PRODUITS_FACTICES, size=n_lignes), dtype="string"
            ),
            "MN_montant_source_M": pd.Series(
                rng.uniform(50, 5000, size=n_lignes).round(2), dtype="float32"
            ),
        }
    )


@pytest.fixture
def df_transactions_avec_doublons(df_transactions_factice) -> pd.DataFrame:
    """Variante portant des références dupliquées.

    Reproduit la situation réelle (400 références en doublon sur 8,9 M de
    lignes) : les jambes émission et réception d'un même transfert partagent la
    référence. La règle métier est « 1 ligne = 1 transaction » — ces lignes ne
    doivent JAMAIS être dédupliquées (CDC §4.1).
    """
    duplique = df_transactions_factice.head(10).copy()
    duplique["Libelle_service_B3G"] = "mobile to mobile réception  "
    return pd.concat([df_transactions_factice, duplique], ignore_index=True)


@pytest.fixture
def panel_factice() -> pd.DataFrame:
    """Panel minimal au contrat de données de `data/processed/panel_15min.parquet`.

    Deux produits x trois jours x 96 créneaux, `nb_transactions` en `Int32`
    nullable. Sert aux tests qui portent sur le contrat du panel plutôt que sur
    sa construction.
    """
    produits = ["produit_dense", "produit_creux"]
    dates = pd.date_range("2025-06-10", periods=3, freq="D")

    grille = pd.MultiIndex.from_product(
        [produits, dates, range(1, 97)], names=["produit", "date", "slot"]
    )
    panel = grille.to_frame(index=False)
    panel["nb_transactions"] = pd.array(
        [(s % 7) if p == "produit_dense" else (1 if s == 40 else 0)
         for p, _, s in zip(panel["produit"], panel["date"], panel["slot"], strict=True)],
        dtype="Int32",
    )
    panel["produit"] = panel["produit"].astype("category")
    panel["slot"] = panel["slot"].astype("int16")
    panel["dans_perimetre"] = True
    panel["donnee_suspecte"] = False
    return panel
