"""Tests de la lecture du fichier source brut (src/data/load_data.py).

RÈGLE ABSOLUE : aucun test n'ouvre `data/raw/MyWafacash.csv`. Chaque test écrit
un CSV temporaire **au format exact de la source** — séparateur `;`, encodage
UTF-8 avec BOM, fins de ligne CRLF — à partir des fixtures synthétiques de
`conftest.py`, puis fait pointer une copie de la configuration dessus.

Couvre : itération par blocs, dtypes explicites, parsing de date au format
déclaré (et échec bruyant sinon), sélection de colonnes selon
`donnees.inclure_montant`, et le comptage indépendant utilisé par le
recoupement d'intégrité du plan 3.3.

HISTORIQUE — ce fichier visait auparavant `src.data.aggregate_raw_logs` et cinq
fonctions de `load_data` (`valider_dataset`, `completer_slots_manquants`,
`marquer_donnees_suspectes`, `sauvegarder_donnees_propres`,
`clean_known_data_issues`) qui n'existent dans aucun module du projet :
c'était l'API de la version antérieure sur données simulées, jamais portée.
`agreger_logs_bruts` ne subsiste que dans `archive/`. Leurs équivalents actuels
(`controler_integrite`, `completer_grille`, `appliquer_masque_anomalies`,
`sauvegarder_panel`) sont couverts par `tests/test_data_aggregation.py`.
"""

import copy

import pandas as pd
import pytest

from src.config_loader import load_config
from src.data.load_data import (
    chemin_source,
    colonnes_utiles,
    compter_lignes_brutes_par_produit,
    dtypes_source,
    lire_blocs,
    lire_premieres_lignes,
)

# Format réel du fichier source, constaté à l'inspection (cf. reports/qualite_donnees.md).
SEPARATEUR = ";"
ENCODAGE = "utf-8-sig"
FIN_DE_LIGNE = "\r\n"


@pytest.fixture(scope="module")
def config_reelle() -> dict:
    """Configuration du projet, pour hériter du vrai schéma de colonnes."""
    return load_config()


def _ecrire_source_factice(df: pd.DataFrame, chemin, config: dict) -> dict:
    """Écrit `df` au format exact de la source et renvoie une config pointant dessus."""
    df.to_csv(
        chemin,
        sep=SEPARATEUR,
        index=False,
        encoding=ENCODAGE,
        lineterminator=FIN_DE_LIGNE,
    )
    config_test = copy.deepcopy(config)
    config_test["donnees"]["fichier_source"] = str(chemin)
    config_test["donnees"]["chunksize"] = 120
    return config_test


@pytest.fixture
def source_factice(tmp_path, df_transactions_factice, config_reelle):
    """CSV temporaire au format source + configuration associée."""
    chemin = tmp_path / "source_factice.csv"
    config = _ecrire_source_factice(df_transactions_factice, chemin, config_reelle)
    return config, df_transactions_factice


class TestAucunAccesAuFichierReel:
    def test_la_source_de_test_nest_jamais_dans_data_raw(self, source_factice):
        """Garde-fou : si un test lisait réellement les 801 Mo, il le ferait ici."""
        config, _ = source_factice
        assert "raw" not in chemin_source(config).parts

    def test_fichier_source_absent_leve_filenotfounderror(self, config_reelle, tmp_path):
        config = copy.deepcopy(config_reelle)
        config["donnees"]["fichier_source"] = str(tmp_path / "inexistant.csv")
        with pytest.raises(FileNotFoundError, match="introuvable"):
            chemin_source(config)


class TestLirePremieresLignes:
    def test_entete_conforme_au_schema_de_la_config(self, source_factice, config_reelle):
        config, _ = source_factice
        entete = lire_premieres_lignes(config, n=1)[0]
        attendues = list(config_reelle["donnees"]["colonnes"].values())
        assert entete.split(SEPARATEUR) == attendues

    def test_le_bom_nest_pas_restitue_dans_le_texte(self, source_factice):
        """L'encodage utf-8-sig doit absorber le BOM : sans quoi le nom de la
        première colonne porterait un caractère invisible."""
        config, _ = source_factice
        assert not lire_premieres_lignes(config, n=1)[0].startswith("﻿")

    def test_n_limite_le_nombre_de_lignes(self, source_factice):
        config, _ = source_factice
        assert len(lire_premieres_lignes(config, n=4)) == 4


class TestDtypesEtColonnes:
    def test_identifiants_lus_en_chaine_jamais_en_entier(self, config_reelle):
        """`MN_id_carte` vaut `WF23073154539269042` : un typage numérique
        perdrait le préfixe et les zéros de tête."""
        dtypes = dtypes_source(config_reelle)
        col = config_reelle["donnees"]["colonnes"]
        assert dtypes[col["reference"]] == "string"
        assert dtypes[col["carte"]] == "string"
        assert dtypes[col["produit"]] == "string"

    def test_montant_exclu_par_defaut(self, config_reelle):
        """CDC §4.3 : le montant est hors périmètre de la phase 1."""
        config = copy.deepcopy(config_reelle)
        config["donnees"]["inclure_montant"] = False
        assert config["donnees"]["colonnes"]["montant"] not in colonnes_utiles(config)

    def test_montant_inclus_si_active(self, config_reelle):
        config = copy.deepcopy(config_reelle)
        config["donnees"]["inclure_montant"] = True
        assert config["donnees"]["colonnes"]["montant"] in colonnes_utiles(config)


class TestLireBlocs:
    def test_toutes_les_lignes_sont_restituees(self, source_factice):
        config, df = source_factice
        total = sum(len(bloc) for bloc in lire_blocs(config))
        assert total == len(df)

    def test_decoupage_effectif_en_plusieurs_blocs(self, source_factice):
        """500 lignes par blocs de 120 : le découpage doit réellement avoir lieu,
        sans quoi le test de conservation ne prouverait rien."""
        config, _ = source_factice
        tailles = [len(bloc) for bloc in lire_blocs(config)]
        assert len(tailles) == 5
        assert tailles == [120, 120, 120, 120, 20]

    def test_colonne_horodatage_ajoutee_et_typee(self, source_factice):
        config, _ = source_factice
        bloc = next(iter(lire_blocs(config)))
        assert "_horodatage" in bloc.columns
        assert pd.api.types.is_datetime64_any_dtype(bloc["_horodatage"])

    def test_horodatage_fidele_au_texte_source(self, source_factice):
        config, df = source_factice
        bloc = next(iter(lire_blocs(config)))
        attendu = pd.to_datetime(df["MN_date_op"].iloc[0], format="%Y-%m-%d %H:%M:%S")
        assert bloc["_horodatage"].iloc[0] == attendu

    def test_sans_parsing_de_date_la_colonne_reste_absente(self, source_factice):
        config, _ = source_factice
        bloc = next(iter(lire_blocs(config, parser_date=False)))
        assert "_horodatage" not in bloc.columns

    def test_est_bien_un_generateur_pas_une_liste(self, source_factice):
        """Le fichier réel ne tient pas en mémoire : `lire_blocs` doit rendre
        la main bloc par bloc, jamais matérialiser l'ensemble."""
        import types

        config, _ = source_factice
        assert isinstance(lire_blocs(config), types.GeneratorType)

    def test_selection_de_colonnes_respectee(self, source_factice, config_reelle):
        config, _ = source_factice
        col = config_reelle["donnees"]["colonnes"]
        voulues = [col["date"], col["produit"]]
        bloc = next(iter(lire_blocs(config, colonnes=voulues)))
        assert set(bloc.columns) == {*voulues, "_horodatage"}

    def test_format_de_date_non_conforme_leve_valueerror(
        self, tmp_path, df_transactions_factice, config_reelle
    ):
        """Un parsing permissif produirait des NaT, donc des transactions
        perdues sans trace. L'échec doit être bruyant et nommer le format."""
        df = df_transactions_factice.copy()
        df["MN_date_op"] = pd.Series(
            pd.to_datetime(df["MN_date_op"]).dt.strftime("%d/%m/%Y %H:%M:%S"),
            dtype="string",
        )
        chemin = tmp_path / "mauvais_format.csv"
        config = _ecrire_source_factice(df, chemin, config_reelle)

        with pytest.raises(ValueError, match="format declare"):
            list(lire_blocs(config))


class TestComptageIndependant:
    """Le recoupement du plan 3.3 n'a de valeur que si ce comptage n'emprunte
    RIEN au chemin de code de l'agrégateur : lecture binaire, découpage manuel,
    aucun recours à pandas."""

    def test_total_egal_au_nombre_de_lignes(self, source_factice):
        config, df = source_factice
        _, total, malformees = compter_lignes_brutes_par_produit(config)
        assert total == len(df)
        assert malformees == 0

    def test_comptage_par_produit_concordant_avec_pandas(self, source_factice):
        config, df = source_factice
        comptage, _, _ = compter_lignes_brutes_par_produit(config)
        attendu = df["Libelle_service_B3G"].value_counts().to_dict()
        assert dict(comptage) == attendu

    def test_libelles_restitues_bruts_avec_leurs_espaces(self, source_factice):
        """Le comptage doit rendre les libellés NON nettoyés : c'est ce qui
        permet de mesurer l'effet du `.strip()` de l'agrégateur."""
        comptage, _, _ = compter_lignes_brutes_par_produit(source_factice[0])
        assert any(libelle != libelle.strip() for libelle in comptage)

    def test_entete_non_comptee_comme_une_transaction(self, source_factice, config_reelle):
        comptage, _, _ = compter_lignes_brutes_par_produit(source_factice[0])
        assert config_reelle["donnees"]["colonnes"]["produit"] not in comptage

    def test_colonne_produit_absente_leve_valueerror(self, tmp_path, config_reelle):
        chemin = tmp_path / "sans_produit.csv"
        chemin.write_bytes(
            "a;b;c;d;e\r\n1;2;3;4;5\r\n".encode(ENCODAGE)
        )
        config = copy.deepcopy(config_reelle)
        config["donnees"]["fichier_source"] = str(chemin)
        with pytest.raises(ValueError, match="absente de l'en-tete"):
            compter_lignes_brutes_par_produit(config)

    def test_ligne_finale_sans_saut_de_ligne_est_comptee(self, tmp_path, config_reelle):
        """Le découpage par blocs d'octets reporte la dernière ligne tronquée :
        si elle n'est pas traitée après la boucle, une transaction disparaît."""
        col = config_reelle["donnees"]["colonnes"]
        entete = SEPARATEUR.join(col.values())
        contenu = (
            f"{entete}\r\n"
            f"REF1;2025-01-01 08:00:00;WF1;retrait;10.0\r\n"
            f"REF2;2025-01-01 09:00:00;WF2;retrait;20.0"  # pas de saut final
        )
        chemin = tmp_path / "sans_saut_final.csv"
        chemin.write_bytes(contenu.encode(ENCODAGE))

        config = copy.deepcopy(config_reelle)
        config["donnees"]["fichier_source"] = str(chemin)
        comptage, total, _ = compter_lignes_brutes_par_produit(config)

        assert total == 2
        assert comptage["retrait"] == 2


class TestDoublonsDeReference:
    """CDC §4.1 : « 1 ligne = 1 transaction », aucune déduplication, même sur
    MN_ref_op. Les jambes émission et réception d'un même transfert partagent
    légitimement la référence — les dédupliquer effacerait un produit entier."""

    def test_les_lignes_dupliquees_sont_toutes_lues(
        self, tmp_path, df_transactions_avec_doublons, config_reelle
    ):
        chemin = tmp_path / "avec_doublons.csv"
        config = _ecrire_source_factice(df_transactions_avec_doublons, chemin, config_reelle)

        total = sum(len(bloc) for bloc in lire_blocs(config))

        assert total == len(df_transactions_avec_doublons)
        assert total == 510  # 500 + 10 lignes volontairement dupliquées

    def test_le_comptage_independant_ne_deduplique_pas(
        self, tmp_path, df_transactions_avec_doublons, config_reelle
    ):
        chemin = tmp_path / "avec_doublons.csv"
        config = _ecrire_source_factice(df_transactions_avec_doublons, chemin, config_reelle)

        _, total, _ = compter_lignes_brutes_par_produit(config)

        assert total == len(df_transactions_avec_doublons)
