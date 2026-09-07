"""Bascule de la source du referentiel produits : CSV -> `dbo.ref_produits`.

Ce que ces tests demontrent
---------------------------
La source change, le CONTENU et la FORME ne changent pas. C'est tout l'enjeu
de l'etape : les neuf modules de production qui appellent
`charger_referentiel_produits()` doivent recevoir exactement ce qu'ils
recevaient avant, sans savoir d'ou vient la donnee.

Trois familles de tests, et la distinction compte :

1. **hors base** — le pilotage de la source, le repli et la forme rendue.
   Ils tournent partout, y compris sans SQL Server ;
2. **avec base** (marques `sql_reel`) — l'egalite reelle SQL <-> CSV sur les
   46 couples. Ils sont IGNORES si la base est injoignable, jamais rouges :
   une base absente n'est pas une regression du code ;
3. **non-regression des appelants** — les fonctions qui consomment le
   referentiel rendent la meme chose selon que la source est SQL ou CSV.

Aucun modele n'est entraine, aucune ligne n'est ecrite en base : tous les
acces SQL de ce fichier sont des SELECT.
"""

from __future__ import annotations

import logging

import pandas as pd
import pytest

from src.data.referentiel_produits import (
    CHEMIN_REFERENTIEL,
    COLONNE_ID,
    COLONNE_PRODUIT,
    N_PRODUITS,
    TABLE_SQL,
    VARIABLE_SOURCE,
    charger_referentiel_csv,
    charger_referentiel_produits,
    charger_referentiel_sql,
    mapping_id_vers_produit,
    source_effective,
)
from src.inference.exceptions import DonneesInvalides


def _base_joignable() -> bool:
    """Meme sonde que `tests/test_api_p9_2.py` : un `SELECT 1` reel."""
    try:
        from database.connexion import connexion

        with connexion() as conn:
            conn.cursor().execute("SELECT 1").fetchall()
        return True
    except Exception:
        return False


sql_reel = pytest.mark.skipif(
    not _base_joignable(),
    reason="base MyWafacash_Dev injoignable — test d'integration ignore",
)


@pytest.fixture
def csv_temoin() -> pd.DataFrame:
    """Le CSV, lu explicitement. C'est le TEMOIN : la verite d'avant l'etape."""
    return charger_referentiel_csv()


# ---------------------------------------------------------------------------
# 1. Pilotage de la source, repli, forme rendue  (sans base)
# ---------------------------------------------------------------------------


def test_source_par_defaut_est_auto(monkeypatch):
    monkeypatch.delenv(VARIABLE_SOURCE, raising=False)
    assert source_effective() == "auto"


@pytest.mark.parametrize("valeur", ["sql", "csv", "auto", "SQL", "  Csv  "])
def test_source_acceptee_et_normalisee(monkeypatch, valeur):
    monkeypatch.setenv(VARIABLE_SOURCE, valeur)
    assert source_effective() == valeur.strip().lower()


def test_source_inconnue_est_refusee(monkeypatch):
    """Une faute de frappe en production doit se voir, pas retomber en silence
    sur le comportement par defaut."""
    monkeypatch.setenv(VARIABLE_SOURCE, "postgres")
    with pytest.raises(DonneesInvalides, match="valeur inconnue"):
        source_effective()


def test_mode_csv_ne_touche_jamais_sql(monkeypatch, csv_temoin):
    """En mode 'csv', meme une couche SQL qui exploserait ne doit pas etre
    appelee. On la remplace par une bombe : si elle part, le test est rouge."""
    monkeypatch.setenv(VARIABLE_SOURCE, "csv")

    def bombe():
        raise AssertionError("la source SQL a ete sollicitee en mode 'csv'")

    monkeypatch.setattr(
        "src.data.referentiel_produits.charger_referentiel_sql", bombe
    )
    assert charger_referentiel_produits().equals(csv_temoin)


def test_mode_sql_ne_replie_pas(monkeypatch):
    """En mode 'sql' explicite, un echec est un ECHEC. Un repli silencieux
    rendrait le mode strict inutile."""
    monkeypatch.setenv(VARIABLE_SOURCE, "sql")

    def echec():
        raise DonneesInvalides("base injoignable (simule)")

    monkeypatch.setattr(
        "src.data.referentiel_produits.charger_referentiel_sql", echec
    )
    with pytest.raises(DonneesInvalides, match="injoignable"):
        charger_referentiel_produits()


def test_mode_auto_replie_sur_csv_et_le_dit(monkeypatch, caplog, csv_temoin):
    """SQL indisponible : on rend quand meme le referentiel, et le repli est
    TRACE. C'est ce qui empeche une base absente de se faire oublier."""
    monkeypatch.setenv(VARIABLE_SOURCE, "auto")

    def echec():
        raise DonneesInvalides("base injoignable (simule)")

    monkeypatch.setattr(
        "src.data.referentiel_produits.charger_referentiel_sql", echec
    )
    with caplog.at_level(logging.WARNING, logger="src.data.referentiel_produits"):
        obtenu = charger_referentiel_produits()

    assert obtenu.equals(csv_temoin)
    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert TABLE_SQL in caplog.text


def test_chemin_explicite_court_circuite_sql(monkeypatch, csv_temoin):
    """Passer un chemin doit rester une lecture de CE fichier, meme en mode
    'sql' : sinon l'argument ne voudrait plus rien dire, et les tests
    existants qui s'en servent liraient la base a leur insu."""
    monkeypatch.setenv(VARIABLE_SOURCE, "sql")

    def bombe():
        raise AssertionError("SQL sollicite malgre un chemin explicite")

    monkeypatch.setattr(
        "src.data.referentiel_produits.charger_referentiel_sql", bombe
    )
    assert charger_referentiel_produits(CHEMIN_REFERENTIEL).equals(csv_temoin)


def test_structure_rendue_inchangee(csv_temoin):
    """Contrat de forme attendu par les neuf appelants."""
    assert list(csv_temoin.columns) == [COLONNE_ID, COLONNE_PRODUIT]
    assert csv_temoin[COLONNE_ID].dtype.kind == "i"
    assert csv_temoin[COLONNE_PRODUIT].dtype == object
    assert csv_temoin[COLONNE_ID].tolist() == list(range(1, N_PRODUITS + 1))
    assert csv_temoin.index.tolist() == list(range(N_PRODUITS))


# ---------------------------------------------------------------------------
# 2. Egalite reelle SQL <-> CSV  (base requise)
# ---------------------------------------------------------------------------


@sql_reel
def test_sql_rend_46_produits():
    table = charger_referentiel_sql()
    assert len(table) == N_PRODUITS
    assert table[COLONNE_ID].tolist() == list(range(1, N_PRODUITS + 1))
    assert table[COLONNE_PRODUIT].nunique() == N_PRODUITS


@sql_reel
def test_sql_identique_au_csv(csv_temoin):
    """Le test central de l'etape : egalite STRICTE, colonnes, dtypes, ordre,
    index et contenu compris."""
    assert charger_referentiel_sql().equals(csv_temoin)


@sql_reel
def test_chaque_id_porte_le_meme_libelle(csv_temoin):
    """Egalite couple par couple, accents et casse compris. `equals` le couvre
    deja, mais un echec ici NOMME le produit fautif au lieu de dire 'False'."""
    sql = dict(
        zip(charger_referentiel_sql()[COLONNE_ID], charger_referentiel_sql()[COLONNE_PRODUIT])
    )
    csv = dict(zip(csv_temoin[COLONNE_ID], csv_temoin[COLONNE_PRODUIT]))
    ecarts = {i: (csv[i], sql.get(i)) for i in csv if csv[i] != sql.get(i)}
    assert not ecarts, f"libelles divergents (csv, sql) : {ecarts}"


@sql_reel
def test_libelles_repris_sans_normalisation(csv_temoin):
    """Aucun RTRIM, aucune reaccentuation, aucun changement de casse a la
    lecture SQL. Le referentiel doit rester le miroir du CSV."""
    for libelle in charger_referentiel_sql()[COLONNE_PRODUIT]:
        assert libelle == libelle.strip() or libelle in set(csv_temoin[COLONNE_PRODUIT])
    assert set(charger_referentiel_sql()[COLONNE_PRODUIT]) == set(
        csv_temoin[COLONNE_PRODUIT]
    )


@sql_reel
def test_produit_connu_retrouve(csv_temoin):
    """Un produit nomme, resolu par la source SQL."""
    mapping = mapping_id_vers_produit(charger_referentiel_sql())
    attendu = dict(zip(csv_temoin[COLONNE_ID], csv_temoin[COLONNE_PRODUIT]))
    for produit_id in (1, 14, 28, 33, 46):
        assert mapping[produit_id] == attendu[produit_id]


@sql_reel
def test_produit_inconnu_conserve_le_comportement(monkeypatch):
    """Un id absent du referentiel reste un KeyError du dictionnaire, comme
    avant : la bascule de source ne cree aucun libelle de secours."""
    monkeypatch.setenv(VARIABLE_SOURCE, "sql")
    mapping = mapping_id_vers_produit(charger_referentiel_produits())
    assert 47 not in mapping
    with pytest.raises(KeyError):
        mapping[47]
    assert mapping.get(47) is None


@sql_reel
def test_defaut_auto_prend_bien_sql(monkeypatch, csv_temoin):
    """Quand la base repond, 'auto' lit SQL — et pas le CSV par facilite."""
    monkeypatch.setenv(VARIABLE_SOURCE, "auto")
    appels: list[str] = []
    vrai = charger_referentiel_sql

    def espion():
        appels.append("sql")
        return vrai()

    monkeypatch.setattr(
        "src.data.referentiel_produits.charger_referentiel_sql", espion
    )
    obtenu = charger_referentiel_produits()
    assert appels == ["sql"], "la source SQL n'a pas ete sollicitee en mode auto"
    assert obtenu.equals(csv_temoin)


@sql_reel
def test_lecture_sql_est_en_lecture_seule():
    """Aucune des trois tables de production n'est ecrite par cette bascule :
    on verifie que leur cardinalite est identique avant et apres un chargement
    du referentiel."""
    from database.connexion import connexion

    tables = (
        "dbo.monitoring_activite_produits",
        "dbo.monitoring_predictions",
        "dbo.monitoring_profils_produits",
    )

    def cardinalites() -> dict[str, int]:
        with connexion() as conn:
            curseur = conn.cursor()
            resultat = {}
            for table in tables:
                curseur.execute(f"SELECT COUNT(*) FROM {table}")
                resultat[table] = curseur.fetchone()[0]
        return resultat

    avant = cardinalites()
    charger_referentiel_sql()
    charger_referentiel_produits()
    assert cardinalites() == avant


# ---------------------------------------------------------------------------
# 3. Non-regression des appelants
# ---------------------------------------------------------------------------


@sql_reel
def test_registre_api_identique_selon_la_source(monkeypatch, csv_temoin):
    """`/api/activite` resout ses libelles par la meme fonction : le registre
    produit doit etre identique bit a bit selon que la source est SQL ou CSV."""
    from src.api.service_activite import _registre_produits

    monkeypatch.setenv(VARIABLE_SOURCE, "csv")
    par_csv = _registre_produits()
    monkeypatch.setenv(VARIABLE_SOURCE, "sql")
    par_sql = _registre_produits()

    assert par_sql == par_csv
    assert len(par_sql) == N_PRODUITS
    assert par_sql[33]["libelle"] == dict(
        zip(csv_temoin[COLONNE_ID], csv_temoin[COLONNE_PRODUIT])
    )[33]


@sql_reel
def test_coherence_registre_de_routage_tenue_par_sql():
    """Le controle croise referentiel <-> registre de routage passe avec la
    source SQL. C'est lui qui garantit qu'un produit_id remonte de SQL se
    traduit toujours en un libelle routable."""
    from src.data.referentiel_produits import verifier_coherence_registre

    verifier_coherence_registre(charger_referentiel_sql())


@sql_reel
def test_perimetres_p9_15_inchanges(monkeypatch):
    """Les regles P9-15 (46 produits profiles, 21 servis en ML) ne dependent
    pas de la source du referentiel."""
    from src.data.profils_produits import (
        perimetre_predictions_ml,
        perimetre_profils,
    )

    monkeypatch.setenv(VARIABLE_SOURCE, "csv")
    profils_csv, ml_csv = perimetre_profils(), perimetre_predictions_ml()
    monkeypatch.setenv(VARIABLE_SOURCE, "sql")
    assert perimetre_profils() == profils_csv
    assert perimetre_predictions_ml() == ml_csv


# ---------------------------------------------------------------------------
# 4. Validation du libelle : manquant, vide, 'nan'
# ---------------------------------------------------------------------------
#
# Correction d'un defaut latent : `_normaliser` fait un `.astype(str)`, qui
# transforme le NaN de pandas en la CHAINE 'nan'. Un libelle manquant devenait
# donc un libelle d'apparence valide — unique, non nul, de longueur correcte —
# et traversait toutes les validations. Le referentiel de production aurait
# accepte un produit nomme `nan`.
#
# Le controle est pose dans `valider_referentiel`, donc dans le validateur
# PARTAGE par les deux sources, et AVANT la conversion en chaine.


def _csv_temporaire(tmp_path, remplacements: dict[int, str]):
    """46 lignes valides, sauf celles que le test remplace explicitement."""
    lignes = ["produit_id;produit"]
    for i in range(1, N_PRODUITS + 1):
        lignes.append(remplacements.get(i, f"{i};Produit {i}"))
    chemin = tmp_path / "produits.csv"
    chemin.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    return chemin


def test_A_csv_valide_accepte(tmp_path):
    """Temoin : la correction ne rejette pas ce qui est valide."""
    table = charger_referentiel_csv(_csv_temporaire(tmp_path, {}))
    assert len(table) == N_PRODUITS
    assert table[COLONNE_PRODUIT].tolist() == [
        f"Produit {i}" for i in range(1, N_PRODUITS + 1)
    ]


def test_B_cellule_vide_rejetee(tmp_path):
    """`7;` — pandas la lit NaN."""
    chemin = _csv_temporaire(tmp_path, {7: "7;"})
    with pytest.raises(DonneesInvalides, match=r"libelle manquant pour produit_id \[7\]"):
        charger_referentiel_csv(chemin)


def test_C_champ_absent_rejete(tmp_path):
    """`7` sans separateur : le champ n'existe pas du tout."""
    chemin = _csv_temporaire(tmp_path, {7: "7"})
    with pytest.raises(DonneesInvalides, match=r"libelle manquant pour produit_id \[7\]"):
        charger_referentiel_csv(chemin)


@pytest.mark.parametrize("texte", ["nan", "NaN", "NA", "N/A", "null"])
def test_D_libelle_nan_rejete(tmp_path, texte):
    """Le texte 'nan' ecrit tel quel dans le CSV.

    Il figure dans la liste `na_values` par defaut de pandas : apres lecture, il
    est INDISCERNABLE d'une cellule vide. Les traiter differemment supposerait
    de deviner une intention que le fichier ne porte plus — on refuse les deux.
    """
    chemin = _csv_temporaire(tmp_path, {7: f"7;{texte}"})
    with pytest.raises(DonneesInvalides, match=r"libelle manquant pour produit_id \[7\]"):
        charger_referentiel_csv(chemin)


def test_D_bis_libelle_nan_ne_devient_jamais_une_chaine(tmp_path):
    """Le defaut exact, verrouille : plus aucun chemin ne rend le libelle 'nan'."""
    chemin = _csv_temporaire(tmp_path, {7: "7;"})
    try:
        table = charger_referentiel_csv(chemin)
    except DonneesInvalides:
        return
    pytest.fail(f"libelle accepte : {table.loc[6, COLONNE_PRODUIT]!r}")


def test_libelle_fait_d_espaces_rejete(tmp_path):
    """'   ' n'est pas NaN : il est unique, non nul, de longueur acceptable, et
    ne serait rattrape par aucun autre controle. Un produit sans nom n'est
    pourtant pas routable."""
    chemin = _csv_temporaire(tmp_path, {7: "7;   "})
    with pytest.raises(DonneesInvalides, match=r"libelle vide pour produit_id \[7\]"):
        charger_referentiel_csv(chemin)


def test_E_produit_id_invalide_rejete(tmp_path):
    with pytest.raises(DonneesInvalides, match="hors 1..46"):
        charger_referentiel_csv(_csv_temporaire(tmp_path, {7: "0;Produit 7"}))


def test_E_bis_produit_id_manquant_rejete(tmp_path):
    with pytest.raises(DonneesInvalides, match="produit_id manquant"):
        charger_referentiel_csv(_csv_temporaire(tmp_path, {7: ";Produit 7"}))


def test_F_doublon_de_libelle_rejete(tmp_path):
    with pytest.raises(DonneesInvalides, match="libelle"):
        charger_referentiel_csv(_csv_temporaire(tmp_path, {7: "7;Produit 8"}))


def test_F_bis_doublon_d_id_rejete(tmp_path):
    with pytest.raises(DonneesInvalides, match="duplique"):
        charger_referentiel_csv(_csv_temporaire(tmp_path, {7: "8;Produit 7"}))


def test_G_les_46_produits_reels_sont_inchanges(csv_temoin):
    """Le vrai referentiel traverse la validation renforcee sans une seule
    difference. C'est ce qui prouve que la correction ne touche pas les donnees
    valides."""
    assert len(csv_temoin) == N_PRODUITS
    assert csv_temoin[COLONNE_ID].tolist() == list(range(1, N_PRODUITS + 1))
    assert not csv_temoin[COLONNE_PRODUIT].isna().any()
    assert not (csv_temoin[COLONNE_PRODUIT].str.strip() == "").any()
    assert "nan" not in csv_temoin[COLONNE_PRODUIT].tolist()
    assert csv_temoin[COLONNE_PRODUIT].nunique() == N_PRODUITS


def test_validateur_partage_par_les_deux_sources():
    """Le controle vit dans `valider_referentiel`, appele par `_normaliser`,
    lui-meme sur le chemin des DEUX lecteurs. Les sources ne peuvent donc pas
    diverger sur le contrat metier."""
    import inspect

    from src.data import referentiel_produits as module

    normalise = inspect.getsource(module._normaliser)
    assert "valider_referentiel(table)" in normalise
    for lecteur in (module.charger_referentiel_csv, module.charger_referentiel_sql):
        assert "_normaliser(" in inspect.getsource(lecteur)


def test_le_libelle_manquant_est_refuse_avant_la_conversion_en_chaine():
    """L'ordre est le defaut lui-meme : apres `.astype(str)`, NaN vaut 'nan' et
    le controle ne verrait plus rien."""
    from src.data import referentiel_produits as module

    table = pd.DataFrame(
        {
            COLONNE_ID: list(range(1, N_PRODUITS + 1)),
            COLONNE_PRODUIT: [None] + [f"P{i}" for i in range(2, N_PRODUITS + 1)],
        }
    )
    with pytest.raises(DonneesInvalides, match="libelle manquant"):
        module.valider_referentiel(table)


@sql_reel
def test_H_sql_et_csv_produisent_le_meme_mapping(csv_temoin):
    """Apres la correction, les deux sources rendent toujours le meme mapping."""
    assert charger_referentiel_sql().equals(csv_temoin)
    assert mapping_id_vers_produit(charger_referentiel_sql()) == mapping_id_vers_produit(
        csv_temoin
    )


@sql_reel
def test_H_bis_la_source_sql_traverse_la_validation_renforcee(monkeypatch):
    """La table SQL reelle passe le validateur renforce — c'est-a-dire qu'aucun
    de ses 46 libelles n'est vide ni manquant."""
    monkeypatch.setenv(VARIABLE_SOURCE, "sql")
    table = charger_referentiel_produits()
    assert len(table) == N_PRODUITS
    assert not table[COLONNE_PRODUIT].isna().any()
