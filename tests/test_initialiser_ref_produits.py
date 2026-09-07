"""Initialisation versionnee de `dbo.ref_produits` depuis le CSV.

Ce que ces tests demontrent
---------------------------
Le mecanisme sait reconstruire la table sur une base neuve, et sait REFUSER
quand ce serait dangereux. Les quatre etats possibles de la table sont
verrouilles un par un :

    A. absente              -> creee puis alimentee
    B. presente et vide     -> alimentee
    C. presente, identique  -> AUCUNE ecriture
    D. presente, differente -> refus explicite, aucune ecriture

Le cas D est le coeur du fichier. Les `produit_id` sont des cles etrangeres de
fait, deja ecrites dans les trois tables de monitoring : un ecrasement
silencieux reattribuerait de l'historique d'un produit a un autre. Les tests
verifient donc non seulement que le script leve, mais qu'il n'a RIEN ecrit et
qu'il nomme les ecarts.

L'essentiel tourne sur `tests/double_ref_produits.py`, qui rejoue les
contraintes de la DDL sans serveur. Les tests marques `sql_reel` sont ignores
si la base est injoignable — une base absente n'est pas une regression du code.
Ils sont volontairement NON destructifs : ils constatent l'etat existant, ils
ne recreent rien.
"""

from __future__ import annotations

import pytest

from scripts import initialiser_ref_produits as init
from src.data.referentiel_produits import (
    COLONNE_ID,
    COLONNE_PRODUIT,
    N_PRODUITS,
    charger_referentiel_csv,
    charger_referentiel_produits,
)
from src.inference.exceptions import DonneesInvalides
from tests.double_ref_produits import (
    BaseRefProduitsMemoire,
    ContrainteRefProduitsViolee,
    fabrique,
)


@pytest.fixture
def attendu() -> list[tuple[int, str]]:
    """Les 46 couples du CSV — la verite que le mecanisme doit reproduire."""
    table = charger_referentiel_csv()
    return [
        (int(i), str(libelle))
        for i, libelle in zip(table[COLONNE_ID], table[COLONNE_PRODUIT])
    ]


def _ecritures(base: BaseRefProduitsMemoire) -> list[str]:
    """Requetes qui MODIFIENT la table, DDL exclue."""
    return [
        sql
        for sql in base.sql_emis
        if sql.upper().startswith(("INSERT", "UPDATE", "DELETE", "MERGE", "TRUNCATE"))
    ]


# ---------------------------------------------------------------------------
# Validation de la source
# ---------------------------------------------------------------------------


def test_source_lit_les_46_couples(attendu):
    assert init.lire_source() == attendu
    assert len(attendu) == N_PRODUITS


def test_csv_invalide_refuse(tmp_path):
    """Cardinalite fausse : la validation existante (P8-1B) doit mordre avant
    toute connexion."""
    chemin = tmp_path / "produits.csv"
    chemin.write_text("produit_id;produit\n1;A\n2;B\n", encoding="utf-8")
    with pytest.raises(DonneesInvalides, match="2 lignes, 46 attendues"):
        init.lire_source(chemin)


def test_csv_libelle_vide_refuse(tmp_path):
    """Une cellule vide est lue comme NaN par pandas : c'est le validateur
    PARTAGE qui la refuse, pas un controle propre a ce script."""
    lignes = ["produit_id;produit"] + [
        f"{i};{'' if i == 7 else f'P{i}'}" for i in range(1, N_PRODUITS + 1)
    ]
    chemin = tmp_path / "produits.csv"
    chemin.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    with pytest.raises(DonneesInvalides, match=r"libelle manquant pour produit_id \[7\]"):
        init.lire_source(chemin)


def test_csv_libelle_trop_long_refuse(tmp_path):
    """61 caracteres : SQL Server tronquerait ou refuserait. On refuse ici, en
    nommant le produit, plutot que de laisser remonter un code ODBC."""
    lignes = ["produit_id;produit"] + [
        f"{i};{'X' * 61 if i == 3 else f'P{i}'}" for i in range(1, N_PRODUITS + 1)
    ]
    chemin = tmp_path / "produits.csv"
    chemin.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    with pytest.raises(DonneesInvalides, match="61 caracteres"):
        init.lire_source(chemin)


def test_csv_libelle_duplique_refuse(tmp_path):
    lignes = ["produit_id;produit"] + [
        f"{i};{'DOUBLON' if i in (4, 5) else f'P{i}'}" for i in range(1, N_PRODUITS + 1)
    ]
    chemin = tmp_path / "produits.csv"
    chemin.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    with pytest.raises(DonneesInvalides, match="libelle"):
        init.lire_source(chemin)


# ---------------------------------------------------------------------------
# Cas A : table absente
# ---------------------------------------------------------------------------


def test_cas_A_table_absente_creee_et_alimentee(attendu):
    base = BaseRefProduitsMemoire(existe=False)
    rapport = init.initialiser(fabrique_connexion=fabrique(base))

    assert rapport.statut == "creee"
    assert rapport.table_existait is False
    assert base.ddl_executee == 1
    assert rapport.lignes_avant == 0
    assert rapport.lignes_inserees == N_PRODUITS
    assert rapport.lignes_apres == N_PRODUITS
    assert base.contenu_trie() == attendu
    assert rapport.identique_au_csv is True
    assert base.commits == 1, "sans commit, l'INSERT serait annule a la fermeture"


def test_cas_A_controles_post_alimentation():
    base = BaseRefProduitsMemoire(existe=False)
    rapport = init.initialiser(fabrique_connexion=fabrique(base))
    assert rapport.controles == {
        "COUNT(*)": 46,
        "MIN(produit_id)": 1,
        "MAX(produit_id)": 46,
        "COUNT(DISTINCT produit_id)": 46,
        "COUNT(DISTINCT libelle)": 46,
    }


# ---------------------------------------------------------------------------
# Cas B : table presente et vide
# ---------------------------------------------------------------------------


def test_cas_B_table_vide_alimentee(attendu):
    base = BaseRefProduitsMemoire(existe=True, lignes=[])
    rapport = init.initialiser(fabrique_connexion=fabrique(base))

    assert rapport.statut == "alimentee"
    assert rapport.table_existait is True
    assert base.ddl_executee == 0, "la DDL ne doit pas etre rejouee sur une table presente"
    assert base.contenu_trie() == attendu


# ---------------------------------------------------------------------------
# Cas C : table deja identique — le rejeu
# ---------------------------------------------------------------------------


def test_cas_C_seconde_execution_sans_doublon(attendu):
    """Deux executions d'affilee : 46 lignes, pas 92."""
    base = BaseRefProduitsMemoire(existe=False)
    init.initialiser(fabrique_connexion=fabrique(base))
    rapport = init.initialiser(fabrique_connexion=fabrique(base))

    assert rapport.statut == "inchangee"
    assert rapport.lignes_apres == N_PRODUITS
    assert base.contenu_trie() == attendu


def test_cas_C_aucune_ecriture_au_rejeu(attendu):
    """Ne rien ecrire EST le resultat attendu, pas une optimisation."""
    base = BaseRefProduitsMemoire(existe=True, lignes=attendu)
    rapport = init.initialiser(fabrique_connexion=fabrique(base))

    assert rapport.statut == "inchangee"
    assert rapport.lignes_inserees == 0
    assert _ecritures(base) == []
    assert base.commits == 0


def test_cas_C_jamais_de_delete_ni_de_truncate(attendu):
    """Le piege explicitement ecarte : un DELETE + INSERT serait rejouable et
    detruirait justement l'information qui distingue le cas B du cas D."""
    base = BaseRefProduitsMemoire(existe=True, lignes=attendu)
    init.initialiser(fabrique_connexion=fabrique(base))
    for sql in base.sql_emis:
        assert "DELETE" not in sql.upper()
        assert "TRUNCATE" not in sql.upper()
        assert "DROP" not in sql.upper()


# ---------------------------------------------------------------------------
# Cas D : contenu different — le refus
# ---------------------------------------------------------------------------


def test_cas_D_libelle_different_refuse(attendu):
    divergent = list(attendu)
    divergent[32] = (33, "Virement recu RENOMME")
    base = BaseRefProduitsMemoire(existe=True, lignes=divergent)

    with pytest.raises(init.ReferentielDivergent) as erreur:
        init.initialiser(fabrique_connexion=fabrique(base))

    message = str(erreur.value)
    assert "id 33" in message
    assert "Virement recu RENOMME" in message
    assert _ecritures(base) == [], "un refus ne doit RIEN ecrire"
    assert base.contenu_trie() == divergent, "le contenu existant est intact"


def test_cas_D_ligne_manquante_refuse(attendu):
    base = BaseRefProduitsMemoire(existe=True, lignes=attendu[:-1])
    with pytest.raises(init.ReferentielDivergent, match="id 46"):
        init.initialiser(fabrique_connexion=fabrique(base))
    assert _ecritures(base) == []


def test_cas_D_ligne_supplementaire_refuse(attendu):
    base = BaseRefProduitsMemoire(existe=True, lignes=attendu + [(47, "Produit inconnu")])
    with pytest.raises(init.ReferentielDivergent, match="id 47"):
        init.initialiser(fabrique_connexion=fabrique(base))
    assert _ecritures(base) == []


def test_cas_D_difference_de_casse_seule_refuse(attendu):
    """La collation est binaire : 'Extourne' != 'EXTOURNE'. Un refus sensible a
    la casse est exactement ce que la vraie base ferait."""
    divergent = list(attendu)
    divergent[13] = (14, attendu[13][1].upper())
    base = BaseRefProduitsMemoire(existe=True, lignes=divergent)
    with pytest.raises(init.ReferentielDivergent, match="id 14"):
        init.initialiser(fabrique_connexion=fabrique(base))


def test_cas_D_est_une_donnees_invalides(attendu):
    """`ReferentielDivergent` reste attrapable par les appelants qui couvrent
    deja les erreurs de referentiel."""
    base = BaseRefProduitsMemoire(existe=True, lignes=attendu[:10])
    with pytest.raises(DonneesInvalides):
        init.initialiser(fabrique_connexion=fabrique(base))


def test_aucune_option_de_forcage():
    """L'absence de `--forcer` est une decision, pas un oubli : une divergence
    est un arbitrage de referentiel, pas un detail d'execution."""
    assert not hasattr(init, "forcer")
    assert "--forcer" not in init.main.__doc__ if init.main.__doc__ else True
    assert "forcer" not in init.initialiser.__code__.co_varnames


# ---------------------------------------------------------------------------
# Contraintes rejouees par le double
# ---------------------------------------------------------------------------


def test_le_double_refuse_un_id_duplique():
    base = BaseRefProduitsMemoire(existe=True, lignes=[(1, "A")])
    with pytest.raises(ContrainteRefProduitsViolee, match="PK_ref_produits"):
        base.inserer(1, "B")


def test_le_double_refuse_un_libelle_duplique():
    base = BaseRefProduitsMemoire(existe=True, lignes=[(1, "A")])
    with pytest.raises(ContrainteRefProduitsViolee, match="UQ_ref_produits_libelle"):
        base.inserer(2, "A")


def test_le_double_distingue_la_casse():
    """Sous la collation par defaut de la base, 'a' et 'A' seraient confondus.
    Sous Latin1_General_BIN2 — celle de la colonne — ils ne le sont pas."""
    base = BaseRefProduitsMemoire(existe=True, lignes=[(1, "Extourne")])
    base.inserer(2, "EXTOURNE")
    assert len(base.lignes) == 2


# ---------------------------------------------------------------------------
# Mode verification
# ---------------------------------------------------------------------------


def test_verifier_seulement_n_ecrit_rien(attendu):
    base = BaseRefProduitsMemoire(existe=True, lignes=attendu)
    rapport = init.initialiser(fabrique_connexion=fabrique(base), verifier_seulement=True)
    assert rapport.statut == "inchangee"
    assert rapport.identique_au_csv is True
    assert _ecritures(base) == []


def test_verifier_seulement_refuse_une_table_absente():
    base = BaseRefProduitsMemoire(existe=False)
    with pytest.raises(DonneesInvalides, match="absente"):
        init.initialiser(fabrique_connexion=fabrique(base), verifier_seulement=True)
    assert base.ddl_executee == 0


def test_verifier_seulement_refuse_une_table_vide():
    base = BaseRefProduitsMemoire(existe=True, lignes=[])
    with pytest.raises(DonneesInvalides, match="vide"):
        init.initialiser(fabrique_connexion=fabrique(base), verifier_seulement=True)
    assert _ecritures(base) == []


# ---------------------------------------------------------------------------
# Comparaison CSV <-> SQL
# ---------------------------------------------------------------------------


def test_comparer_ne_voit_rien_sur_des_listes_egales(attendu):
    assert init.comparer(attendu, list(attendu)) == []


def test_comparer_nomme_le_produit_fautif(attendu):
    modifie = list(attendu)
    modifie[0] = (1, "autre chose")
    ecarts = init.comparer(attendu, modifie)
    assert len(ecarts) == 1
    assert "id 1" in ecarts[0]
    assert "autre chose" in ecarts[0]


# ---------------------------------------------------------------------------
# Base reelle — non destructif
# ---------------------------------------------------------------------------


def _base_joignable() -> bool:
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


@sql_reel
def test_base_reelle_deja_conforme():
    """Sur la base de dev, la table est deja alimentee : le mecanisme doit
    conclure 'inchangee' et ne rien ecrire. C'est le cas C sur du vrai T-SQL,
    ce qu'aucun double ne peut prouver."""
    rapport = init.initialiser(verifier_seulement=True)
    assert rapport.statut == "inchangee"
    assert rapport.lignes_apres == N_PRODUITS
    assert rapport.identique_au_csv is True
    assert rapport.controles["COUNT(*)"] == N_PRODUITS
    assert rapport.controles["MIN(produit_id)"] == 1
    assert rapport.controles["MAX(produit_id)"] == N_PRODUITS


@sql_reel
def test_base_reelle_tables_de_production_intactes():
    """Le mecanisme n'ouvre aucune des trois tables de monitoring."""
    from database.connexion import connexion

    tables = (
        "dbo.monitoring_activite_produits",
        "dbo.monitoring_predictions",
        "dbo.monitoring_profils_produits",
        "dbo.raw_transactions",
    )

    def cardinalites() -> dict[str, int]:
        with connexion() as conn:
            curseur = conn.cursor()
            return {
                table: curseur.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in tables
            }

    avant = cardinalites()
    init.initialiser(verifier_seulement=True)
    assert cardinalites() == avant


# ---------------------------------------------------------------------------
# Non-regression du lecteur de production
# ---------------------------------------------------------------------------


def test_le_lecteur_de_production_est_inchange(attendu):
    """L'etape ne touche pas `charger_referentiel_produits()` : elle lui donne
    seulement de quoi exister sur une base neuve."""
    table = charger_referentiel_produits()
    obtenu = [
        (int(i), str(libelle))
        for i, libelle in zip(table[COLONNE_ID], table[COLONNE_PRODUIT])
    ]
    assert obtenu == attendu
