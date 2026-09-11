"""Interface d'AGREGATION DE MASSE sans etat : `executer_masse` (etape 2).

Ce qui est demontre ici
-----------------------
Le CALCUL de l'agregation est deja demontre par `test_batch_agregation_p8_2.py`
et le DECOUPAGE par `test_agreger_historique_p10.py` ; ni l'un ni l'autre n'est
rejoue. Ce qui est propre a cette etape tient en cinq points :

1. la CONVENTION `[date_debut, date_fin[`, bornes a minuit, verifiee sur les
   trois instants qui la definissent (date_debut, juste avant date_fin,
   date_fin) ;
2. le REFUS explicite des parametres invalides, AVANT toute lecture ;
3. l'ABSENCE d'etat : aucun watermark lu ou ecrit, aucun `_row_id`, aucun
   appel a `lire_retardataires` ;
4. l'IDEMPOTENCE, qui vient de la valeur absolue et de la cle unique ;
5. les LIMITES assumees : periode vide sans ecriture, cle disparue conservee.

Tout s'execute en memoire avec les doubles de P8-2 (`SourceMemoire`,
`EcrivainMemoire`). Aucune instance SQL Server n'est requise, et aucune
ecriture SQL de production n'a lieu.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.agregation_masse import (
    PlageInvalide,
    executer_masse,
    source_masse,
)
from src.data.batch_agregation import AgregateurBatch, Batch
from src.data.monitoring_memoire import EcrivainMemoire
from src.data.source_transactions import SourceMemoire

# Memes libelles representatifs que P8-2, espaces finaux d'origine compris.
P_15MIN = "versement propre "  # lgbm_15min, 96 creneaux
P_HEURE = "resiliation"  # lgbm_heure, 24 creneaux
P_JOUR = "Retour Cash Express"  # Classe 2, une ligne par jour

DEBUT = pd.Timestamp("2026-05-01")
FIN = pd.Timestamp("2026-05-07")  # EXCLUE : couvre du 1er au 6 mai inclus


def transactions(paires: list[tuple[str, str]]) -> pd.DataFrame:
    """Lot ``[(instant, libelle), ...]``, SANS `_row_id` : le chemin de masse
    n'en a pas besoin, et ne pas en fabriquer le prouve."""
    return pd.DataFrame(
        {
            "MN_date_op": pd.to_datetime([i for i, _ in paires]),
            "Libelle_service_B3G": [libelle for _, libelle in paires],
        }
    )


def monter(paires: list[tuple[str, str]]):
    """Source memoire sans `_row_id` + ecrivain memoire + agregateur reel."""
    source = SourceMemoire(transactions(paires))
    assert source.porte_row_id is False
    return source, EcrivainMemoire(), AgregateurBatch()


def lancer(paires, debut=DEBUT, fin=FIN, **kwargs):
    source, ecrivain, agregateur = monter(paires)
    rapport = executer_masse(
        debut, fin, source=source, agregateur=agregateur, ecrivain=ecrivain, **kwargs
    )
    return rapport, ecrivain


def comptages(ecrivain: EcrivainMemoire) -> dict:
    """``(niveau, produit, date_plage, plage) -> nb_transactions`` ecrit."""
    table = ecrivain.table
    if table.empty:
        return {}
    return {
        (
            ligne["niveau_agregation"],
            int(ligne["produit_id"]),
            pd.Timestamp(ligne["date_plage"]).date(),
            ligne["plage_horaire_id"],
        ): int(ligne["nb_transactions"])
        for _, ligne in table.iterrows()
    }


# ---------------------------------------------------------------------------
# 1. Parametres : refuses AVANT toute lecture
# ---------------------------------------------------------------------------


class _SourceInterdite:
    """Source qui hurle si on la lit. Prouve « aucune lecture SQL »."""

    porte_row_id = False

    def lire(self, *a, **k):  # pragma: no cover - doit ne jamais etre appele
        raise AssertionError("une lecture a eu lieu malgre des parametres invalides")

    def lire_retardataires(self, *a, **k):  # pragma: no cover
        raise AssertionError("lire_retardataires appele par le chemin de masse")

    def instant_max(self):  # pragma: no cover
        raise AssertionError("instant_max appele")


@pytest.mark.parametrize(
    "debut, fin, tranche",
    [
        (FIN, DEBUT, 7),  # date_debut > date_fin
        (DEBUT, DEBUT, 7),  # date_debut == date_fin : plage vide
        (pd.Timestamp("2026-05-01 00:15"), FIN, 7),  # debut non minuit
        (DEBUT, pd.Timestamp("2026-05-07 09:30"), 7),  # fin non minuit
        (DEBUT, pd.Timestamp("2026-05-06 23:59:59"), 7),  # fin presque minuit
        (DEBUT, FIN, 0),  # tranche_jours < 1
        (DEBUT, FIN, -3),
    ],
)
def test_01_parametres_invalides_refuses_sans_aucune_lecture(debut, fin, tranche):
    with pytest.raises(PlageInvalide):
        executer_masse(
            debut,
            fin,
            tranche_jours=tranche,
            source=_SourceInterdite(),
            agregateur=AgregateurBatch(),
            ecrivain=EcrivainMemoire(),
        )


def test_01b_une_periode_normale_est_acceptee():
    rapport, _ = lancer([("2026-05-03 10:00", P_15MIN)])
    assert rapport.transactions_lues == 1


def test_01c_les_dates_ne_sont_jamais_arrondies_en_silence():
    """Le message doit DIRE minuit, pas laisser croire a un arrondi."""
    with pytest.raises(PlageInvalide, match="minuit"):
        executer_masse(
            pd.Timestamp("2026-05-01 08:00"), FIN, source=_SourceInterdite()
        )


def test_01d_une_journee_unique_est_une_plage_valide():
    """[J, J+1[ = la seule journee J."""
    rapport, ecrivain = lancer(
        [("2026-05-01 10:00", P_15MIN), ("2026-05-02 10:00", P_15MIN)],
        fin=pd.Timestamp("2026-05-02"),
    )
    assert rapport.transactions_lues == 1
    assert {d for _, _, d, _ in comptages(ecrivain)} == {pd.Timestamp(DEBUT).date()}


# ---------------------------------------------------------------------------
# 2. Bornes : [date_debut, date_fin[
# ---------------------------------------------------------------------------


def test_02_les_trois_instants_qui_definissent_la_convention():
    paires = [
        ("2026-05-01 00:00:00", P_15MIN),  # date_debut PILE -> INCLUSE
        ("2026-05-06 23:59:59", P_15MIN),  # juste avant date_fin -> INCLUSE
        ("2026-05-07 00:00:00", P_15MIN),  # date_fin PILE -> EXCLUE
    ]
    rapport, ecrivain = lancer(paires)
    assert rapport.transactions_lues == 2
    jours = {d for _, _, d, _ in comptages(ecrivain)}
    assert jours == {pd.Timestamp("2026-05-01").date(), pd.Timestamp("2026-05-06").date()}


def test_02b_avant_date_debut_est_exclu():
    rapport, _ = lancer([("2026-04-30 23:59:59", P_15MIN)])
    assert rapport.transactions_lues == 0


def test_02c_deux_periodes_contigues_ne_comptent_rien_deux_fois():
    """La fin EXCLUE est ce qui permet d'enchainer sans double comptage."""
    paires = [
        ("2026-05-06 23:59:59", P_15MIN),
        ("2026-05-07 00:00:00", P_15MIN),
        ("2026-05-07 00:00:01", P_15MIN),
    ]
    source, ecrivain, agregateur = monter(paires)
    kw = dict(source=source, agregateur=agregateur, ecrivain=ecrivain)
    premier = executer_masse(DEBUT, FIN, **kw)
    second = executer_masse(FIN, pd.Timestamp("2026-05-14"), **kw)
    assert premier.transactions_lues == 1
    assert second.transactions_lues == 2
    assert sum(comptages(ecrivain).values()) == 3


# ---------------------------------------------------------------------------
# 3. Stateless : ni watermark, ni _row_id, ni retardataires
# ---------------------------------------------------------------------------


class _SourceEspionne(SourceMemoire):
    """`SourceMemoire` qui note ses appels et interdit les retardataires."""

    def __init__(self, table):
        super().__init__(table)
        self.appels_lire = []

    def lire(self, borne_basse, borne_haute, row_id_min=0):
        self.appels_lire.append((borne_basse, borne_haute, row_id_min))
        return super().lire(borne_basse, borne_haute, row_id_min)

    def lire_retardataires(self, *a, **k):  # pragma: no cover
        raise AssertionError("le chemin de masse a appele lire_retardataires")


class _EcrivainEspionne(EcrivainMemoire):
    """`EcrivainMemoire` dont tout acces au watermark est une erreur."""

    def lire_etat(self, *a, **k):  # pragma: no cover
        raise AssertionError("le chemin de masse a LU un watermark")

    def ecrire_etat(self, *a, **k):  # pragma: no cover
        raise AssertionError("le chemin de masse a ECRIT un watermark")


def test_03_aucun_watermark_aucun_retardataire():
    source = _SourceEspionne(
        transactions([("2026-05-03 10:00", P_15MIN), ("2026-05-04 11:00", P_HEURE)])
    )
    ecrivain = _EcrivainEspionne()
    rapport = executer_masse(
        DEBUT, FIN, source=source, agregateur=AgregateurBatch(), ecrivain=ecrivain
    )
    assert rapport.transactions_lues == 2
    # Le watermark technique n'est meme pas transmis a la source.
    assert [row_id_min for _, _, row_id_min in source.appels_lire] == [0]


def test_03b_la_source_par_defaut_du_chemin_de_masse_ignore_row_id():
    source = source_masse(table="dbo.raw_transactions")
    assert source.porte_row_id is False


def test_03c_le_sql_de_masse_ne_contient_aucun_row_id():
    """Garantie structurelle : le SELECT emis ne peut pas nommer `_row_id`."""
    from contextlib import contextmanager

    journal: list[str] = []

    class _Curseur:
        description = [("MN_date_op",), ("Libelle_service_B3G",)]

        def execute(self, sql, params=()):
            journal.append(sql)
            return self

        def fetchall(self):
            return []

        def fetchone(self):
            return (None,)

    class _Conn:
        def cursor(self):
            return _Curseur()

    @contextmanager
    def fabrique(*a, **k):
        yield _Conn()

    from src.data.source_transactions import SourceSql

    source = SourceSql(fabrique, inclure_row_id=False)
    executer_masse(
        DEBUT, FIN, source=source, agregateur=AgregateurBatch(), ecrivain=EcrivainMemoire()
    )
    assert journal
    for sql in journal:
        assert "_row_id" not in sql
        assert "MN_date_op" in sql


def test_03d_aucun_etat_ne_survit_entre_deux_appels():
    """Rejouer la MEME periode relit tout : rien n'a ete 'consomme'."""
    source, ecrivain, agregateur = monter([("2026-05-03 10:00", P_15MIN)])
    kw = dict(source=source, agregateur=agregateur, ecrivain=ecrivain)
    assert executer_masse(DEBUT, FIN, **kw).transactions_lues == 1
    assert executer_masse(DEBUT, FIN, **kw).transactions_lues == 1


# ---------------------------------------------------------------------------
# 4. Agregation : les trois mailles, et la periode vide
# ---------------------------------------------------------------------------


def test_04_les_trois_mailles_sont_agregees():
    paires = [
        ("2026-05-03 10:05", P_15MIN),
        ("2026-05-03 10:07", P_15MIN),  # meme creneau de 15 min
        ("2026-05-03 10:40", P_15MIN),  # creneau different
        ("2026-05-03 14:10", P_HEURE),
        ("2026-05-03 14:50", P_HEURE),  # meme heure
        ("2026-05-03 09:00", P_JOUR),
        ("2026-05-03 21:00", P_JOUR),  # meme jour
    ]
    _, ecrivain = lancer(paires)
    ecrits = comptages(ecrivain)
    niveaux = {}
    for (niveau, _, _, _), nombre in ecrits.items():
        niveaux.setdefault(niveau, []).append(nombre)
    assert sorted(niveaux["15min"]) == [1, 2]
    assert niveaux["heure"] == [2]
    assert niveaux["jour"] == [2]
    assert sum(ecrits.values()) == len(paires)


def test_04b_periode_vide_aucun_agregat_aucune_ecriture():
    """Limite assumee : rien n'est ecrit, pas meme une ligne a zero."""
    rapport, ecrivain = lancer([("2026-04-01 10:00", P_15MIN)])
    assert rapport.transactions_lues == 0
    assert rapport.lignes_agregees == 0
    assert rapport.inserees == rapport.mises_a_jour == 0
    assert ecrivain.table.empty


# ---------------------------------------------------------------------------
# 5. Idempotence : valeur absolue + cle unique, jamais un watermark
# ---------------------------------------------------------------------------


PAIRES_REF = [
    ("2026-05-01 10:05", P_15MIN),
    ("2026-05-03 10:05", P_15MIN),
    ("2026-05-03 10:07", P_15MIN),
    ("2026-05-04 14:10", P_HEURE),
    ("2026-05-06 09:00", P_JOUR),
]


def test_05_la_meme_periode_deux_fois_ne_double_rien():
    source, ecrivain, agregateur = monter(PAIRES_REF)
    kw = dict(source=source, agregateur=agregateur, ecrivain=ecrivain)
    executer_masse(DEBUT, FIN, **kw)
    apres_un = comptages(ecrivain)
    second = executer_masse(DEBUT, FIN, **kw)
    assert comptages(ecrivain) == apres_un
    # La seconde passe n'INSERE rien : elle reecrit a l'identique.
    assert second.inserees == 0
    assert sum(apres_un.values()) == len(PAIRES_REF)


def test_05b_deux_periodes_qui_se_chevauchent():
    source, ecrivain, agregateur = monter(PAIRES_REF)
    kw = dict(source=source, agregateur=agregateur, ecrivain=ecrivain)
    executer_masse(DEBUT, pd.Timestamp("2026-05-05"), **kw)
    executer_masse(pd.Timestamp("2026-05-03"), FIN, **kw)  # recouvre 3 jours

    _, temoin, _ = monter(PAIRES_REF)
    source_t, _, agregateur_t = monter(PAIRES_REF)
    executer_masse(
        DEBUT, FIN, source=source_t, agregateur=agregateur_t, ecrivain=temoin
    )
    assert comptages(ecrivain) == comptages(temoin)


@pytest.mark.parametrize("tranche_jours", [1, 2, 3, 6, 7, 60])
def test_05c_le_decoupage_est_purement_technique(tranche_jours):
    """L'etat final ne depend pas de la taille des tranches."""
    source, ecrivain, agregateur = monter(PAIRES_REF)
    executer_masse(
        DEBUT,
        FIN,
        tranche_jours=tranche_jours,
        source=source,
        agregateur=agregateur,
        ecrivain=ecrivain,
    )
    source_t, temoin, agregateur_t = monter(PAIRES_REF)
    executer_masse(
        DEBUT, FIN, tranche_jours=7, source=source_t, agregateur=agregateur_t,
        ecrivain=temoin,
    )
    assert comptages(ecrivain) == comptages(temoin)


def test_05d_dry_run_lit_agrege_et_n_ecrit_rien():
    source, ecrivain, agregateur = monter(PAIRES_REF)
    rapport = executer_masse(
        DEBUT, FIN, dry_run=True, source=source, agregateur=agregateur,
        ecrivain=ecrivain,
    )
    assert rapport.transactions_lues == len(PAIRES_REF)
    assert rapport.lignes_agregees > 0  # le calcul a bien eu lieu
    assert ecrivain.table.empty  # mais rien n'a ete ecrit


# ---------------------------------------------------------------------------
# 6. Correction des donnees
# ---------------------------------------------------------------------------


def test_06_une_transaction_modifiee_met_a_jour_la_valeur_absolue():
    initial = [("2026-05-03 10:05", P_15MIN), ("2026-05-03 10:07", P_15MIN)]
    source, ecrivain, agregateur = monter(initial)
    executer_masse(DEBUT, FIN, source=source, agregateur=agregateur, ecrivain=ecrivain)
    cle = next(iter(comptages(ecrivain)))
    assert comptages(ecrivain)[cle] == 2

    # La source corrige : une des deux transactions disparait.
    corrigee = SourceMemoire(transactions([("2026-05-03 10:05", P_15MIN)]))
    rapport = executer_masse(
        DEBUT, FIN, source=corrigee, agregateur=agregateur, ecrivain=ecrivain
    )
    assert rapport.mises_a_jour >= 1
    assert comptages(ecrivain)[cle] == 1  # valeur ABSOLUE, pas un cumul


def test_06b_une_cle_totalement_disparue_conserve_son_ancienne_valeur():
    """LIMITE CONNUE, volontairement laissee en l'etat a cette etape.

    Le `MERGE` ecrit les cles PRESENTES dans l'agregat ; il ne supprime pas
    celles qui n'y sont plus. Ce test ne valide pas un comportement souhaite :
    il FIGE le comportement reel pour qu'un futur changement soit un choix
    delibere et non un effet de bord.
    """
    source, ecrivain, agregateur = monter([("2026-05-03 10:05", P_15MIN)])
    executer_masse(DEBUT, FIN, source=source, agregateur=agregateur, ecrivain=ecrivain)
    avant = comptages(ecrivain)
    assert sum(avant.values()) == 1

    # Toutes les transactions de la periode ont disparu de la source.
    vide = SourceMemoire(transactions([("2026-04-01 10:00", P_15MIN)]))
    executer_masse(DEBUT, FIN, source=vide, agregateur=agregateur, ecrivain=ecrivain)
    assert comptages(ecrivain) == avant  # l'ancienne valeur SURVIT


# ---------------------------------------------------------------------------
# 7. Non-regression : l'ancien Batch est intact et independant
# ---------------------------------------------------------------------------


def test_07_l_ancien_batch_fonctionne_toujours_avec_son_watermark():
    tx = pd.DataFrame(
        {
            "_row_id": [1, 2],
            "MN_date_op": pd.to_datetime(["2026-05-03 10:05", "2026-05-03 10:07"]),
            "Libelle_service_B3G": [P_15MIN, P_15MIN],
        }
    )
    source = SourceMemoire(tx)
    ecrivain = EcrivainMemoire()
    borne = pd.Timestamp("2026-05-03 23:59:59")
    rapport = Batch(source, AgregateurBatch(), ecrivain, flux="ancien").executer(borne)
    assert rapport.transactions_lues == 2
    assert rapport.watermark_row_id == 2
    assert ecrivain.lire_etat("ancien") == (borne, 2)


def test_07b_le_chemin_de_masse_ne_perturbe_pas_le_watermark_de_l_ancien():
    """Les deux chemins ecrivent le meme monitoring sans se marcher dessus."""
    tx = pd.DataFrame(
        {
            "_row_id": [1],
            "MN_date_op": pd.to_datetime(["2026-05-03 10:05"]),
            "Libelle_service_B3G": [P_15MIN],
        }
    )
    ecrivain = EcrivainMemoire()
    agregateur = AgregateurBatch()
    borne = pd.Timestamp("2026-05-03 23:59:59")
    Batch(SourceMemoire(tx), agregateur, ecrivain, flux="ancien").executer(borne)
    etat_avant = ecrivain.lire_etat("ancien")

    executer_masse(
        DEBUT,
        FIN,
        source=SourceMemoire(transactions([("2026-05-03 10:05", P_15MIN)])),
        agregateur=agregateur,
        ecrivain=ecrivain,
    )
    assert ecrivain.lire_etat("ancien") == etat_avant  # watermark INTACT
    assert sum(comptages(ecrivain).values()) == 1  # et aucun doublon
