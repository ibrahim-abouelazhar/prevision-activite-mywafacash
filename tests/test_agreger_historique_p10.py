"""Tests du backfill historique (etape P10).

Ce que ces tests demontrent
---------------------------
Le CALCUL de l'agregation est deja demontre par `test_batch_agregation_p8_2.py`
(25 tests) et n'est pas rejoue ici : ce script ne le reimplemente pas, il
l'appelle. Ce qui est propre a P10, et donc teste ici, tient en trois points :

1. le DECOUPAGE — qu'il ne perde ni ne duplique aucune transaction, et qu'aucune
   periode ne soit coupee par une frontiere ;
2. les INTERDITS — watermark, `monitoring_predictions` et `DELETE` ;
3. le DRY-RUN — qu'il detecte, sans ecrire.

Tout s'execute EN MEMOIRE, avec les doubles deja utilises par P8-2
(`SourceMemoire`, `EcrivainMemoire`). Aucune instance SQL Server n'est requise,
et les 8,88 M transactions reelles ne sont jamais lues.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from scripts.agreger_historique import (
    EPSILON,
    PlageInvalide,
    Tranche,
    agreger_historique,
    analyser_arguments,
    decouper_en_tranches,
    traiter_tranche,
)
from src.data.batch_agregation import AgregateurBatch, BatchInvalide
from src.data.monitoring_memoire import EcrivainMemoire
from src.data.source_transactions import SourceMemoire

# Memes libelles representatifs que P8-2, espaces finaux d'origine compris.
P_15MIN = "versement propre "  # lgbm_15min, 96 creneaux
P_HEURE = "resiliation"  # lgbm_heure, 24 creneaux
P_JOUR = "Retour Cash Express"  # Classe 2, une ligne par jour

#: Le CHEMIN DE MASSE tient en deux fichiers depuis l'etape 2 : le moteur
#: partage et la CLI qui l'appelle. Les gardes structurelles ci-dessous portent
#: sur les DEUX -- deplacer du code d'un fichier a l'autre ne doit jamais
#: pouvoir faire sortir une interdiction du champ du controle.
MODULES = [
    Path(__file__).resolve().parents[1] / "src" / "data" / "agregation_masse.py",
    Path(__file__).resolve().parents[1] / "scripts" / "agreger_historique.py",
]
MODULE = MODULES[-1]


def transactions(paires: list[tuple[str, str]], depart: int = 1) -> pd.DataFrame:
    """Fabrique un lot ``[(instant, libelle), ...]``. Identique a P8-2."""
    return pd.DataFrame(
        {
            "_row_id": range(depart, depart + len(paires)),
            "MN_date_op": pd.to_datetime([i for i, _ in paires]),
            "Libelle_service_B3G": [libelle for _, libelle in paires],
        }
    )


def monter(tx: pd.DataFrame):
    """Source memoire + ecrivain memoire + agregateur reel."""
    return SourceMemoire(tx), EcrivainMemoire(), AgregateurBatch()


# --------------------------------------------------------------------------
# 1. Validation des arguments
# --------------------------------------------------------------------------


def test_01_fin_anterieure_au_debut_refusee():
    with pytest.raises(PlageInvalide, match="anterieure"):
        decouper_en_tranches("2025-05-12", "2025-05-06", 7)


def test_01b_tranche_jours_doit_etre_positive():
    for valeur in (0, -1):
        with pytest.raises(PlageInvalide, match="tranche-jours"):
            decouper_en_tranches("2025-05-06", "2025-05-12", valeur)


def test_01c_meme_jour_est_une_plage_valide():
    """`--debut == --fin` n'est pas une plage vide : c'est une journee."""
    tranches = decouper_en_tranches("2025-05-06", "2025-05-06", 7)
    assert len(tranches) == 1
    assert tranches[0].nb_jours == 1


def test_01d_cli_refuse_une_date_mal_formee():
    with pytest.raises(SystemExit):
        analyser_arguments(["--debut", "pas-une-date", "--fin", "2025-05-12"])


def test_01e_cli_lit_les_quatre_arguments():
    args = analyser_arguments(
        ["--debut", "2025-05-06", "--fin", "2026-05-04", "--tranche-jours", "14",
         "--dry-run"]
    )
    assert args.debut == pd.Timestamp("2025-05-06")
    assert args.fin == pd.Timestamp("2026-05-04")
    assert args.tranche_jours == 14
    assert args.dry_run is True


def test_01f_dry_run_est_desactive_par_defaut():
    """Le defaut ECRIT : le dry-run se demande, il ne se subit pas."""
    args = analyser_arguments(["--debut", "2025-05-06", "--fin", "2025-05-12"])
    assert args.dry_run is False
    assert args.tranche_jours == 7


# --------------------------------------------------------------------------
# 2. Decoupage
# --------------------------------------------------------------------------


def test_02_decoupage_exact():
    """14 jours en tranches de 7 : deux tranches pleines, contigues."""
    tranches = decouper_en_tranches("2025-05-06", "2025-05-19", 7)

    assert [(t.premier_jour.date(), t.dernier_jour.date()) for t in tranches] == [
        (dt.date(2025, 5, 6), dt.date(2025, 5, 12)),
        (dt.date(2025, 5, 13), dt.date(2025, 5, 19)),
    ]
    assert [t.numero for t in tranches] == [1, 2]


def test_02b_derniere_tranche_incomplete_ne_deborde_pas():
    """10 jours en tranches de 7 : la seconde s'arrete a `fin`, pas au-dela."""
    tranches = decouper_en_tranches("2025-05-06", "2025-05-15", 7)

    assert len(tranches) == 2
    assert tranches[1].dernier_jour == pd.Timestamp("2025-05-15")
    assert tranches[1].nb_jours == 3


def test_02c_la_plage_est_couverte_exactement():
    """Aucun jour en trop, aucun jour manquant, sur une plage d'un an."""
    debut, fin = pd.Timestamp("2025-05-06"), pd.Timestamp("2026-05-04")
    tranches = decouper_en_tranches(debut, fin, 7)

    couverts = []
    for t in tranches:
        couverts += list(pd.date_range(t.premier_jour, t.dernier_jour, freq="D"))

    attendus = list(pd.date_range(debut, fin, freq="D"))
    assert couverts == attendus
    assert len(couverts) == len(set(couverts))  # aucun doublon


def test_02d_les_frontieres_tombent_a_minuit():
    """L'alignement sur le jour est ce qui empeche de couper une periode."""
    for t in decouper_en_tranches("2025-05-06", "2025-06-30", 5):
        assert t.premier_jour == t.premier_jour.normalize()
        assert t.borne_basse == t.premier_jour - EPSILON
        assert t.borne_haute == t.dernier_jour + pd.Timedelta(days=1) - EPSILON


# --------------------------------------------------------------------------
# 3. Frontieres : ni perte, ni chevauchement
# --------------------------------------------------------------------------


def test_03_les_bornes_se_chainent_sans_trou_ni_recouvrement():
    """La borne haute d'une tranche EST la borne basse de la suivante.

    Comme la haute est incluse et la basse exclue, l'union est une partition.
    """
    tranches = decouper_en_tranches("2025-05-06", "2025-06-15", 7)
    for precedente, suivante in zip(tranches, tranches[1:], strict=False):
        assert precedente.borne_haute == suivante.borne_basse


def test_03b_minuit_pile_appartient_a_une_seule_tranche():
    """Le cas limite reel : une transaction a 00:00:00.000 d'un jour frontiere.

    Elle doit etre comptee une fois — dans la tranche qui COMMENCE ce jour-la.
    """
    tx = transactions(
        [
            ("2025-05-12 23:59:59", P_15MIN),  # dernier instant de la tranche 1
            ("2025-05-13 00:00:00", P_15MIN),  # premier instant de la tranche 2
        ]
    )
    source, ecrivain, agregateur = monter(tx)
    tranches = decouper_en_tranches("2025-05-06", "2025-05-19", 7)

    lues = [
        traiter_tranche(t, source, agregateur, ecrivain).transactions_lues
        for t in tranches
    ]
    assert lues == [1, 1]

    table = ecrivain.snapshot()
    quinze = table[table["niveau_agregation"] == "15min"]
    assert int(quinze["nb_transactions"].sum()) == 2
    # Deux jours differents, donc deux lignes : aucune n'a ecrase l'autre.
    assert sorted(pd.to_datetime(quinze["date_plage"]).dt.date.unique()) == [
        dt.date(2025, 5, 12),
        dt.date(2025, 5, 13),
    ]


def test_03c_aucune_transaction_perdue_sur_plusieurs_tranches():
    """Conservation globale : autant de transactions agregees que lues."""
    instants = pd.date_range("2025-05-06 00:00", "2025-05-25 23:45", freq="37min")
    tx = transactions([(str(i), P_15MIN) for i in instants])
    source, ecrivain, agregateur = monter(tx)

    rapport = agreger_historique(
        "2025-05-06", "2025-05-25", 7,
        source=source, agregateur=agregateur, ecrivain=ecrivain,
    )

    assert rapport.transactions_lues == len(tx)
    assert rapport.transactions_agregees == len(tx)
    assert int(ecrivain.snapshot()["nb_transactions"].sum()) == len(tx)


def test_03d_une_periode_a_cheval_serait_detectee():
    """Le garde-fou de confinement, mis a l'epreuve directement.

    On fabrique volontairement une tranche dont les bornes ne couvrent pas les
    journees annoncees : l'agregat contient alors une `date_plage` etrangere, et
    le controle doit lever plutot que d'ecraser un comptage.
    """
    tx = transactions([("2025-05-14 10:00", P_15MIN)])
    source, ecrivain, agregateur = monter(tx)
    # Tranche qui annonce le 06 -> 12 mais dont la lecture ira jusqu'au 14.
    tranche = Tranche(
        numero=1,
        premier_jour=pd.Timestamp("2025-05-06"),
        dernier_jour=pd.Timestamp("2025-05-12"),
    )
    tranche_menteuse = type(
        "TrancheMenteuse",
        (Tranche,),
        {"borne_haute": property(lambda self: pd.Timestamp("2025-05-15"))},
    )(numero=1, premier_jour=tranche.premier_jour, dernier_jour=tranche.dernier_jour)

    with pytest.raises(BatchInvalide, match="hors des journees"):
        traiter_tranche(tranche_menteuse, source, agregateur, ecrivain)

    assert ecrivain.snapshot().empty


# --------------------------------------------------------------------------
# 4. Le moteur existant est bien celui qui est appele
# --------------------------------------------------------------------------


def test_04_appelle_l_agregateur_existant(monkeypatch):
    """`AgregateurBatch.agreger` est appele, une fois par tranche non vide."""
    appels = []
    original = AgregateurBatch.agreger

    def espion(self, transactions_):
        appels.append(len(transactions_))
        return original(self, transactions_)

    monkeypatch.setattr(AgregateurBatch, "agreger", espion)

    tx = transactions([("2025-05-06 10:00", P_15MIN), ("2025-05-14 10:00", P_15MIN)])
    source, ecrivain, agregateur = monter(tx)
    agreger_historique(
        "2025-05-06", "2025-05-19", 7,
        source=source, agregateur=agregateur, ecrivain=ecrivain,
    )

    assert appels == [1, 1]


def test_04b_les_trois_mailles_sont_produites():
    """Le script ne choisit aucune maille : elle vient du registre, via P8-2."""
    tx = transactions(
        [
            ("2025-05-06 10:07", P_15MIN),
            ("2025-05-06 10:40", P_HEURE),
            ("2025-05-06 18:00", P_JOUR),
        ]
    )
    source, ecrivain, agregateur = monter(tx)
    rapport = agreger_historique(
        "2025-05-06", "2025-05-12", 7,
        source=source, agregateur=agregateur, ecrivain=ecrivain,
    )

    assert set(rapport.tranches[0].niveaux) == {"15min", "heure", "jour"}
    assert set(ecrivain.snapshot()["niveau_agregation"]) == {"15min", "heure", "jour"}


# --------------------------------------------------------------------------
# 5. Dry-run
# --------------------------------------------------------------------------


def test_05_dry_run_n_ecrit_rien():
    tx = transactions([(f"2025-05-0{j} 10:00", P_15MIN) for j in range(6, 10)])
    source, ecrivain, agregateur = monter(tx)

    rapport = agreger_historique(
        "2025-05-06", "2025-05-12", 7,
        dry_run=True, source=source, agregateur=agregateur, ecrivain=ecrivain,
    )

    assert ecrivain.snapshot().empty
    assert rapport.ecrit is False
    assert rapport.inserees == rapport.mises_a_jour == rapport.inchangees == 0
    # Le calcul a bien eu lieu : c'est ce qui donne au dry-run son utilite.
    assert rapport.transactions_lues == 4
    assert rapport.lignes_agregees > 0


def test_05b_dry_run_ignore_l_ecrivain_fourni():
    """Meme un ecrivain explicitement passe est neutralise par `dry_run`.

    L'absence d'ecriture ne repose pas sur la discipline de l'appelant.
    """
    tx = transactions([("2025-05-06 10:00", P_15MIN)])
    source, ecrivain, agregateur = monter(tx)

    agreger_historique(
        "2025-05-06", "2025-05-12", 7,
        dry_run=True, source=source, agregateur=agregateur, ecrivain=ecrivain,
    )
    assert ecrivain.snapshot().empty


# --------------------------------------------------------------------------
# 6-7. Les interdits : watermark, predictions, DELETE
# --------------------------------------------------------------------------


def test_06_le_watermark_n_est_ni_lu_ni_ecrit():
    """Aucun etat de flux ne bouge : ni cree, ni avance, ni recule."""
    tx = transactions([("2025-05-06 10:00", P_15MIN)])
    source, ecrivain, agregateur = monter(tx)
    ecrivain.ecrire_etat("flux_temoin", pd.Timestamp("2026-05-04 09:10"), 42, 0)
    avant = dict(ecrivain._etats)

    agreger_historique(
        "2025-05-06", "2025-05-12", 7,
        source=source, agregateur=agregateur, ecrivain=ecrivain,
    )

    assert ecrivain._etats == avant
    assert ecrivain.lire_etat("flux_temoin") == (pd.Timestamp("2026-05-04 09:10"), 42)


#
# Ces trois tests lisent l'AST, et non le texte brut. La difference est de
# fond : les mots « DELETE », « batch_agregation_etat » ou
# « monitoring_predictions » APPARAISSENT legitimement dans la docstring et
# dans les messages du script, qui promettent justement de ne pas y toucher.
# Une recherche textuelle confondrait la promesse et l'infraction. L'AST, lui,
# distingue un identifiant appele d'un mot ecrit dans une phrase.


def _arbres():
    """Les AST de TOUT le chemin de masse, moteur et CLI."""
    import ast

    return [ast.parse(m.read_text(encoding="utf-8")) for m in MODULES]


def _identifiants() -> set[str]:
    """Tous les noms et attributs REELLEMENT manipules par le code."""
    import ast

    noms = set()
    for arbre in _arbres():
        for noeud in ast.walk(arbre):
            if isinstance(noeud, ast.Name):
                noms.add(noeud.id)
            elif isinstance(noeud, ast.Attribute):
                noms.add(noeud.attr)
            elif isinstance(noeud, ast.alias):
                noms.add(noeud.name.split(".")[-1])
                if noeud.asname:
                    noms.add(noeud.asname)
    return noms


def _chaines_hors_docstring() -> list[str]:
    """Litteraux de chaine du module, docstrings exclues.

    Une docstring EST de la documentation ; l'y chercher du SQL n'aurait aucun
    sens. Ce qui compte est qu'aucune chaine EXECUTEE ne porte de SQL.
    """
    import ast

    chaines = []
    for arbre in _arbres():
        chaines.extend(_chaines_de(arbre))
    return chaines


def _chaines_de(arbre) -> list[str]:
    import ast

    docstrings = set()
    for noeud in ast.walk(arbre):
        if isinstance(
            noeud, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            corps = getattr(noeud, "body", [])
            if (
                corps
                and isinstance(corps[0], ast.Expr)
                and isinstance(corps[0].value, ast.Constant)
                and isinstance(corps[0].value.value, str)
            ):
                docstrings.add(id(corps[0].value))
    return [
        n.value
        for n in ast.walk(arbre)
        if isinstance(n, ast.Constant)
        and isinstance(n.value, str)
        and id(n) not in docstrings
    ]


def test_06b_le_module_n_orchestre_pas_et_ne_touche_aucun_etat():
    """Le contournement de l'orchestration est structurel, pas documentaire."""
    noms = _identifiants()
    # `Batch` n'est ni importe ni instancie : seules les trois briques le sont.
    assert "Batch" not in noms
    assert "executer" not in noms
    # Les deux seuls acces possibles au watermark, dans TOUT le projet.
    assert "lire_etat" not in noms
    assert "ecrire_etat" not in noms
    # Les briques attendues, elles, sont bien la.
    assert {"AgregateurBatch", "EcrivainMonitoring", "SourceSql"} <= noms


def test_06c_les_dependances_du_script_sont_closes():
    """Le script n'importe QUE les briques attendues.

    Verifier la liste des imports vaut mieux que traquer un nom : ce qu'on veut
    savoir, c'est que rien capable d'ecrire ailleurs n'entre dans le processus.
    `TABLE_ETAT` — la seule constante qui designe la table d'etat — n'est pas
    importee, donc le script ne peut pas la nommer.
    """
    import ast

    modules = {
        noeud.module
        for arbre in _arbres()
        for noeud in ast.walk(arbre)
        if isinstance(noeud, ast.ImportFrom) and noeud.module
    }
    projet = {m for m in modules if m.startswith(("src.", "database.", "scripts."))}
    assert projet == {
        "database.connexion",
        "src.data.agregation_masse",
        "src.data.batch_agregation",
        "src.data.source_transactions",
    }, projet
    assert "TABLE_ETAT" not in _identifiants()


def test_07_monitoring_predictions_n_est_jamais_touchee():
    noms = _identifiants()
    assert "EcrivainPredictions" not in noms
    assert "Predicteur" not in noms
    assert "Ordonnanceur" not in noms


def test_07b_le_script_ne_contient_aucun_sql():
    """La seule ecriture possible est le MERGE de `EcrivainMonitoring`.

    Formulation la plus forte, et la plus simple a verifier : le script ne
    porte AUCUNE instruction SQL. Il ne peut donc ni supprimer, ni reinitialiser
    quoi que ce soit — pas seulement « il ne le fait pas aujourd'hui ».
    """
    import re

    for chaine in _chaines_hors_docstring():
        # Les messages d'interface peuvent citer « MERGE » comme un fait ; ce
        # qui est interdit, c'est une INSTRUCTION, donc un verbe suivi de sa
        # cible SQL.
        instructions = re.findall(
            r"\b(DELETE\s+FROM|TRUNCATE\s+TABLE|DROP\s+TABLE|INSERT\s+INTO"
            r"|UPDATE\s+\w+\s+SET|MERGE\s+dbo|SELECT\s+\w+.*\bFROM\b)",
            chaine,
            re.IGNORECASE,
        )
        assert not instructions, f"instruction SQL dans le script : {instructions}"
        assert "dbo." not in chaine, f"table nommee en dur : {chaine!r}"


# --------------------------------------------------------------------------
# 8. Rejeu
# --------------------------------------------------------------------------


def test_08_rejouer_une_tranche_ne_cree_aucun_doublon():
    """Deuxieme passage : 0 insertion, 0 mise a jour, tout inchange."""
    tx = transactions(
        [("2025-05-06 10:07", P_15MIN), ("2025-05-07 10:07", P_15MIN)]
    )
    source, ecrivain, agregateur = monter(tx)

    premier = agreger_historique(
        "2025-05-06", "2025-05-12", 7,
        source=source, agregateur=agregateur, ecrivain=ecrivain,
    )
    lignes_apres_1 = len(ecrivain.snapshot())

    second = agreger_historique(
        "2025-05-06", "2025-05-12", 7,
        source=source, agregateur=agregateur, ecrivain=ecrivain,
    )

    assert premier.inserees == lignes_apres_1
    assert second.inserees == 0
    assert second.mises_a_jour == 0
    assert second.inchangees == lignes_apres_1
    assert len(ecrivain.snapshot()) == lignes_apres_1


def test_08b_un_decoupage_different_donne_le_meme_etat_final():
    """Le decoupage est un detail d'execution, pas une variable du resultat."""
    instants = pd.date_range("2025-05-06 00:00", "2025-05-19 23:00", freq="53min")
    tx = transactions([(str(i), P_15MIN) for i in instants])

    resultats = []
    for tranche_jours in (1, 3, 7, 14):
        source, ecrivain, agregateur = monter(tx)
        agreger_historique(
            "2025-05-06", "2025-05-19", tranche_jours,
            source=source, agregateur=agregateur, ecrivain=ecrivain,
        )
        table = ecrivain.snapshot().sort_values(
            ["niveau_agregation", "produit_id", "date_plage", "plage_horaire_id"]
        )
        resultats.append(table["nb_transactions"].tolist())

    assert all(r == resultats[0] for r in resultats)
    assert sum(resultats[0]) == len(tx)


# --------------------------------------------------------------------------
# 9. Produit inconnu
# --------------------------------------------------------------------------


def test_09_produit_inconnu_arrete_le_traitement():
    """Le refus de P8-2 remonte tel quel : rien n'est rattrape ni ignore."""
    tx = transactions(
        [("2025-05-06 10:00", P_15MIN), ("2025-05-07 10:00", "produit fantome")]
    )
    source, ecrivain, agregateur = monter(tx)

    with pytest.raises(BatchInvalide, match="produit source inconnu"):
        agreger_historique(
            "2025-05-06", "2025-05-12", 7,
            source=source, agregateur=agregateur, ecrivain=ecrivain,
        )


def test_09b_le_dry_run_detecte_le_produit_inconnu_sans_rien_ecrire():
    """La raison d'etre du dry-run : arbitrer AVANT d'engager le backfill."""
    tx = transactions(
        [("2025-05-06 10:00", P_15MIN), ("2025-05-14 10:00", "produit fantome")]
    )
    source, ecrivain, agregateur = monter(tx)

    with pytest.raises(BatchInvalide, match="produit source inconnu"):
        agreger_historique(
            "2025-05-06", "2025-05-19", 7,
            dry_run=True, source=source, agregateur=agregateur, ecrivain=ecrivain,
        )
    assert ecrivain.snapshot().empty


# --------------------------------------------------------------------------
# 10. Bout en bout sur une petite plage
# --------------------------------------------------------------------------


def test_10_petite_plage_correctement_agregee():
    """Trois mailles, trois jours, comptages verifies un a un."""
    tx = transactions(
        [
            # 15min : deux transactions dans le MEME creneau 10:00-10:15
            ("2025-05-06 10:03", P_15MIN),
            ("2025-05-06 10:11", P_15MIN),
            # 15min : une le lendemain, creneau different
            ("2025-05-07 14:20", P_15MIN),
            # heure : deux dans la meme heure
            ("2025-05-06 09:05", P_HEURE),
            ("2025-05-06 09:55", P_HEURE),
            # jour : trois le meme jour -> une seule ligne
            ("2025-05-08 01:00", P_JOUR),
            ("2025-05-08 12:00", P_JOUR),
            ("2025-05-08 23:00", P_JOUR),
        ]
    )
    source, ecrivain, agregateur = monter(tx)

    rapport = agreger_historique(
        "2025-05-06", "2025-05-08", 2,
        source=source, agregateur=agregateur, ecrivain=ecrivain,
    )

    assert len(rapport.tranches) == 2  # 06-07, puis 08
    assert rapport.transactions_lues == 8
    assert rapport.transactions_agregees == 8

    table = ecrivain.snapshot()
    quinze = table[table["niveau_agregation"] == "15min"]
    heure = table[table["niveau_agregation"] == "heure"]
    jour = table[table["niveau_agregation"] == "jour"]

    assert sorted(quinze["nb_transactions"]) == [1, 2]
    assert heure["nb_transactions"].tolist() == [2]
    assert jour["nb_transactions"].tolist() == [3]
    # La maille jour ne porte AUCUN creneau : `plage_horaire_id` reste NULL.
    assert jour["plage_horaire_id"].isna().all()


def test_10b_une_tranche_sans_transaction_est_normale():
    """Un trou dans l'historique n'est pas une erreur, et n'ecrit rien."""
    tx = transactions([("2025-05-06 10:00", P_15MIN)])
    source, ecrivain, agregateur = monter(tx)

    rapport = agreger_historique(
        "2025-05-06", "2025-05-19", 7,
        source=source, agregateur=agregateur, ecrivain=ecrivain,
    )

    assert [r.transactions_lues for r in rapport.tranches] == [1, 0]
    assert all(r.succes for r in rapport.tranches)
    assert rapport.tranches[1].lignes_agregees == 0
