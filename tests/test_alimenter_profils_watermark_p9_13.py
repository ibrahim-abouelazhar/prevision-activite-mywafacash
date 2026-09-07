"""Branchement du watermark dans `scripts/alimenter_profils` (P9-13).

Ce que ces tests demontrent
---------------------------
La correction du calcul des profils (P9-13) ne sert a rien tant que le script
d'alimentation ne transmet pas le watermark REEL du batch. Ces tests verifient
le BRANCHEMENT, pas le calcul — celui-ci est couvert par
`test_profils_couverture_p9_13.py`.

Trois exigences :

1. le watermark est bien LU, et par la fonction existante — pas par une
   seconde implementation qui pourrait diverger de celle du dashboard ;
2. il est bien TRANSMIS a `calculer_profils` ;
3. son absence a un comportement DEFINI et voulu : le script REFUSE, plutot que
   de retomber en silence sur l'ancien calcul et d'ecrire dans la vraie table
   des profils surestimes que rien ne distinguerait ensuite.

Aucune base SQL n'est ouverte : `lire_monitoring`, `watermark_batch` et
`EcrivainProfils` sont remplaces par des doubles en memoire. Aucun modele n'est
charge, aucun scenario n'est lance.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from scripts import alimenter_profils

#: Watermark de reference : le lendemain de la fin de fenetre des tests, donc
#: une fenetre INTEGRALEMENT couverte.
WATERMARK = dt.datetime(2026, 2, 3)


@pytest.fixture
def source_minimale() -> pd.DataFrame:
    """Trois lundis observes sur cinq, au meme creneau : un intermittent."""
    return pd.DataFrame(
        [
            {
                "date_plage": pd.Timestamp(jour),
                "plage_horaire_id": 33,
                "niveau_agregation": "15min",
                "produit_id": 39,
                "nb_transactions": nb,
            }
            for jour, nb in [
                ("2026-01-05", 10),
                ("2026-01-19", 8),
                ("2026-02-02", 12),
            ]
        ]
    )


@pytest.fixture
def espion(monkeypatch, source_minimale):
    """Isole le script de SQL et capture ce qu'il passe a `calculer_profils`.

    Le vrai `calculer_profils` est CONSERVE : on veut verifier le branchement
    de bout en bout, pas seulement l'appel. Seules les frontieres SQL sont
    doublees.
    """
    captures: dict = {}

    monkeypatch.setattr(
        alimenter_profils, "lire_monitoring", lambda debut, fin: source_minimale
    )
    monkeypatch.setattr(
        alimenter_profils,
        "parametres",
        lambda: {"serveur": "double", "base": "double"},
    )

    vrai_calcul = alimenter_profils.calculer_profils

    def calcul_espionne(source, **kwargs):
        captures["kwargs"] = kwargs
        profils, rapport = vrai_calcul(source, **kwargs)
        captures["rapport"] = rapport
        captures["profils"] = profils
        return profils, rapport

    monkeypatch.setattr(alimenter_profils, "calculer_profils", calcul_espionne)

    class EcrivainMuet:
        """Aucune ecriture SQL : le test ne doit rien poser en base."""

        def ecrire(self, profils):
            captures["ecrites"] = len(profils)
            return {"inserees": len(profils), "mises_a_jour": 0, "inchangees": 0}

    monkeypatch.setattr(alimenter_profils, "EcrivainProfils", EcrivainMuet)
    return captures


# ----------------------------------------------------------------------
# TEST 1 — le watermark est LU, par la fonction existante
# ----------------------------------------------------------------------


def test_01_le_watermark_est_lu_par_la_fonction_existante(monkeypatch):
    """`resoudre_watermark` delegue a `watermark_batch`, sans le reimplementer.

    Si un jour quelqu'un reecrivait la lecture dans le script, ce test
    tomberait : le double ne serait plus appele.
    """
    appels: list = []

    def faux_watermark():
        appels.append(True)
        return WATERMARK

    monkeypatch.setattr(alimenter_profils, "watermark_batch", faux_watermark)
    monkeypatch.setattr(alimenter_profils, "flux_batch", lambda: "flux_test")

    watermark, flux = alimenter_profils.resoudre_watermark()

    assert appels == [True], "watermark_batch n'a pas ete appelee"
    assert watermark == WATERMARK
    assert flux == "flux_test"


def test_01b_le_flux_n_est_pas_code_en_dur(monkeypatch):
    """Le flux vient de `flux_batch()`, donc de MYWAFACASH_BATCH_FLUX.

    La base reelle porte huit flux distincts : en figer un dans le script le
    ferait diverger du dashboard au premier changement d'environnement.
    """
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", "un_autre_flux")
    monkeypatch.setattr(alimenter_profils, "watermark_batch", lambda: WATERMARK)

    _, flux = alimenter_profils.resoudre_watermark()

    assert flux == "un_autre_flux"


# ----------------------------------------------------------------------
# TEST 2 — le watermark est TRANSMIS a calculer_profils
# ----------------------------------------------------------------------


def test_02_le_watermark_est_transmis_a_calculer_profils(espion, monkeypatch):
    """Le bout en bout : `main` -> `calculer_profils(watermark=...)`."""
    monkeypatch.setattr(alimenter_profils, "watermark_batch", lambda: WATERMARK)

    code = alimenter_profils.main(
        ["--fin", "2026-02-02", "--semaines", "5", "--simulation"]
    )

    assert code == 0
    assert espion["kwargs"]["watermark"] == WATERMARK
    assert espion["kwargs"]["fenetre"].fin == pd.Timestamp("2026-02-02")


def test_02b_le_branchement_deduit_reellement_des_zeros(espion, monkeypatch):
    """Le branchement CHANGE le resultat : c'est tout son objet.

    Trois observations sur cinq lundis couverts -> moyenne 6 sur 5 occurrences,
    la ou l'ancien calcul rendait 10 sur 3.
    """
    monkeypatch.setattr(alimenter_profils, "watermark_batch", lambda: WATERMARK)

    alimenter_profils.main(
        ["--fin", "2026-02-02", "--semaines", "5", "--simulation"]
    )

    rapport = espion["rapport"]
    assert rapport.zeros_deduits > 0
    assert rapport.periodes_non_couvertes == 0

    # Le perimetre reel compte 21 produits actifs : la deduction leur
    # fabrique a tous une grille, donc le filtre doit nommer le produit.
    profils = espion["profils"]
    lundi = profils[
        (profils["produit_id"] == 39)
        & (profils["jour_semaine"] == 0)
        & (profils["plage_horaire_id"] == 33)
    ].iloc[0]
    assert lundi["nb_jours_analyse"] == 5
    assert lundi["nb_transactions_moyen"] == pytest.approx(6.0)


# ----------------------------------------------------------------------
# TEST 3 — watermark ABSENT : comportement defini
# ----------------------------------------------------------------------


def test_03_watermark_absent_le_script_refuse(monkeypatch):
    """Sans borne de traitement, le script s'arrete au lieu de biaiser.

    `watermark_batch` rend `None` aussi bien pour un flux inconnu que pour un
    `watermark_date_op` NULL. Les deux doivent mener au refus.
    """
    monkeypatch.setattr(alimenter_profils, "watermark_batch", lambda: None)
    monkeypatch.setattr(alimenter_profils, "flux_batch", lambda: "flux_muet")

    with pytest.raises(SystemExit) as echec:
        alimenter_profils.resoudre_watermark()

    message = str(echec.value)
    assert "flux_muet" in message
    assert "--sans-watermark" in message, "le message doit dire comment forcer"


def test_03b_le_refus_arrete_le_script_avant_toute_ecriture(espion, monkeypatch):
    """Le refus intervient AVANT le calcul et avant l'ecrivain."""
    monkeypatch.setattr(alimenter_profils, "watermark_batch", lambda: None)

    with pytest.raises(SystemExit):
        alimenter_profils.main(["--fin", "2026-02-02"])

    assert "kwargs" not in espion, "calculer_profils n'aurait pas du etre appele"
    assert "ecrites" not in espion, "rien n'aurait du etre ecrit"


def test_03c_sans_watermark_force_l_ancien_comportement(espion, monkeypatch):
    """`--sans-watermark` passe explicitement `None`, et ne lit rien.

    C'est la porte de sortie documentee : elle doit rester possible, mais
    demandee — jamais atteinte par defaut.
    """
    def watermark_interdit():
        raise AssertionError("watermark_batch ne doit pas etre lue")

    monkeypatch.setattr(alimenter_profils, "watermark_batch", watermark_interdit)

    code = alimenter_profils.main(
        ["--fin", "2026-02-02", "--semaines", "5", "--simulation",
         "--sans-watermark"]
    )

    assert code == 0
    assert espion["kwargs"]["watermark"] is None
    # L'ancien resultat, a l'identique : 3 observations, moyenne 10.
    profils = espion["profils"]
    lundi = profils[
        (profils["produit_id"] == 39)
        & (profils["jour_semaine"] == 0)
        & (profils["plage_horaire_id"] == 33)
    ].iloc[0]
    assert lundi["nb_jours_analyse"] == 3
    assert lundi["nb_transactions_moyen"] == pytest.approx(10.0)


# ----------------------------------------------------------------------
# TEST 5 — le perimetre reste celui des produits actifs
# ----------------------------------------------------------------------


def test_05_les_hors_perimetre_sont_desormais_profiles(espion, monkeypatch):
    """Le branchement ouvre les profils aux hors perimetre (P9-15).

    Ce test asseyait l'inverse jusqu'a P9-15 — « c'est une etape separee,
    volontairement non faite ici ». Cette etape est faite : le produit 1, qui
    est `hors_perimetre` au registre reel, obtient maintenant un profil a la
    maille de STOCKAGE 'jour'.

    Ce qu'il ne gagne toujours PAS, c'est une prevision : `monitoring_predictions`
    reste alimentee depuis `est_servi`, que rien ici ne touche.
    """
    monkeypatch.setattr(alimenter_profils, "watermark_batch", lambda: WATERMARK)

    avec_hors_perimetre = pd.DataFrame(
        [
            {
                "date_plage": pd.Timestamp("2026-01-05"),
                "plage_horaire_id": 33,
                "niveau_agregation": "15min",
                "produit_id": 39,
                "nb_transactions": 10,
            },
            {
                "date_plage": pd.Timestamp("2026-01-05"),
                "plage_horaire_id": None,
                "niveau_agregation": "jour",
                "produit_id": 1,
                "nb_transactions": 40,
            },
        ]
    )
    monkeypatch.setattr(
        alimenter_profils, "lire_monitoring", lambda debut, fin: avec_hors_perimetre
    )

    alimenter_profils.main(
        ["--fin", "2026-02-02", "--semaines", "5", "--simulation"]
    )

    profils = espion["profils"]
    assert 1 in set(profils["produit_id"].unique())
    # Il n'est plus ECARTE comme hors perimetre.
    assert 1 not in espion["rapport"].produits_hors_perimetre_ecartes
    # Et il est profile a la maille de stockage, sans creneau.
    du_produit = profils[profils["produit_id"] == 1]
    assert set(du_produit["niveau_agregation"]) == {"jour"}
    assert du_produit["plage_horaire_id"].isna().all()


# ----------------------------------------------------------------------
# TEST 6 — neutralite ML
# ----------------------------------------------------------------------


def test_06_le_script_ne_charge_aucun_modele():
    """Le branchement reste ML-neutre : aucun import de modele ni de feature.

    Le profil est une statistique descriptive ; le confondre avec une prevision
    est precisement ce que la documentation du module interdit.
    """
    # La neutralite ML ne se teste PAS par `sys.modules` : le script charge
    # deja `src.features` et `lightgbm` AVANT le branchement, par la chaine
    # `lecture_monitoring` / `routage`. C'est un fait pre-existant, verifie en
    # remisant le diff, et le branchement ne l'aggrave pas : l'import ajoute
    # (`src.api.service_activite`) ne tire NI l'un NI l'autre.
    #
    # Ce qui se teste vraiment, c'est que le script n'entraine ni ne fait
    # predire quoi que ce soit, et n'ecrit pas dans la table des previsions.
    texte = open(alimenter_profils.__file__, encoding="utf-8").read()
    for interdit in (
        "lightgbm",
        "monitoring_predictions",
        "predire",
        "entrainer",
        "src.features",
    ):
        assert interdit not in texte, f"{interdit} ne doit pas apparaitre"

    # L'import ajoute par le branchement est bien celui du watermark, et rien
    # d'autre : c'est LUI qui doit rester leger.
    import subprocess
    import sys as _sys

    verif = subprocess.run(
        [
            _sys.executable,
            "-c",
            "import sys, src.api.service_activite as s;"
            "print(any(n.startswith('lightgbm') for n in sys.modules))",
        ],
        capture_output=True,
        text=True,
        cwd=str(__import__("pathlib").Path(alimenter_profils.__file__).parents[1]),
    )
    assert verif.stdout.strip() == "False", (
        "l'import ajoute par le branchement tire lightgbm : "
        f"{verif.stdout}{verif.stderr}"
    )
