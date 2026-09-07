"""Validation renforcée de `data/referentiel/tarification.csv`.

Ce que ces tests démontrent
---------------------------
Le référentiel tarifaire ne produit pas un rapport : il produit **deux des
features servies au modèle gelé**, `regime_tarifaire` (catégorielle dont les
modalités sont figées dans l'artefact) et `jours_depuis_bascule`. Une ligne
invalide n'y provoquait donc aucune erreur visible — elle produisait un vecteur
FAUX, accepté sans bruit par LightGBM.

Le cas fondateur est la `date_debut` vide : elle devenait `NaT`, et
`date.between(NaT, fin)` est faux partout. Le régime ne s'appliquait alors
JAMAIS, le produit retombait en `sans_objet`, et rien ne le signalait.

Deux familles, et la seconde compte autant que la première :

1. **ce qui doit être refusé** — les sept contrôles ajoutés ;
2. **ce qui doit rester accepté** — `date_fin` vide, périodes contiguës, les
   deux régimes existants, et surtout le FICHIER RÉEL, dont la sortie doit
   rester identique au bit près. Un validateur qui casse la donnée valide est
   pire que pas de validateur.

Aucun modèle n'est chargé, aucun entraînement n'est lancé : le test
d'invariance des features compare les valeurs produites par
`ajouter_regime_tarifaire`, jamais une prédiction.
"""

from __future__ import annotations

import hashlib

import pandas as pd
import pytest

from src.features.calendar_features import (
    REGIMES_TARIFAIRES,
    ajouter_regime_tarifaire,
    charger_tarification,
)

#: Les cinq produits du référentiel réel, plus de quoi en inventer d'autres.
#: Passer `produits_connus` explicitement garde ces tests indépendants de la
#: disponibilité de `dbo.ref_produits` — la lecture réelle du référentiel est
#: éprouvée séparément par `test_produit_valide_contre_le_referentiel_reel`.
PRODUITS = {
    "Paiement Télecom",
    "Paiement Commerçant emission",
    "Paiement commerçant réception",
    "Micro Paiement - Paiement commerçant Emission",
    "Micro Paiement - Paiement commerçant Réception",
    "retrait",
    "Extourne",
}

EN_TETE = "produit;date_debut;date_fin;regime_tarifaire"


def _csv(tmp_path, *lignes: str):
    fichier = tmp_path / "tarification.csv"
    fichier.write_text("\n".join([EN_TETE, *lignes]) + "\n", encoding="utf-8")
    return fichier


def _charger(fichier):
    return charger_tarification(fichier, produits_connus=PRODUITS)


# ---------------------------------------------------------------------------
# 1 à 9 : ce qui doit être refusé
# ---------------------------------------------------------------------------


def test_1_date_debut_manquante_rejetee(tmp_path):
    """LE défaut fondateur : `NaT` ⇒ `between` faux partout ⇒ régime jamais
    appliqué, sans la moindre erreur."""
    fichier = _csv(tmp_path, "Paiement Télecom;;2025-09-23;frais_nuls")
    with pytest.raises(ValueError, match="'date_debut' manquante"):
        _charger(fichier)


def test_1bis_le_message_explique_la_consequence(tmp_path):
    """Un refus doit dire pourquoi il refuse, sinon il sera contourné."""
    fichier = _csv(tmp_path, "Paiement Télecom;;2025-09-23;frais_nuls")
    with pytest.raises(ValueError, match="ne s'applique jamais"):
        _charger(fichier)


def test_2_produit_manquant_rejete(tmp_path):
    fichier = _csv(tmp_path, ";2025-01-01;2025-09-23;frais_nuls")
    with pytest.raises(ValueError, match="'produit' manquant"):
        _charger(fichier)


def test_3_produit_vide_rejete(tmp_path):
    """Une cellule explicitement vide, écrite `""`."""
    fichier = _csv(tmp_path, '"";2025-01-01;2025-09-23;frais_nuls')
    with pytest.raises(ValueError, match="'produit' manquant|'produit' vide"):
        _charger(fichier)


def test_4_produit_fait_d_espaces_rejete(tmp_path):
    """Le cas qu'aucun autre contrôle n'attrape : non nul, de longueur non
    nulle, unique — et ne désignant rien."""
    fichier = _csv(tmp_path, "   ;2025-01-01;2025-09-23;frais_nuls")
    with pytest.raises(ValueError, match="'produit' vide ou fait d'espaces"):
        _charger(fichier)


def test_5_produit_inconnu_rejete(tmp_path):
    fichier = _csv(tmp_path, "Produit Fantome;2025-01-01;2025-09-23;frais_nuls")
    with pytest.raises(ValueError, match="absent.*du referentiel produits"):
        _charger(fichier)


def test_5bis_le_message_nomme_le_produit_inconnu(tmp_path):
    fichier = _csv(tmp_path, "Produit Fantome;2025-01-01;;frais_nuls")
    with pytest.raises(ValueError, match="Produit Fantome"):
        _charger(fichier)


def test_6_date_fin_anterieure_a_date_debut_rejetee(tmp_path):
    fichier = _csv(tmp_path, "Paiement Télecom;2025-06-01;2025-01-01;frais_nuls")
    with pytest.raises(ValueError, match="anterieure a 'date_debut'"):
        _charger(fichier)


def test_6bis_dates_egales_acceptees(tmp_path):
    """Une période d'une seule journée est valide : la contrainte est `>=`."""
    fichier = _csv(tmp_path, "Paiement Télecom;2025-06-01;2025-06-01;frais_nuls")
    assert len(_charger(fichier)) == 1


def test_7_doublon_exact_rejete(tmp_path):
    ligne = "Paiement Télecom;2025-01-01;2025-09-23;frais_nuls"
    fichier = _csv(tmp_path, ligne, ligne)
    with pytest.raises(ValueError, match="strictement dupliquee"):
        _charger(fichier)


def test_8_chevauchement_rejete(tmp_path):
    """L'exemple du cahier des charges : 01/01→30/06 et 15/06→31/12."""
    fichier = _csv(
        tmp_path,
        "Paiement Télecom;2025-01-01;2025-06-30;frais_nuls",
        "Paiement Télecom;2025-06-15;2025-12-31;frais_normaux",
    )
    with pytest.raises(ValueError, match="se chevauchent"):
        _charger(fichier)


def test_8bis_chevauchement_d_une_seule_journee_rejete(tmp_path):
    """Partager ne serait-ce qu'un jour suffit : à cette date, deux régimes
    s'appliqueraient et le gagnant dépendrait de l'ordre des lignes."""
    fichier = _csv(
        tmp_path,
        "Paiement Télecom;2025-01-01;2025-06-30;frais_nuls",
        "Paiement Télecom;2025-06-30;2025-12-31;frais_normaux",
    )
    with pytest.raises(ValueError, match="se chevauchent"):
        _charger(fichier)


def test_8ter_chevauchement_detecte_quel_que_soit_l_ordre_des_lignes(tmp_path):
    """Le contrôle trie avant de comparer : un référentiel écrit à l'envers ne
    doit pas échapper au refus."""
    fichier = _csv(
        tmp_path,
        "Paiement Télecom;2025-06-15;2025-12-31;frais_normaux",
        "Paiement Télecom;2025-01-01;2025-06-30;frais_nuls",
    )
    with pytest.raises(ValueError, match="se chevauchent"):
        _charger(fichier)


def test_8quater_une_periode_ouverte_chevauche_tout_ce_qui_la_suit(tmp_path):
    """Une période sans fin s'étend indéfiniment : une période postérieure la
    chevauche forcément."""
    fichier = _csv(
        tmp_path,
        "Paiement Télecom;2025-01-01;;frais_nuls",
        "Paiement Télecom;2025-06-01;2025-12-31;frais_normaux",
    )
    with pytest.raises(ValueError, match="se chevauchent"):
        _charger(fichier)


def test_9_deux_periodes_ouvertes_rejetees(tmp_path):
    fichier = _csv(
        tmp_path,
        "Paiement Télecom;2025-01-01;;frais_nuls",
        "Paiement Télecom;2025-05-01;;frais_normaux",
    )
    with pytest.raises(ValueError, match="periodes ouvertes"):
        _charger(fichier)


def test_9bis_le_message_de_periode_ouverte_nomme_le_produit(tmp_path):
    fichier = _csv(
        tmp_path,
        "Paiement Télecom;2025-01-01;;frais_nuls",
        "Paiement Télecom;2025-05-01;;frais_normaux",
    )
    with pytest.raises(ValueError, match="Paiement T"):
        _charger(fichier)


def test_regime_inconnu_toujours_rejete(tmp_path):
    """Contrôle HISTORIQUE, conservé tel quel."""
    fichier = _csv(tmp_path, "Paiement Télecom;2025-01-01;;frais_reduits")
    with pytest.raises(ValueError, match="Regimes inconnus"):
        _charger(fichier)


def test_date_mal_formatee_toujours_rejetee(tmp_path):
    """Contrôle HISTORIQUE : une date non ISO levait déjà, elle lève encore."""
    fichier = _csv(tmp_path, "Paiement Télecom;01/01/2025;;frais_nuls")
    with pytest.raises(ValueError):
        _charger(fichier)


# ---------------------------------------------------------------------------
# 10 à 13 : ce qui doit rester accepté
# ---------------------------------------------------------------------------


def test_10_date_fin_vide_reste_valide(tmp_path):
    """`date_fin` vide = régime EN COURS. C'est la convention du référentiel,
    et `ajouter_regime_tarifaire` la traduit en `date.max()` du panel."""
    fichier = _csv(tmp_path, "Paiement Télecom;2025-09-24;;frais_normaux")
    table = _charger(fichier)
    assert len(table) == 1
    assert pd.isna(table.loc[0, "date_fin"])


def test_10bis_une_seule_periode_ouverte_par_produit_est_normale(tmp_path):
    """Le cas réel : une période fermée suivie d'une période en cours."""
    fichier = _csv(
        tmp_path,
        "Paiement Télecom;2025-01-01;2025-09-23;frais_nuls",
        "Paiement Télecom;2025-09-24;;frais_normaux",
    )
    assert len(_charger(fichier)) == 2


def test_10ter_deux_produits_peuvent_avoir_chacun_une_periode_ouverte(tmp_path):
    """La contrainte porte sur UN produit, pas sur le fichier."""
    fichier = _csv(
        tmp_path,
        "Paiement Télecom;2025-01-01;;frais_nuls",
        "retrait;2025-01-01;;frais_normaux",
    )
    assert len(_charger(fichier)) == 2


def test_11_periodes_contigues_restent_valides(tmp_path):
    """L'exemple du cahier des charges : 01/01→30/06 puis 01/07→31/12. La
    suivante commence le LENDEMAIN — aucun jour partagé, donc aucun conflit."""
    fichier = _csv(
        tmp_path,
        "Paiement Télecom;2025-01-01;2025-06-30;frais_nuls",
        "Paiement Télecom;2025-07-01;2025-12-31;frais_normaux",
    )
    assert len(_charger(fichier)) == 2


def test_11bis_un_trou_entre_deux_periodes_reste_valide(tmp_path):
    """Le référentiel n'a pas à couvrir tout l'axe du temps : un jour non
    couvert reçoit `sans_objet`, ce qui est un résultat, pas une erreur."""
    fichier = _csv(
        tmp_path,
        "Paiement Télecom;2025-01-01;2025-06-30;frais_nuls",
        "Paiement Télecom;2025-08-01;2025-12-31;frais_normaux",
    )
    assert len(_charger(fichier)) == 2


def test_12_le_fichier_reel_reste_valide():
    """Le référentiel versionné traverse la validation renforcée."""
    table = charger_tarification()
    assert len(table) == 10
    assert table["produit"].nunique() == 5
    assert int(table["date_fin"].isna().sum()) == 5
    assert (table.groupby("produit").size() == 2).all()


def test_12bis_le_fichier_reel_est_inchange_au_bit_pres():
    """Empreinte relevée AVANT la modification du validateur. Elle prouve que
    ni le contenu, ni l'ordre des lignes, ni les dtypes n'ont bougé."""
    table = charger_tarification()
    empreinte = hashlib.sha256(table.to_csv(index=False).encode()).hexdigest()
    assert empreinte == (
        "07b008590cb29eff280e8e8452a3085292406c090cba02a4d33401dc41f9d930"
    )


def test_13_les_deux_regimes_reels_restent_valides():
    table = charger_tarification()
    assert set(table["regime_tarifaire"]) == {"frais_nuls", "frais_normaux"}
    assert set(table["regime_tarifaire"]) <= set(REGIMES_TARIFAIRES)


def test_produit_valide_contre_le_referentiel_reel():
    """Aucune seconde source de vérité : la validation par défaut lit le
    référentiel produits du projet, SQL ou repli CSV. Les 5 produits tarifés y
    figurent — sinon `charger_tarification()` aurait levé."""
    from src.data.referentiel_produits import charger_referentiel_produits

    connus = set(charger_referentiel_produits()["produit"])
    assert set(charger_tarification()["produit"]) <= connus


# ---------------------------------------------------------------------------
# 14 : invariance des features
# ---------------------------------------------------------------------------


def test_14_les_features_produites_sont_inchangees():
    """Comparaison à une empreinte relevée AVANT la modification.

    Aucun modèle n'est chargé et aucune prédiction n'est faite : on compare la
    sortie de `ajouter_regime_tarifaire`, c'est-à-dire exactement les deux
    colonnes que le référentiel tarifaire fabrique.
    """
    panel = pd.DataFrame(
        {
            "produit": ["Paiement Télecom"] * 4
            + ["Paiement Commerçant emission"] * 3
            + ["retrait"] * 2,
            "date": pd.to_datetime(
                [
                    "2025-01-01", "2025-09-23", "2025-09-24", "2026-01-01",
                    "2025-11-16", "2025-11-17", "2026-05-01",
                    "2025-01-01", "2026-01-01",
                ]
            ),
        }
    )
    resultat = ajouter_regime_tarifaire(panel, charger_tarification())
    empreinte = hashlib.sha256(resultat.to_csv(index=False).encode()).hexdigest()
    assert empreinte == (
        "b0b15803bea87c0fcf0a10aea89990dcfc8f2a98588fd979dd1140cd47987201"
    )


def test_14bis_les_valeurs_metier_attendues_sont_explicites():
    """L'empreinte prouve l'invariance mais ne dit pas CE QUI est attendu. Ce
    test l'écrit, pour qu'un échec futur soit lisible."""
    panel = pd.DataFrame(
        {
            "produit": ["Paiement Télecom"] * 3 + ["retrait"],
            "date": pd.to_datetime(
                ["2025-09-23", "2025-09-24", "2026-01-01", "2026-01-01"]
            ),
        }
    )
    resultat = ajouter_regime_tarifaire(panel, charger_tarification())

    assert resultat["regime_tarifaire"].tolist() == [
        "frais_nuls", "frais_normaux", "frais_normaux", "sans_objet",
    ]
    # Le compteur repart à zéro le jour de la bascule.
    assert resultat["jours_depuis_bascule"].tolist()[1] == 0.0
    # Un produit hors référentiel garde un `jours_depuis_bascule` MANQUANT :
    # la notion n'a pas de sens pour lui, et un zéro dirait « bascule
    # aujourd'hui ».
    assert pd.isna(resultat["jours_depuis_bascule"].iloc[3])
