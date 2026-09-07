"""Tests de l'API Flask de restitution (etape P9-2).

Deux dispositifs, volontairement distincts :

- les tests sur BASE DOUBLE (`tests/double_lecture_api.py`) couvrent la
  semantique : 0 vs NULL, futur vs zero, jointures, refus du moteur, maille
  `jour`. Ils fabriquent des cas que la base de developpement ne contient pas
  (previsions journalieres, statuts de refus, creneaux futurs) ;
- les tests d'INTEGRATION marques `sql_reel` lisent la vraie base
  `MyWafacash_Dev` et prouvent que le SQL emis est valide. Ils sont ignores si
  la base n'est pas joignable, jamais silencieusement verts.

Les vingt cas demandes en section 18 de la specification sont numerotes dans
les noms de test.
"""

from __future__ import annotations

import datetime as dt

import pytest

from src.api.app import creer_app
from src.api.service_activite import (
    DISPO_CLOSE,
    DISPO_EN_COURS,
    DISPO_FUTUR,
    construire_activite,
)
from tests.double_lecture_api import (
    BaseDouble,
    ligne_prevision,
    ligne_profil,
    ligne_reel,
)

# 2026-07-13 est un LUNDI et n'est pas ferie : jour_semaine attendu = 0.
LUNDI = dt.date(2026, 7, 13)
# 2026-05-01 est un ferie chome du referentiel calendaire du projet.
FERIE = dt.date(2026, 5, 1)

# Produits du referentiel, choisis pour leur maille (cf. routage_produits.yaml).
P_15MIN = 10  # CMI TO WALLET        -> lgbm_15min
P_HEURE = 43  # resiliation          -> lgbm_heure
P_MM7 = 7  # Annulation cash express -> mm7,        maille jour
P_MM56 = 28  # Retour Cash Express   -> mm56,       maille jour
P_PAIE = 33  # Virement recu         -> regle_paie, maille jour
P_HORS = 1  # Alimentation Detaillant reception -> hors perimetre


def client(base: BaseDouble):
    app = creer_app(fabrique_connexion=base.fabrique())
    app.config.update(TESTING=True)
    return app.test_client()


def appeler(base: BaseDouble, **params):
    requete = "&".join(f"{c}={v}" for c, v in params.items())
    return client(base).get(f"/api/activite?{requete}")


def creneau(corps: dict, slot):
    """Le point de `series` portant ce `plage_horaire_id`.

    Depuis P9-3c, `series` couvre la GRILLE COMPLETE de la journee (96 / 24 / 1
    points) et non plus les seules lignes ecrites : la position d'un creneau
    n'est plus celle de sa ligne en base. Les tests ci-dessous s'adressent donc
    au slot qu'ils ont eux-memes fabrique, ce qui est de toute facon plus juste
    que `series[0]` — cet index passait avant P9-3c parce que la fixture ne
    portait qu'une ligne, pas parce que la position avait un sens.
    """
    points = [p for p in corps["series"] if p["plage_horaire_id"] == slot]
    assert len(points) == 1, f"slot {slot!r} : {len(points)} point(s) dans series"
    return points[0]


# ---------------------------------------------------------------------------
# 1 a 3 : les trois mailles se lisent
# ---------------------------------------------------------------------------


def test_01_produit_15min_valide():
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 123)],
        previsions=[ligne_prevision(P_15MIN, LUNDI, 33, 119.7)],
        profils=[ligne_profil(P_15MIN, 33, 0)],
    )
    reponse = appeler(base, produit_id=P_15MIN, date=LUNDI)
    assert reponse.status_code == 200
    corps = reponse.get_json()

    assert corps["produit"] == {
        "produit_id": P_15MIN,
        "libelle": "CMI TO WALLET",
        "niveau_agregation": "15min",
        "statut_perimetre": "actif",
        "strategie_code": "lgbm_15min",
    }
    # Depuis P9-3c la serie porte les 96 creneaux de la journee ; celui-ci est
    # le seul ECRIT, et c'est sa valeur stockee qui est verifiee.
    assert len(corps["series"]) == 96
    point = creneau(corps, 33)
    # Les bornes viennent de SQL, elles ne sont pas recalculees : le slot 33
    # commence a 08:00 et l'API transmet la valeur stockee telle quelle.
    assert point["heure_debut"] == "2026-07-13T08:00:00"
    assert point["heure_fin"] == "2026-07-13T08:15:00"
    assert point["reel"] == 123
    assert point["prediction"] == 119.7


def test_02_produit_heure_valide():
    base = BaseDouble(
        reel=[ligne_reel(P_HEURE, LUNDI, 9, 40, niveau="heure")],
        previsions=[ligne_prevision(P_HEURE, LUNDI, 9, 38.25, niveau="heure")],
        profils=[ligne_profil(P_HEURE, 9, 0, niveau="heure")],
    )
    corps = appeler(base, produit_id=P_HEURE, date=LUNDI).get_json()
    assert corps["produit"]["niveau_agregation"] == "heure"
    assert corps["produit"]["strategie_code"] == "lgbm_heure"

    # Maille heure : 24 creneaux d'UNE HEURE. Rien n'est divise par 4, et
    # aucun slot 15 min n'est fabrique.
    assert len(corps["series"]) == 24
    point = creneau(corps, 9)
    assert point["heure_debut"] == "2026-07-13T08:00:00"
    assert point["heure_fin"] == "2026-07-13T09:00:00"
    assert point["reel"] == 40
    assert point["prediction"] == 38.25


def test_03_produit_jour_valide():
    base = BaseDouble(
        reel=[ligne_reel(P_MM7, LUNDI, None, 12, niveau="jour")],
        previsions=[ligne_prevision(P_MM7, LUNDI, None, 11.5, niveau="jour")],
        profils=[ligne_profil(P_MM7, None, 0, niveau="jour")],
    )
    corps = appeler(base, produit_id=P_MM7, date=LUNDI).get_json()
    assert corps["produit"]["niveau_agregation"] == "jour"

    (jour,) = corps["series"]
    # Maille jour : aucun faux creneau. Les trois colonnes sont nulles.
    assert jour["plage_horaire_id"] is None
    assert jour["heure_debut"] is None
    assert jour["heure_fin"] is None
    assert jour["reel"] == 12
    assert jour["prediction"] == 11.5
    assert jour["profil"] is not None


# ---------------------------------------------------------------------------
# 4 a 6 : perimetre et erreurs d'entree
# ---------------------------------------------------------------------------


def test_04_produit_hors_perimetre():
    """Le reel existe, la PREVISION est absente par construction.

    C'est la distinction que le contrat exige (section 13 de la specification) :
    un hors-perimetre n'est pas une prevision en echec. L'API le dit par
    `statut_perimetre`, et ne fabrique aucune prevision.

    Depuis P9-15, le PROFIL est en revanche demande pour lui aussi : il sert de
    valeur de secours, et c'est justement pour un produit qu'aucun modele ne
    prevoit qu'il compte le plus. Ici la base double n'en contient aucun, donc
    `profil` reste `None` — mais la requete est bien posee.
    """
    base = BaseDouble(reel=[ligne_reel(P_HORS, LUNDI, None, 3, niveau="jour")])
    corps = appeler(base, produit_id=P_HORS, date=LUNDI).get_json()

    assert corps["produit"]["statut_perimetre"] == "hors_perimetre"
    assert corps["produit"]["strategie_code"] == "aucune"
    assert corps["produit"]["niveau_agregation"] == "jour"

    (jour,) = corps["series"]
    assert jour["reel"] == 3
    assert jour["prediction"] is None
    assert jour["statut"] is None  # aucune ligne de prevision, donc aucun statut
    assert jour["profil"] is None

    # La requete de profil EST posee, meme pour un hors-perimetre (P9-15).
    tables = " ".join(sql for sql, _ in base.sql_emis).upper()
    assert "MONITORING_PROFILS_PRODUITS" in tables
    # Mais aucune prevision ne lui est fabriquee.
    assert "MONITORING_PREDICTIONS" in tables and jour["prediction"] is None


def test_05_produit_inexistant():
    base = BaseDouble()
    reponse = appeler(base, produit_id=99, date=LUNDI)
    assert reponse.status_code == 404
    assert reponse.get_json()["erreur"]["code"] == "produit_inexistant"
    # Aucune lecture SQL n'a ete tentee : le referentiel tranche avant la base.
    assert base.sql_emis == []


@pytest.mark.parametrize(
    "date_brute", ["2026-13-01", "13/07/2026", "hier", "", "2026-02-30"]
)
def test_06_date_invalide(date_brute):
    reponse = appeler(BaseDouble(), produit_id=P_15MIN, date=date_brute)
    assert reponse.status_code == 400
    assert reponse.get_json()["erreur"]["code"] in {"date_invalide", "parametre_manquant"}


def test_06b_niveau_incoherent_refuse():
    reponse = appeler(BaseDouble(), produit_id=P_15MIN, date=LUNDI, niveau="heure")
    assert reponse.status_code == 400
    assert reponse.get_json()["erreur"]["code"] == "niveau_incoherent"


def test_06c_niveau_coherent_accepte():
    base = BaseDouble(reel=[ligne_reel(P_15MIN, LUNDI, 33, 5)])
    reponse = appeler(base, produit_id=P_15MIN, date=LUNDI, niveau="15min")
    assert reponse.status_code == 200


# ---------------------------------------------------------------------------
# 7 a 9 : les trois sources
# ---------------------------------------------------------------------------


def test_07_reel_vient_de_monitoring_activite():
    base = BaseDouble(reel=[ligne_reel(P_15MIN, LUNDI, 40, 77)])
    corps = appeler(base, produit_id=P_15MIN, date=LUNDI).get_json()
    assert creneau(corps, 40)["reel"] == 77

    # Le reel n'est JAMAIS recalcule depuis raw_transactions.
    tables = " ".join(sql for sql, _ in base.sql_emis).upper()
    assert "RAW_TRANSACTIONS" not in tables
    assert "MONITORING_ACTIVITE_PRODUITS" in tables


def test_08_prevision_recopiee_sans_arrondi():
    valeur = 41.83729481920384
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 41, 37)],
        previsions=[ligne_prevision(P_15MIN, LUNDI, 41, valeur)],
    )
    corps = appeler(base, produit_id=P_15MIN, date=LUNDI).get_json()
    # Ni clip, ni max(0,.), ni arrondi : l'arrondi est une decision d'affichage.
    assert creneau(corps, 41)["prediction"] == valeur


def test_09_profil_champs_complets():
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 10)],
        profils=[
            ligne_profil(
                P_15MIN, 33, 0, moyen=39.4, median=38.0, ecart_type=6.2, mini=21,
                maxi=58, nb_jours=8,
            )
        ],
    )
    corps = appeler(base, produit_id=P_15MIN, date=LUNDI).get_json()
    profil = creneau(corps, 33)["profil"]
    assert profil == {
        "nb_transactions_moyen": 39.4,
        "nb_transactions_median": 38.0,
        "ecart_type": 6.2,
        "nb_transactions_min": 21,
        "nb_transactions_max": 58,
        "nb_jours_analyse": 8,
    }


def test_09b_ecart_type_null_reste_null():
    """`ecart_type` est INDEFINI a un seul jour d'analyse, pas nul."""
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 1)],
        profils=[ligne_profil(P_15MIN, 33, 0, ecart_type=None, nb_jours=1)],
    )
    corps = appeler(base, produit_id=P_15MIN, date=LUNDI).get_json()
    profil = creneau(corps, 33)["profil"]
    assert profil["ecart_type"] is None
    assert profil["nb_jours_analyse"] == 1


# ---------------------------------------------------------------------------
# 10 et 11 : les jointures, et l'absence de doublon
# ---------------------------------------------------------------------------


def test_10_jointure_reel_prevision_par_cle_exacte():
    """La prevision d'un slot ne doit jamais glisser sur un slot voisin."""
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, s, s * 2) for s in (33, 34, 35)],
        previsions=[
            ligne_prevision(P_15MIN, LUNDI, 33, 66.0),
            # Pas de prevision pour 34 : ce doit rester un trou.
            ligne_prevision(P_15MIN, LUNDI, 35, 70.0),
        ],
    )
    series = appeler(base, produit_id=P_15MIN, date=LUNDI).get_json()["series"]
    par_slot = {c["plage_horaire_id"]: c for c in series}

    # Une jointure ne doit pas multiplier les lignes : un slot, un point. La
    # grille P9-3c en compte 96, mais toujours SANS doublon de cle.
    assert len(series) == len(par_slot) == 96
    assert par_slot[33]["prediction"] == 66.0
    assert par_slot[34]["prediction"] is None  # trou, pas report du voisin
    assert par_slot[35]["prediction"] == 70.0


def test_11_jointure_reel_profil_sans_date_plage():
    """Le profil se joint par jour_semaine + type_jour, jamais par la date.

    Le meme profil (lundi, NORMAL) doit servir deux lundis differents : c'est
    ce qui en fait une reference reutilisable.
    """
    autre_lundi = LUNDI + dt.timedelta(days=7)
    base = BaseDouble(
        reel=[
            ligne_reel(P_15MIN, LUNDI, 33, 10),
            ligne_reel(P_15MIN, autre_lundi, 33, 12),
        ],
        profils=[ligne_profil(P_15MIN, 33, 0, moyen=11.0)],
    )
    for jour in (LUNDI, autre_lundi):
        corps = appeler(base, produit_id=P_15MIN, date=jour).get_json()
        assert creneau(corps, 33)["profil"]["nb_transactions_moyen"] == 11.0

    # La requete de profil ne porte AUCUN parametre de date.
    for sql, params in base.sql_emis:
        if "monitoring_profils_produits" in sql:
            assert "date_plage" not in sql
            assert not any(isinstance(p, (dt.date, dt.datetime)) for p in params)


def test_11b_profil_mauvais_jour_semaine_non_servi():
    """Un profil de mardi ne doit pas etre servi un lundi."""
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 10)],
        profils=[ligne_profil(P_15MIN, 33, 1)],  # jour_semaine 1 = mardi
    )
    corps = appeler(base, produit_id=P_15MIN, date=LUNDI).get_json()
    assert corps["contexte"]["jour_semaine"] == 0
    assert creneau(corps, 33)["profil"] is None


# ---------------------------------------------------------------------------
# 12 : 0 n'est pas NULL
# ---------------------------------------------------------------------------


def test_12_zero_different_de_null():
    """Quatre cas dans une seule serie, pour qu'aucun ne puisse etre confondu."""
    base = BaseDouble(
        reel=[
            ligne_reel(P_15MIN, LUNDI, 33, 0),  # vrai zero mesure
            ligne_reel(P_15MIN, LUNDI, 34, 5),
        ],
        previsions=[
            ligne_prevision(P_15MIN, LUNDI, 33, 0.0),  # vraie prevision nulle
            ligne_prevision(
                P_15MIN, LUNDI, 34, None, statut="erreur_prediction",
                message="incident technique",
            ),
        ],
    )
    par_slot = {
        c["plage_horaire_id"]: c
        for c in appeler(base, produit_id=P_15MIN, date=LUNDI).get_json()["series"]
    }

    assert par_slot[33]["reel"] == 0 and par_slot[33]["reel"] is not None
    assert par_slot[33]["prediction"] == 0.0
    assert par_slot[33]["statut"] == "ok"

    # Le refus reste un trou, jamais comble par zero, et son message survit.
    assert par_slot[34]["prediction"] is None
    assert par_slot[34]["statut"] == "erreur_prediction"
    assert par_slot[34]["message"] == "incident technique"


def test_12b_json_serialise_bien_null_et_zero():
    """Controle sur le texte JSON emis, pas seulement sur l'objet Python."""
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 0)],
        previsions=[
            ligne_prevision(
                P_15MIN, LUNDI, 33, None, statut="hors_perimetre", message="non servi"
            )
        ],
    )
    texte = appeler(base, produit_id=P_15MIN, date=LUNDI).get_data(as_text=True)
    assert '"reel":0' in texte.replace(", ", ",")
    assert '"prediction":null' in texte.replace(", ", ",")


# ---------------------------------------------------------------------------
# 13 a 15 : disponibilite du reel
# ---------------------------------------------------------------------------


def _base_trois_creneaux():
    """Un creneau termine (32), un en cours (33), un futur (34)."""
    return BaseDouble(
        reel=[
            ligne_reel(P_15MIN, LUNDI, 32, 50),
            ligne_reel(P_15MIN, LUNDI, 33, 7),  # partiel : la periode court
            ligne_reel(P_15MIN, LUNDI, 34, 999),  # ne doit PAS etre servi
        ],
        previsions=[
            ligne_prevision(P_15MIN, LUNDI, 32, 48.0),
            ligne_prevision(P_15MIN, LUNDI, 33, 45.0),
            ligne_prevision(P_15MIN, LUNDI, 34, 44.0),
        ],
    )


def _series_a(maintenant):
    corps = construire_activite(
        P_15MIN,
        LUNDI,
        maintenant=maintenant,
        fabrique_connexion=_BASE_TROIS.fabrique(),
    )
    return {c["plage_horaire_id"]: c for c in corps["series"]}


_BASE_TROIS = _base_trois_creneaux()

# Slot 33 = 08:00-08:15. A 08:07 il est EN COURS, 32 est clos, 34 est futur.
MAINTENANT = dt.datetime(2026, 7, 13, 8, 7, 0)


def test_13_creneau_futur_reel_null_jamais_zero():
    par_slot = _series_a(MAINTENANT)
    futur = par_slot[34]
    assert futur["disponibilite_reel"] == DISPO_FUTUR
    # La ligne EXISTE en base avec 999, et l'API ne la sert pas : une periode
    # non commencee n'a pas de reel. Et surtout, ce n'est pas un zero.
    assert futur["reel"] is None
    # La prevision du futur, elle, reste visible : c'est tout l'objet du
    # dashboard.
    assert futur["prediction"] == 44.0


def test_14_creneau_en_cours_reel_partiel_marque():
    en_cours = _series_a(MAINTENANT)[33]
    assert en_cours["disponibilite_reel"] == DISPO_EN_COURS
    # Le reel partiel est conserve, mais explicitement marque comme tel : il ne
    # doit pas etre compare a la prevision comme un resultat final.
    assert en_cours["reel"] == 7


def test_15_creneau_termine_reel_definitif():
    clos = _series_a(MAINTENANT)[32]
    assert clos["disponibilite_reel"] == DISPO_CLOSE
    assert clos["reel"] == 50


def test_15b_bornes_de_disponibilite_exactes():
    """Les bornes sont fermees a gauche et ouvertes a droite : [debut, fin[."""
    # A 08:15:00 pile, le creneau 08:00-08:15 est CLOS (heure_fin <= now).
    assert _series_a(dt.datetime(2026, 7, 13, 8, 15, 0))[33]["disponibilite_reel"] == DISPO_CLOSE
    # A 08:00:00 pile, il vient de commencer.
    assert (
        _series_a(dt.datetime(2026, 7, 13, 8, 0, 0))[33]["disponibilite_reel"] == DISPO_EN_COURS
    )
    # A 07:59:59, il est encore futur.
    assert _series_a(dt.datetime(2026, 7, 13, 7, 59, 59))[33]["disponibilite_reel"] == DISPO_FUTUR


def test_15c_maille_jour_periode_est_la_journee():
    """A la maille jour, la periode couvre [date 00:00, lendemain 00:00[."""
    base = BaseDouble(reel=[ligne_reel(P_MM56, LUNDI, None, 4, niveau="jour")])
    fabrique = base.fabrique()

    en_journee = construire_activite(
        P_MM56, LUNDI, maintenant=dt.datetime(2026, 7, 13, 15, 0), fabrique_connexion=fabrique
    )
    assert en_journee["series"][0]["disponibilite_reel"] == DISPO_EN_COURS
    assert en_journee["series"][0]["reel"] == 4

    lendemain = construire_activite(
        P_MM56, LUNDI, maintenant=dt.datetime(2026, 7, 14, 0, 0), fabrique_connexion=fabrique
    )
    assert lendemain["series"][0]["disponibilite_reel"] == DISPO_CLOSE

    veille = construire_activite(
        P_MM56, LUNDI, maintenant=dt.datetime(2026, 7, 12, 23, 59), fabrique_connexion=fabrique
    )
    assert veille["series"][0]["disponibilite_reel"] == DISPO_FUTUR
    assert veille["series"][0]["reel"] is None


# ---------------------------------------------------------------------------
# 16 : jour ferie
# ---------------------------------------------------------------------------


def test_16_jour_ferie_type_jour_derive_du_calendrier():
    """`type_jour` est calcule pour la date, jamais fige a 'NORMAL'.

    Le profil FERIE doit etre servi, et le profil NORMAL du meme creneau ignore
    — c'est exactement le piege documente en section 7 du contrat de donnees.
    """
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, FERIE, 33, 4)],
        profils=[
            ligne_profil(P_15MIN, 33, 4, type_jour="NORMAL", moyen=100.0),
            ligne_profil(P_15MIN, 33, 4, type_jour="FERIE", moyen=5.0),
        ],
    )
    corps = appeler(base, produit_id=P_15MIN, date=FERIE).get_json()

    assert corps["contexte"]["type_jour"] == "FERIE"
    assert creneau(corps, 33)["profil"]["nb_transactions_moyen"] == 5.0


def test_16b_jour_normal_type_jour_normal():
    corps = appeler(BaseDouble(), produit_id=P_15MIN, date=LUNDI).get_json()
    assert corps["contexte"]["type_jour"] == "NORMAL"


def test_16c_type_jour_identique_a_celui_des_profils():
    """L'API ne redefinit pas les feries : meme fonction que le producteur.

    Si les deux definitions divergeaient, le `type_jour` demande a la lecture ne
    serait pas celui ecrit dans la table, et le profil des jours feries serait
    silencieusement perdu.
    """
    import pandas as pd

    from src.api.service_activite import type_jour
    from src.data.profils_produits import type_jour_des_dates

    dates = [FERIE, LUNDI, dt.date(2026, 1, 1), dt.date(2026, 8, 20)]
    attendu = type_jour_des_dates(pd.Series([pd.Timestamp(d) for d in dates])).tolist()
    assert [type_jour(d) for d in dates] == attendu


def test_16d_jour_semaine_convention_lundi_zero():
    for jour, attendu in [
        (dt.date(2026, 7, 13), 0),  # lundi
        (dt.date(2026, 7, 18), 5),  # samedi
        (dt.date(2026, 7, 19), 6),  # dimanche
    ]:
        corps = appeler(BaseDouble(), produit_id=P_15MIN, date=jour).get_json()
        assert corps["contexte"]["jour_semaine"] == attendu


# ---------------------------------------------------------------------------
# 17 a 19 : absences
# ---------------------------------------------------------------------------


def test_17_absence_de_profil_reste_un_trou():
    base = BaseDouble(reel=[ligne_reel(P_15MIN, LUNDI, 33, 12)], profils=[])
    corps = appeler(base, produit_id=P_15MIN, date=LUNDI).get_json()
    point = creneau(corps, 33)
    # Aucun profil n'est fabrique : ni zero, ni moyenne inventee.
    assert point["profil"] is None
    assert point["reel"] == 12


def test_18_absence_de_prevision_reste_un_trou():
    base = BaseDouble(reel=[ligne_reel(P_15MIN, LUNDI, 33, 12)], previsions=[])
    creneau = appeler(base, produit_id=P_15MIN, date=LUNDI).get_json()["series"][0]
    assert creneau["prediction"] is None
    assert creneau["statut"] is None
    assert creneau["message"] is None


@pytest.mark.parametrize(
    "statut",
    [
        "historique_insuffisant",
        "donnees_invalides",
        "features_invalides",
        "erreur_prediction",
        "produit_inconnu",
        "hors_perimetre",
    ],
)
def test_19_statuts_de_refus_conservent_message_et_null(statut):
    """Les six statuts de refus : prevision `null`, message conserve."""
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 12)],
        previsions=[
            ligne_prevision(
                P_15MIN, LUNDI, 33, None, statut=statut, message=f"motif {statut}"
            )
        ],
    )
    corps = appeler(base, produit_id=P_15MIN, date=LUNDI).get_json()
    point = creneau(corps, 33)
    assert point["prediction"] is None
    assert point["statut"] == statut
    # Le message du moteur est ce qu'il faut afficher, pas un « erreur » generique.
    assert point["message"] == f"motif {statut}"


def test_19b_historique_insuffisant_distinct_de_hors_perimetre():
    """Un amorcage incomplet n'est pas un produit non servi.

    Les deux ont `prediction: null` ; c'est `statut_perimetre` et `statut` qui
    les separent, et le dashboard doit pouvoir le faire sans deviner.
    """
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 12)],
        previsions=[
            ligne_prevision(
                P_15MIN, LUNDI, 33, None, statut="historique_insuffisant",
                message="90 jours requis, 12 disponibles",
            )
        ],
    )
    corps = appeler(base, produit_id=P_15MIN, date=LUNDI).get_json()
    assert corps["produit"]["statut_perimetre"] == "actif"
    assert creneau(corps, 33)["statut"] == "historique_insuffisant"

    hors = appeler(
        BaseDouble(reel=[ligne_reel(P_HORS, LUNDI, None, 1, niveau="jour")]),
        produit_id=P_HORS,
        date=LUNDI,
    ).get_json()
    assert hors["produit"]["statut_perimetre"] == "hors_perimetre"
    assert hors["series"][0]["statut"] is None


# ---------------------------------------------------------------------------
# 20 : aucune ecriture
# ---------------------------------------------------------------------------


def test_20_aucune_ecriture_dans_le_sql_emis():
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 12)],
        previsions=[ligne_prevision(P_15MIN, LUNDI, 33, 11.0)],
        profils=[ligne_profil(P_15MIN, 33, 0)],
    )
    assert appeler(base, produit_id=P_15MIN, date=LUNDI).status_code == 200

    assert base.sql_emis, "aucune requete emise : le test ne prouverait rien"
    for sql, _ in base.sql_emis:
        normalise = " ".join(sql.split()).upper()
        assert normalise.startswith("SELECT")
        for verbe in ("INSERT", "UPDATE", "DELETE", "MERGE", "TRUNCATE", "DROP", "ALTER"):
            assert verbe not in normalise


def test_20b_module_de_lecture_ne_contient_aucun_verbe_d_ecriture():
    """Controle sur le SOURCE, et pas seulement sur les requetes executees.

    Une requete d'ecriture jamais atteinte par les tests passerait le controle
    precedent. Celui-ci ferme le trou.
    """
    import inspect
    import re

    from src.api import lecture_dashboard

    source = inspect.getsource(lecture_dashboard)
    # La constante VERBES_ECRITURE et les commentaires citent les verbes : on
    # ne regarde que les chaines de requete effectivement construites.
    requetes = [
        v for n, v in vars(lecture_dashboard).items()
        if n.startswith("SQL_") and isinstance(v, str)
    ]
    assert requetes
    for requete in requetes:
        normalise = " ".join(requete.split()).upper()
        assert normalise.startswith("SELECT")
        for verbe in ("INSERT", "UPDATE", "DELETE", "MERGE"):
            assert not re.search(rf"\b{verbe}\b", normalise)
    assert "cursor.commit" not in source


# ---------------------------------------------------------------------------
# Les trois regles gelees de Classe 2, nommement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "produit_id, strategie, valeur",
    [(P_MM7, "mm7", 3.5), (P_MM56, "mm56", 8.25), (P_PAIE, "regle_paie", 1420.0)],
)
def test_classe2_previsions_jour(produit_id, strategie, valeur):
    """mm7 / mm56 / regle_paie rendent bien leur prevision journaliere.

    Ces trois lignes n'existent pas encore dans la base de developpement (aucune
    prevision de maille `jour` n'y est ecrite) : le double est le seul moyen de
    verifier que le chemin de lecture les servira quand elles y seront.
    """
    base = BaseDouble(
        reel=[ligne_reel(produit_id, LUNDI, None, 5, niveau="jour")],
        previsions=[ligne_prevision(produit_id, LUNDI, None, valeur, niveau="jour")],
        profils=[ligne_profil(produit_id, None, 0, niveau="jour")],
    )
    corps = appeler(base, produit_id=produit_id, date=LUNDI).get_json()

    assert corps["produit"]["strategie_code"] == strategie
    assert corps["produit"]["niveau_agregation"] == "jour"

    (jour,) = corps["series"]
    assert jour["prediction"] == valeur
    assert jour["statut"] == "ok"
    assert jour["plage_horaire_id"] is None


def test_prevision_sans_reel_reste_visible():
    """Une prevision pour un creneau non encore observe ne doit pas disparaitre."""
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 12)],
        previsions=[
            ligne_prevision(P_15MIN, LUNDI, 33, 11.0),
            ligne_prevision(P_15MIN, LUNDI, 90, 2.0),  # aucun reel pour ce slot
        ],
    )
    par_slot = {
        c["plage_horaire_id"]: c
        for c in appeler(base, produit_id=P_15MIN, date=LUNDI).get_json()["series"]
    }
    assert par_slot[90]["prediction"] == 2.0
    assert par_slot[90]["reel"] is None


# ---------------------------------------------------------------------------
# Divers : bornage SQL, fraicheur, endpoints annexes
# ---------------------------------------------------------------------------


def test_requetes_bornees_cote_sql():
    """Aucune table n'est lue en entier pour etre filtree ensuite en Python."""
    base = BaseDouble(reel=[ligne_reel(P_15MIN, LUNDI, 33, 1)])
    appeler(base, produit_id=P_15MIN, date=LUNDI)

    for sql, params in base.sql_emis:
        normalise = " ".join(sql.split()).upper()
        assert " WHERE " in normalise
        assert normalise.count("?") == len(params)
        if "BATCH_AGREGATION_ETAT" in normalise:
            # Table d etat : une ligne par flux, donc bornee sur `flux` et non
            # sur la cle des trois tables de series (P9-3b).
            assert "FLUX = ?" in normalise
            continue
        assert "NIVEAU_AGREGATION = ?" in normalise
        assert "PRODUIT_ID = ?" in normalise


def test_fraicheur_est_le_max_de_la_selection():
    recent = dt.datetime(2026, 7, 13, 10, 30)
    ancien = dt.datetime(2026, 7, 13, 8, 0)
    base = BaseDouble(
        reel=[
            ligne_reel(P_15MIN, LUNDI, 33, 1, maj=ancien),
            ligne_reel(P_15MIN, LUNDI, 34, 2, maj=recent),
        ],
        previsions=[ligne_prevision(P_15MIN, LUNDI, 33, 1.0, maj=ancien)],
    )
    fraicheur = appeler(base, produit_id=P_15MIN, date=LUNDI).get_json()["contexte"][
        "fraicheur"
    ]
    assert fraicheur["reel_derniere_maj"] == recent.isoformat()
    assert fraicheur["prediction_derniere_maj"] == ancien.isoformat()
    # Aucun profil lu : la fraicheur est absente, pas fabriquee.
    assert fraicheur["profil_derniere_maj"] is None


def test_aucun_resultat_rend_200_avec_une_journee_vide():
    """Une journee sans donnee n'est pas une erreur — mais elle reste lisible.

    Avant P9-3c, « lisible » voulait dire `series == []`. Depuis, la grille est
    rendue en entier et la journee vide devient 96 creneaux dont AUCUN ne porte
    de valeur : la base double n'a pas d'etat de batch, donc pas de watermark,
    donc rien n'est affirme traite et aucun `0` n'est fabrique. C'est la forme
    la plus severe de la regle « `null` reste `null` » — 96 occasions de se
    tromper, aucune prise.
    """
    reponse = appeler(BaseDouble(), produit_id=P_15MIN, date=LUNDI)
    assert reponse.status_code == 200
    corps = reponse.get_json()
    assert len(corps["series"]) == 96
    assert all(p["reel"] is None for p in corps["series"])
    assert all(p["prediction"] is None for p in corps["series"])
    assert all(p["profil"] is None for p in corps["series"])
    assert corps["produit"]["libelle"] == "CMI TO WALLET"


def test_erreur_sql_non_masquee_par_une_reponse_vide():
    """Une base injoignable doit se voir, pas se confondre avec « pas de donnee »."""

    class BaseCassee(BaseDouble):
        def fabrique(self):
            from contextlib import contextmanager

            @contextmanager
            def _connexion(base=None, autocommit=False):
                raise RuntimeError("SQL Server injoignable")
                yield  # pragma: no cover

            return _connexion

    reponse = appeler(BaseCassee(), produit_id=P_15MIN, date=LUNDI)
    assert reponse.status_code == 503
    corps = reponse.get_json()
    assert corps["erreur"]["code"] == "erreur_sql"
    assert "injoignable" in corps["erreur"]["message"]


def test_endpoint_sante():
    reponse = client(BaseDouble()).get("/api/sante")
    assert reponse.status_code == 200
    assert reponse.get_json()["lecture_seule"] is True


def test_endpoint_produits_expose_le_perimetre():
    """Le dashboard peuple son selecteur sans lire le YAML de routage."""
    corps = client(BaseDouble()).get("/api/produits").get_json()
    produits = corps["produits"]
    assert len(produits) == 46
    assert [p["produit_id"] for p in produits] == list(range(1, 47))

    par_id = {p["produit_id"]: p for p in produits}
    assert par_id[P_15MIN]["niveau_agregation"] == "15min"
    assert par_id[P_HEURE]["niveau_agregation"] == "heure"
    assert par_id[P_PAIE]["strategie_code"] == "regle_paie"
    assert par_id[P_HORS]["statut_perimetre"] == "hors_perimetre"
    # 13 produits a 15 min, 5 a l'heure, 3 regles gelees, 25 hors perimetre.
    assert sum(p["niveau_agregation"] == "15min" for p in produits) == 13
    assert sum(p["niveau_agregation"] == "heure" for p in produits) == 5
    assert sum(p["statut_perimetre"] == "hors_perimetre" for p in produits) == 25


def test_libelles_conserves_tels_quels():
    """Fautes historiques et espaces parasites compris."""
    produits = client(BaseDouble()).get("/api/produits").get_json()["produits"]
    libelles = {p["libelle"] for p in produits}
    # `Paiment facture` porte une faute historique, conservee telle quelle :
    # la corriger romprait la jointure avec le registre de routage.
    assert "Paiment facture" in libelles
    # La casse d'origine est preservee : `retrait` et `versement propre` sont
    # en minuscules dans le referentiel, ils ne sont ni capitalises ni embellis.
    assert {"retrait", "versement propre", "versement tiers"} <= libelles


def test_route_inconnue_rend_404_json():
    reponse = client(BaseDouble()).get("/api/inexistant")
    assert reponse.status_code == 404
    assert reponse.get_json()["erreur"]["code"] == "route_inconnue"


# ---------------------------------------------------------------------------
# Integration : SQL Server reel (section 19 de la specification)
# ---------------------------------------------------------------------------


def _base_reelle_joignable() -> bool:
    try:
        from database.connexion import connexion

        with connexion() as conn:
            conn.cursor().execute("SELECT 1").fetchall()
        return True
    except Exception:
        return False


sql_reel = pytest.mark.skipif(
    not _base_reelle_joignable(),
    reason="base MyWafacash_Dev injoignable — test d'integration ignore",
)


@sql_reel
def test_integration_sql_valide_sur_les_trois_tables():
    """Le SQL emis est reellement execute par SQL Server.

    C'est ce qu'un double ne peut pas prouver : il ne parse pas le T-SQL.
    """
    from src.api import lecture_dashboard

    date = dt.date(2026, 5, 1)
    assert isinstance(lecture_dashboard.lire_reel("15min", P_15MIN, date), list)
    assert isinstance(lecture_dashboard.lire_previsions("15min", P_15MIN, date), list)
    assert isinstance(lecture_dashboard.lire_profils("15min", P_15MIN, 4, "FERIE"), list)


@sql_reel
def test_integration_les_trois_mailles_repondent():
    app = creer_app()
    app.config.update(TESTING=True)
    cible = app.test_client()

    for produit_id, date, niveau in [
        (P_15MIN, "2026-05-01", "15min"),
        (P_HEURE, "2026-05-04", "heure"),
        (P_MM7, "2026-04-30", "jour"),
        (P_HORS, "2026-04-22", "jour"),
    ]:
        reponse = cible.get(f"/api/activite?produit_id={produit_id}&date={date}")
        assert reponse.status_code == 200, (produit_id, date)
        corps = reponse.get_json()
        assert corps["produit"]["niveau_agregation"] == niveau
        assert corps["series"], f"aucune donnee reelle pour {produit_id} au {date}"


@sql_reel
def test_integration_aucun_doublon_de_cle():
    """Les index uniques garantissent une ligne par cle : on le verifie."""
    app = creer_app()
    app.config.update(TESTING=True)
    corps = app.test_client().get(
        f"/api/activite?produit_id={P_15MIN}&date=2026-05-01"
    ).get_json()
    slots = [c["plage_horaire_id"] for c in corps["series"]]
    assert len(slots) == len(set(slots))


@sql_reel
def test_integration_aucune_ecriture_dans_la_base():
    """Les compteurs de lignes des trois tables sont inchanges apres appels."""
    from database.connexion import connexion

    tables = (
        "dbo.monitoring_activite_produits",
        "dbo.monitoring_predictions",
        "dbo.monitoring_profils_produits",
    )

    def compter():
        with connexion() as conn:
            curseur = conn.cursor()
            return {
                t: curseur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables
            }

    avant = compter()

    app = creer_app()
    app.config.update(TESTING=True)
    cible = app.test_client()
    for produit_id, date in [
        (P_15MIN, "2026-05-01"),
        (P_HEURE, "2026-05-04"),
        (P_PAIE, "2026-04-30"),
        (P_HORS, "2026-04-22"),
    ]:
        cible.get(f"/api/activite?produit_id={produit_id}&date={date}")

    assert compter() == avant
