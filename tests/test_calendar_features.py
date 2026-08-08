"""Tests des INDICATEURS calendaires dérivés — étape 5.4 du plan de travail.

Vérifie des dates connues de 2025 et 2026 : fériés civils, Ramadan, Aïd al-Fitr,
Aïd al-Adha, et les features de distance en jours
(`jours_avant`/`jours_apres_aid_fitr`/`_adha`).

ÉTAT : SUSPENDU. Ces tests visent l'API `CalendrierMaroc`, qui relève du
**feature engineering calendaire (étape 5.4)** et n'est pas encore implémentée.
`src/calendar/calendrier_maroc.py` ne couvre aujourd'hui que le chargement et
la validation du référentiel (étape 1.5), testés dans `tests/test_calendar.py`.

Le fichier est conservé tel quel : il constitue la spécification exécutable de
l'étape 5.4. Le `skip` de module tombera de lui-même quand `CalendrierMaroc`
existera.

Deux points à revoir à ce moment-là, le référentiel ayant été corrigé depuis
(voir `data/calendar/README.md`) :
- `test_conge_exceptionnel_23_mars_compte_comme_aid_fitr` : la ligne du
  2026-03-23 a été retirée, les volumes réels ne la soutiennent pas ;
- `test_mawlid_2025` : retenu à un seul jour, le 2025-09-05.
"""

import warnings

import pandas as pd
import pytest

calendrier_maroc = pytest.importorskip("src.calendar.calendrier_maroc")
CalendrierMaroc = getattr(calendrier_maroc, "CalendrierMaroc", None)
if CalendrierMaroc is None:
    pytest.skip(
        "CalendrierMaroc n'est pas encore implémenté (étape 5.4 du plan de travail).",
        allow_module_level=True,
    )


@pytest.fixture(scope="module")
def calendrier():
    return CalendrierMaroc()


def _bool(calendrier: CalendrierMaroc, methode: str, date: str) -> bool:
    resultat = getattr(calendrier, methode)(pd.Series(pd.to_datetime([date])))
    return bool(resultat.iloc[0])


class TestFeriesCivils:
    @pytest.mark.parametrize(
        "date",
        ["2026-01-01", "2026-01-11", "2026-01-14", "2026-05-01"],
    )
    def test_dates_civiles_connues_sont_feriees(self, calendrier, date):
        assert _bool(calendrier, "est_ferie", date) is True

    def test_date_quelconque_hors_ferie_nest_pas_feriee(self, calendrier):
        assert _bool(calendrier, "est_ferie", "2026-06-15") is False


class TestRamadan:
    def test_ramadan_vrai_sur_toute_la_periode_pas_seulement_un_jour(self, calendrier):
        # Ramadan 2026 : 19 février -> 19 mars.
        for date in ["2026-02-19", "2026-03-01", "2026-03-15", "2026-03-19"]:
            assert _bool(calendrier, "est_ramadan", date) is True, date

    def test_hors_ramadan_est_faux(self, calendrier):
        assert _bool(calendrier, "est_ramadan", "2026-02-18") is False
        assert _bool(calendrier, "est_ramadan", "2026-03-20") is False

    def test_ramadan_nest_pas_un_jour_ferie(self, calendrier):
        # Le Ramadan modifie les habitudes de consommation mais n'est pas un jour chômé.
        assert _bool(calendrier, "est_ferie", "2026-03-10") is False


class TestAidFitr:
    def test_2026_03_20_est_aid_fitr(self, calendrier):
        date = pd.Series(pd.to_datetime(["2026-03-20"]))
        assert bool(calendrier.est_aid_fitr(date).iloc[0]) is True
        assert calendrier.type_aid(date).iloc[0] == "fitr"

    def test_conge_exceptionnel_23_mars_compte_comme_aid_fitr(self, calendrier):
        assert _bool(calendrier, "est_aid_fitr", "2026-03-23") is True

    def test_type_aid_23_mars_vaut_fitr(self, calendrier):
        date = pd.Series(pd.to_datetime(["2026-03-23"]))
        assert calendrier.type_aid(date).iloc[0] == "fitr"

    def test_2026_03_20_est_ferie(self, calendrier):
        assert _bool(calendrier, "est_ferie", "2026-03-20") is True


class TestAidAdha:
    def test_2026_05_27_est_aid_adha(self, calendrier):
        date = pd.Series(pd.to_datetime(["2026-05-27"]))
        assert bool(calendrier.est_aid_adha(date).iloc[0]) is True
        assert calendrier.type_aid(date).iloc[0] == "adha"

    def test_2026_05_27_est_ferie(self, calendrier):
        assert _bool(calendrier, "est_ferie", "2026-05-27") is True


class TestNouvelAnHegirien:
    def test_2026_06_17_est_nouvel_an_hegirien(self, calendrier):
        assert _bool(calendrier, "est_nouvel_an_hegirien", "2026-06-17") is True

    def test_2026_06_17_est_ferie(self, calendrier):
        assert _bool(calendrier, "est_ferie", "2026-06-17") is True

    def test_2026_06_17_nest_pas_aid_adha(self, calendrier):
        """Le 1er Moharram est distinct de l'Aïd al-Adha (27 mai 2026), même
        si les deux sont dans le fichier 'religieux' — ne jamais les confondre."""
        assert _bool(calendrier, "est_aid_adha", "2026-06-17") is False
        date = pd.Series(pd.to_datetime(["2026-06-17"]))
        assert calendrier.type_aid(date).iloc[0] == "aucun"


class TestAidFitrEtAdhaJamaisFusionnes:
    @pytest.mark.parametrize("date", ["2026-03-20", "2026-03-23", "2026-05-27", "2026-06-15"])
    def test_fitr_et_adha_jamais_vrais_en_meme_temps(self, calendrier, date):
        d = pd.Series(pd.to_datetime([date]))
        est_fitr = bool(calendrier.est_aid_fitr(d).iloc[0])
        est_adha = bool(calendrier.est_aid_adha(d).iloc[0])
        assert not (est_fitr and est_adha)

    def test_type_aid_aucun_hors_periode_aid(self, calendrier):
        date = pd.Series(pd.to_datetime(["2026-06-15"]))
        assert calendrier.type_aid(date).iloc[0] == "aucun"


class TestDistanceAidFitr:
    def test_jours_avant_aid_fitr_dans_la_fenetre(self, calendrier):
        # 2026-03-17 est 3 jours avant le 2026-03-20 (date principale de l'Aid al-Fitr).
        date = pd.Series(pd.to_datetime(["2026-03-17"]))
        assert calendrier.jours_avant_aid_fitr(date).iloc[0] == 3
        assert pd.isna(calendrier.jours_apres_aid_fitr(date).iloc[0])

    def test_jours_apres_aid_fitr_dans_la_fenetre(self, calendrier):
        # 2026-03-22 est 2 jours apres le 2026-03-20.
        date = pd.Series(pd.to_datetime(["2026-03-22"]))
        assert calendrier.jours_apres_aid_fitr(date).iloc[0] == 2
        assert pd.isna(calendrier.jours_avant_aid_fitr(date).iloc[0])

    def test_jour_meme_de_aid_fitr_avant_et_apres_valent_zero(self, calendrier):
        date = pd.Series(pd.to_datetime(["2026-03-20"]))
        assert calendrier.jours_avant_aid_fitr(date).iloc[0] == 0
        assert calendrier.jours_apres_aid_fitr(date).iloc[0] == 0

    def test_hors_fenetre_par_defaut_vaut_nan(self, calendrier):
        # 2026-03-01 est a 19 jours du 20 mars : hors de la fenetre par defaut (+/- 7 jours).
        date = pd.Series(pd.to_datetime(["2026-03-01"]))
        assert pd.isna(calendrier.jours_avant_aid_fitr(date).iloc[0])
        assert pd.isna(calendrier.jours_apres_aid_fitr(date).iloc[0])

    def test_fenetre_parametrable(self, calendrier):
        # Avec une fenetre de 20 jours, le 2026-03-01 (19 jours avant) devient valide.
        date = pd.Series(pd.to_datetime(["2026-03-01"]))
        assert calendrier.jours_avant_aid_fitr(date, fenetre=20).iloc[0] == 19

    def test_valeur_hors_fenetre_configurable_a_zero(self, calendrier):
        date = pd.Series(pd.to_datetime(["2026-01-01"]))
        assert calendrier.jours_avant_aid_fitr(date, valeur_hors_fenetre=0).iloc[0] == 0


class TestAnnee2025:
    """Le référentiel ne couvrait que 2026 alors que le dataset réel démarre
    au 2025-01-01 : toutes les fêtes mobiles étaient à False sur la première
    moitié des données. Ces tests verrouillent la complétion."""

    @pytest.mark.parametrize("date", ["2025-03-02", "2025-03-15", "2025-03-30"])
    def test_ramadan_2025(self, calendrier, date):
        assert _bool(calendrier, "est_ramadan", date) is True

    @pytest.mark.parametrize("date", ["2025-03-01", "2025-03-31"])
    def test_hors_ramadan_2025(self, calendrier, date):
        assert _bool(calendrier, "est_ramadan", date) is False

    @pytest.mark.parametrize("date", ["2025-03-31", "2025-04-01"])
    def test_aid_fitr_2025_dure_deux_jours(self, calendrier, date):
        assert _bool(calendrier, "est_aid_fitr", date) is True
        assert _bool(calendrier, "est_ferie", date) is True

    @pytest.mark.parametrize("date", ["2025-06-07", "2025-06-08"])
    def test_aid_adha_2025_dure_deux_jours(self, calendrier, date):
        assert _bool(calendrier, "est_aid_adha", date) is True
        assert _bool(calendrier, "est_ferie", date) is True

    def test_nouvel_an_hegirien_2025(self, calendrier):
        assert _bool(calendrier, "est_nouvel_an_hegirien", "2025-06-27") is True
        assert _bool(calendrier, "est_ferie", "2025-06-27") is True

    def test_mawlid_2025(self, calendrier):
        assert _bool(calendrier, "est_mawlid", "2025-09-05") is True
        assert _bool(calendrier, "est_ferie", "2025-09-05") is True

    def test_aid_adha_2026_dure_aussi_deux_jours(self, calendrier):
        """Le référentiel 2026 déclarait un seul jour ; les données en montrent deux."""
        assert _bool(calendrier, "est_aid_adha", "2026-05-28") is True

    def test_distances_calculees_sur_lancre_2025(self, calendrier):
        """Une ancre 2025 existe désormais : les distances ne pointent plus vers 2026."""
        dates = pd.Series(pd.to_datetime(["2025-03-28", "2025-04-03"]))
        assert calendrier.jours_avant_aid_fitr(dates).iloc[0] == 3
        assert calendrier.jours_apres_aid_fitr(dates).iloc[1] == 3


class TestCouvertureReferentiel:
    def test_annee_absente_declenche_un_avertissement(self, calendrier):
        with pytest.warns(UserWarning, match="Référentiel des fériés religieux incomplet"):
            calendrier.verifier_couverture(pd.Series(pd.to_datetime(["2024-05-01"])))

    def test_annees_couvertes_nemettent_rien(self, calendrier):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            calendrier.verifier_couverture(pd.Series(pd.to_datetime(["2025-06-01", "2026-06-01"])))
