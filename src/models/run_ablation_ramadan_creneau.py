"""Ablation ciblee : interaction RAMADAN x CRENEAU, mailles 15 min et heure.

    python -m src.models.run_ablation_ramadan_creneau
    python -m src.models.run_ablation_ramadan_creneau --mailles 15min

LA QUESTION, UNIQUE
-------------------
L'EDA a etabli que le Ramadan ne deplace pas seulement le NIVEAU d'activite : il
deforme la FORME du profil intra-journalier. Le ratio de profil mesure varie
d'environ 0,09 a 3,82 selon le creneau — certains creneaux s'effondrent, d'autres
plus que triplent.

Le niveau Ramadan est deja represente (``est_ramadan``, ``jour_de_ramadan``,
``part_de_ramadan``, ``derniere_semaine_ramadan``). Le creneau est deja
represente (``creneau``, ``creneau_sin``, ``creneau_cos``). Ce que le jeu de
variables ne porte PAS, c'est leur INTERACTION : rien ne dit au modele que le
creneau 30 pendant le Ramadan n'est pas le creneau 30 ordinaire.

**Hypothese testee :** rendre cette interaction EXPLICITE fournit a LightGBM une
information qu'il doit actuellement reconstruire indirectement.

CE QUE CETTE EXPERIENCE N'EST PAS
---------------------------------
Ce n'est ni l'ablation ``delta_*`` (retard de phase, differences dimensionnees),
ni l'ablation ``ratio_*`` (niveau relatif, quotients sans dimension). Ces deux-la
derivaient toutes leurs variables des LAGS et des MOYENNES — le canal que leurs
conclusions ont declare sature.

La variable testee ici n'appartient pas a ce canal : elle est **purement
calendaire**, construite sans aucune observation de la cible. C'est la
difference qui justifie de poser la question une troisieme fois.

LA DEFINITION RETENUE, ET POURQUOI
----------------------------------
``creneau`` est une variable ORDINALE (1 a 96 a 15 min, 0 a 23 a l'heure), et non
une categorielle : ``modele_lgbm.colonnes_categorielles`` ne declare que
``produit`` et ``regime_tarifaire``. Un produit ``est_ramadan * creneau`` serait
donc arbitraire — il ferait du creneau 96 une valeur « 96 fois plus Ramadan » que
le creneau 1, ce qui n'a aucun sens.

La representation coherente avec ce pipeline est un CRENEAU CONDITIONNEL SIGNE,
une seule variable ordinale ou les deux regimes occupent des plages DISJOINTES :

    creneau_ramadan = creneau                 si est_ramadan == 0
                      creneau + PERIODE       si est_ramadan == 1

soit 1..96 hors Ramadan et 97..192 pendant, a la maille 15 min.

Trois proprietes la recommandent :

1. **Elle exprime exactement l'hypothese.** Deux seuils suffisent a un arbre pour
   isoler n'importe quel rectangle (Ramadan, plage de creneaux) — c'est la
   definition de « position dans le cycle journalier CONDITIONNELLEMENT au
   Ramadan ».
2. **Elle ne detruit rien.** ``creneau`` et ``est_ramadan`` restent presents et
   inchanges ; la nouvelle variable s'ajoute, elle ne remplace pas.
3. **Elle est purement calendaire.** Elle ne depend que de l'horodatage et du
   referentiel des periodes de Ramadan, tous deux connus a l'avance.

UNE SEULE definition est testee, conformement au protocole. Les alternatives
ecartees — produit numerique, one-hot 96x2, interaction sur les composantes
sin/cos — sont documentees dans le rapport.

LE PROTOCOLE, INCHANGE
----------------------
Meme chargement, memes fenetres a origine glissante
(``run_backtest_objectifs``), meme perimetre par maille, meme graine 42, memes
hyperparametres (verifie par :func:`verifier_isolation`), ``objective: poisson``,
meme plafond d'iterations, meme arret anticipe, meme module de metriques, meme
denominateur de MASE. Aucun appel a Optuna, aucun changement de modele.

LA LIMITE STRUCTURELLE, ANNONCEE D'EMBLEE
-----------------------------------------
**Seules 2 des 11 fenetres contiennent du Ramadan en validation** — la 8 (4
jours) et la 9 (25 jours). Sur les 9 autres, ``est_ramadan`` vaut 0 partout en
validation : la variable y est CONSTANTE et l'hypothese n'y est pas testable.

La moyenne 11 fenetres est donc mecaniquement diluee : elle regresse vers zero
quelle que soit la verite. Elle est calculee — le protocole l'exige, et c'est ce
qui rend l'experience comparable a ``delta_*`` et ``ratio_*`` — mais le verdict
s'appuie sur la VENTILATION RAMADAN / HORS RAMADAN et sur les fenetres 8 et 9.
:func:`couverture_ramadan` chiffre cette limite avant tout apprentissage.

LE TEST RESTE SCELLE
--------------------
``charger_test`` n'est jamais appele. ``_verifier_hors_test`` s'applique au
developpement, au jeu de travail, puis a l'entrainement et a la validation de
CHAQUE fenetre de CHAQUE configuration.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import fixer_graines, load_config, maille_du_produit
from src.evaluation import metrics
from src.features.temporal_features import PERIODE_INTRA_JOURNALIERE
from src.models import baseline as bl
from src.models import data_preparation as prep
from src.models import lightgbm_model as lgbm
from src.models.run_backtest_objectifs import (
    JOURS_TRAIN_MINIMUM,
    JOURS_VALIDATION,
    PAS_JOURS,
    _verifier_anteriorite,
    _verifier_hors_test,
    fenetres_se_chevauchent,
    generer_fenetres,
    indices_de_la_fenetre,
    verifier_disponibilite_variables,
)

logger = logging.getLogger(__name__)

# La maille JOUR est volontairement absente. `PERIODE_INTRA_JOURNALIERE["jour"]`
# vaut None : il n'y a pas de creneau intra-journalier au jour, donc pas
# d'interaction Ramadan x creneau a construire. La tester supposerait d'inventer
# une substitution, ce que le protocole interdit explicitement.
MAILLES = ("15min", "heure")

REFERENCE = "A"
VARIANTE = "B"
CONFIGURATIONS = (REFERENCE, VARIANTE)

LIBELLES = {
    "A": "Baseline — variables actuelles",
    "B": "Baseline + interaction Ramadan x creneau",
}

# Nom UNIQUE de la variable ajoutee. Source unique pour la construction, les
# garde-fous, les tests et le rapport.
INTERACTION = "creneau_ramadan"

# Colonnes SOURCES de l'interaction. Toutes deux purement calendaires.
SOURCE_CRENEAU = "creneau"
SOURCE_RAMADAN = "est_ramadan"

# Zone morte du verdict par produit, en pourcentage (D-026), identique aux
# etapes 8.5, 10 et 12 et aux ablations precedentes.
ZONE_MORTE_PCT = 2.0

# En deca de ce gain relatif, le signal est presente comme MODESTE et non comme
# une amelioration. Regle pratique du projet, pas un test statistique.
SEUIL_MODESTE_PCT = 2.0

METRIQUES = ("mae", "mase", "rmsse", "rmse", "biais", "deviance_poisson")

DOSSIER = Path("data/processed")
CHEMIN_RESULTATS = DOSSIER / "ablation_ramadan_creneau.parquet"
CHEMIN_GLOBAL = DOSSIER / "ablation_ramadan_creneau_global.csv"
CHEMIN_PAR_FENETRE = DOSSIER / "ablation_ramadan_creneau_par_fenetre.csv"
CHEMIN_PAR_PRODUIT = DOSSIER / "ablation_ramadan_creneau_par_produit.csv"
CHEMIN_DETAIL = DOSSIER / "ablation_ramadan_creneau_detail.csv"
CHEMIN_ENTRAINEMENTS = DOSSIER / "ablation_ramadan_creneau_entrainements.csv"
CHEMIN_IMPORTANCES = DOSSIER / "ablation_ramadan_creneau_importances.csv"
CHEMIN_COUVERTURE = DOSSIER / "ablation_ramadan_creneau_couverture.csv"
CHEMIN_REGIME = DOSSIER / "ablation_ramadan_creneau_par_regime.csv"
CHEMIN_PAR_CRENEAU = DOSSIER / "ablation_ramadan_creneau_par_creneau.csv"
CHEMIN_REDONDANCE = DOSSIER / "ablation_ramadan_creneau_redondance.csv"
CHEMIN_RAPPORT = Path("reports/ablation_ramadan_creneau.md")


# --- Construction de l'interaction ----------------------------------------------


def periode_de_la_maille(maille: str) -> int:
    """Nombre de creneaux d'une journee, a la maille demandee.

    C'est le DECALAGE applique aux creneaux de Ramadan. Il vient de
    ``temporal_features.PERIODE_INTRA_JOURNALIERE`` et n'est jamais redefini
    ici : les deux modules doivent parler de la meme grille.
    """
    periode = PERIODE_INTRA_JOURNALIERE[maille]
    if periode is None:
        raise ValueError(
            f"La maille {maille!r} n'a pas de creneau intra-journalier : "
            "l'interaction Ramadan x creneau n'y est pas definie."
        )
    return int(periode)


def construire_interaction(
    creneau: pd.Series, est_ramadan: pd.Series, maille: str
) -> pd.Series:
    """Creneau CONDITIONNEL au regime Ramadan, en une seule variable ordinale.

    .. code-block:: text

        est_ramadan == 0  ->  creneau
        est_ramadan == 1  ->  creneau + PERIODE

    Les deux regimes occupent des plages DISJOINTES (1..96 et 97..192 a 15 min).
    Un arbre isole donc n'importe quel couple (regime, plage de creneaux) avec
    deux seuils, ce qui est exactement l'information que l'hypothese reclame.

    **Fonction pure de deux colonnes calendaires.** Elle ne lit ni la cible, ni
    les decalages, ni les moyennes, ni aucune statistique du lot ou du produit.
    Elle donne donc le meme resultat sur le panel complet, sur un sous-ensemble,
    et sur une ligne unique — propriete exigee au meme titre que pour l'encodage
    cyclique corrige, et verrouillee par test.

    ``est_ramadan`` est un indicateur 0/1 pose par le referentiel calendaire.
    Toute valeur non nulle est traitee comme « Ramadan » ; la comparaison est
    faite explicitement pour ne dependre d'aucun dtype.
    """
    periode = periode_de_la_maille(maille)
    base = creneau.astype("int32")
    dans_ramadan = est_ramadan.fillna(0).astype("int32") != 0
    return (base + dans_ramadan.astype("int32") * periode).astype("int16")


def ajouter_interaction(
    travail: pd.DataFrame, maille: str, actif: bool = True
) -> pd.DataFrame:
    """Ajoute l'interaction sur une COPIE du jeu de travail.

    ``actif=False`` renvoie le jeu inchange : c'est la configuration A, qui passe
    par la MEME fonction que B pour que le chemin de code soit commun.

    Aucune variable existante n'est retiree ni modifiee. Ni ``features_*.parquet``
    ni le pipeline de variables ne sont touches : l'ajout est en memoire.
    """
    if not actif:
        return travail

    manquantes = [
        c for c in (SOURCE_CRENEAU, SOURCE_RAMADAN) if c not in travail.columns
    ]
    if manquantes:
        raise KeyError(
            f"Variables sources absentes du jeu de travail ({maille}) : {manquantes}. "
            "L'interaction Ramadan x creneau ne peut pas etre construite."
        )

    enrichi = travail.copy()
    enrichi[INTERACTION] = construire_interaction(
        enrichi[SOURCE_CRENEAU], enrichi[SOURCE_RAMADAN], maille
    )
    return enrichi


# --- Garde-fous : construction ---------------------------------------------------


def verifier_definition(travail: pd.DataFrame, maille: str) -> pd.DataFrame:
    """L'interaction vaut-elle exactement sa definition annoncee ?

    Trois exigences, toutes verifiees ligne a ligne :

    1. hors Ramadan, l'interaction vaut EXACTEMENT le creneau ;
    2. pendant le Ramadan, elle vaut EXACTEMENT le creneau + periode ;
    3. les deux plages sont DISJOINTES — aucune valeur ne peut appartenir aux
       deux regimes, sans quoi la variable serait ambigue et l'arbre ne pourrait
       pas les separer.
    """
    periode = periode_de_la_maille(maille)
    enrichi = ajouter_interaction(travail, maille)

    obtenu = enrichi[INTERACTION].astype("int64")
    creneau = enrichi[SOURCE_CRENEAU].astype("int64")
    ramadan = enrichi[SOURCE_RAMADAN].fillna(0).astype("int64") != 0

    attendu = creneau + ramadan.astype("int64") * periode
    if not np.array_equal(obtenu.to_numpy(), attendu.to_numpy()):
        n = int((obtenu != attendu).sum())
        raise AssertionError(
            f"{INTERACTION} ne vaut pas sa definition sur {n} lignes."
        )

    hors = obtenu[~ramadan]
    dedans = obtenu[ramadan]
    if len(hors) and len(dedans) and int(hors.max()) >= int(dedans.min()):
        raise AssertionError(
            f"Les plages se chevauchent : hors Ramadan monte a {int(hors.max())}, "
            f"Ramadan commence a {int(dedans.min())}. La variable serait ambigue."
        )

    return pd.DataFrame([{
        "maille": maille,
        "variable": INTERACTION,
        "formule": f"{SOURCE_CRENEAU} + {periode} * ({SOURCE_RAMADAN} != 0)",
        "periode": periode,
        "conforme": True,
        "n_lignes": int(len(obtenu)),
        "n_lignes_ramadan": int(ramadan.sum()),
        "part_ramadan_pct": round(100 * float(ramadan.mean()), 4),
        "min_hors_ramadan": int(hors.min()) if len(hors) else np.nan,
        "max_hors_ramadan": int(hors.max()) if len(hors) else np.nan,
        "min_ramadan": int(dedans.min()) if len(dedans) else np.nan,
        "max_ramadan": int(dedans.max()) if len(dedans) else np.nan,
        "plages_disjointes": True,
        "n_modalites": int(obtenu.nunique()),
        "aucun_manquant": bool(enrichi[INTERACTION].notna().all()),
    }])


def verifier_determinisme(travail: pd.DataFrame, maille: str) -> pd.DataFrame:
    """Memes (Ramadan, creneau) -> meme representation. Toujours.

    Deux controles symetriques, exiges au paragraphe 9 du protocole :

    * **determinisme** — le couple (est_ramadan, creneau) determine entierement
      l'interaction : aucun couple ne doit porter deux valeurs differentes ;
    * **sensibilite** — changer SEULEMENT le Ramadan change l'interaction, et
      changer SEULEMENT le creneau la change aussi. Une variable deterministe
      mais insensible serait une constante deguisee.
    """
    enrichi = ajouter_interaction(travail, maille)
    cles = enrichi.groupby(
        [SOURCE_RAMADAN, SOURCE_CRENEAU], observed=True
    )[INTERACTION].nunique()
    ambigus = int((cles > 1).sum())
    if ambigus:
        raise AssertionError(
            f"{ambigus} couple(s) (ramadan, creneau) portent plusieurs valeurs "
            f"de {INTERACTION} : la representation n'est pas deterministe."
        )

    # SENSIBILITE. On rejoue la construction sur un jeu synthetique qui balaie
    # les deux regimes pour tous les creneaux : c'est le seul moyen de tester le
    # basculement de Ramadan sur des creneaux qui n'ont jamais connu de Ramadan
    # dans les donnees reelles.
    periode = periode_de_la_maille(maille)
    origine = 1 if maille == "15min" else 0
    grille = pd.DataFrame({
        SOURCE_CRENEAU: np.tile(np.arange(origine, origine + periode), 2),
        SOURCE_RAMADAN: np.repeat([0, 1], periode),
    })
    valeurs = construire_interaction(
        grille[SOURCE_CRENEAU], grille[SOURCE_RAMADAN], maille
    )
    hors = valeurs[grille[SOURCE_RAMADAN] == 0].to_numpy()
    dedans = valeurs[grille[SOURCE_RAMADAN] == 1].to_numpy()

    if np.array_equal(hors, dedans):
        raise AssertionError(
            "Basculer Ramadan ne change jamais l'interaction : elle ne porte "
            "aucune information de regime."
        )
    if len(np.unique(hors)) != periode:
        raise AssertionError(
            "Changer le creneau ne change pas toujours l'interaction hors "
            "Ramadan : des creneaux distincts sont confondus."
        )
    if len(np.unique(dedans)) != periode:
        raise AssertionError(
            "Changer le creneau ne change pas toujours l'interaction pendant "
            "le Ramadan : des creneaux distincts sont confondus."
        )

    return pd.DataFrame([{
        "maille": maille,
        "variable": INTERACTION,
        "controle": "determinisme et sensibilite",
        "n_couples_ramadan_creneau": int(len(cles)),
        "n_couples_ambigus": ambigus,
        "creneaux_distincts_hors_ramadan": int(len(np.unique(hors))),
        "creneaux_distincts_en_ramadan": int(len(np.unique(dedans))),
        "bascule_ramadan_change_la_valeur": True,
        "conforme": True,
    }])


def verifier_independance_batch(travail: pd.DataFrame, maille: str) -> pd.DataFrame:
    """L'interaction est-elle une fonction pure, insensible au LOT ?

    C'est le controle qui avait manque a l'encodage cyclique initial, dont
    l'origine etait lue dans le lot (``valeurs.min()``). Le defaut ne se
    manifestait qu'au service, jamais a l'entrainement.

    Six lots sont compares au calcul sur le panel complet, comme exige au
    paragraphe 11 : sous-ensemble aleatoire, matin seul, apres-midi seul, un seul
    creneau, une seule ligne, et un seul produit. Pour chaque ligne commune, la
    valeur doit etre IDENTIQUE — pas « proche », identique.
    """
    complet = ajouter_interaction(travail, maille)
    reference = complet[INTERACTION]
    periode = periode_de_la_maille(maille)
    milieu = periode // 2

    lots: dict[str, pd.DataFrame] = {
        "sous_ensemble_aleatoire": travail.sample(
            n=min(5000, len(travail)), random_state=42
        ),
        "matin_seul": travail[travail[SOURCE_CRENEAU] < milieu],
        "apres_midi_seul": travail[travail[SOURCE_CRENEAU] >= milieu],
        "un_seul_creneau": travail[
            travail[SOURCE_CRENEAU] == travail[SOURCE_CRENEAU].iloc[0]
        ],
        "une_seule_ligne": travail.iloc[[0]],
        "un_seul_produit": travail[travail["produit"] == travail["produit"].iloc[0]],
    }

    lignes = []
    for nom, lot in lots.items():
        if lot.empty:
            continue
        recalcule = ajouter_interaction(lot, maille)[INTERACTION]
        attendu = reference.loc[recalcule.index]
        if not np.array_equal(recalcule.to_numpy(), attendu.to_numpy()):
            n = int((recalcule != attendu).sum())
            raise AssertionError(
                f"DEPENDANCE AU LOT : sur le lot {nom!r}, {INTERACTION} differe "
                f"du calcul sur panel complet pour {n} lignes. La construction "
                "utilise une statistique du lot."
            )
        lignes.append({
            "maille": maille,
            "variable": INTERACTION,
            "lot": nom,
            "n_lignes": int(len(recalcule)),
            "identique_au_panel_complet": True,
        })
    return pd.DataFrame(lignes)


def verifier_independance_produit(travail: pd.DataFrame, maille: str) -> pd.DataFrame:
    """Meme instant, meme regime -> meme interaction, quel que soit le PRODUIT.

    Exige au paragraphe 10. L'interaction est calendaire : elle ne doit dependre
    ni du produit, ni de son volume, ni de ses observations. Deux controles :

    1. pour chaque (date, creneau), tous les produits presents portent la MEME
       valeur ;
    2. **retirer des produits du lot** ne change la valeur d'aucun produit
       restant.
    """
    enrichi = ajouter_interaction(travail, maille)

    par_instant = enrichi.groupby(
        ["date", SOURCE_CRENEAU], observed=True
    )[INTERACTION].nunique()
    divergents = int((par_instant > 1).sum())
    if divergents:
        raise AssertionError(
            f"{divergents} instant(s) portent plusieurs valeurs de {INTERACTION} "
            "selon le produit : l'interaction depend du produit."
        )

    # Retrait de la moitie des produits : les restants ne doivent pas bouger.
    produits = sorted(travail["produit"].astype(str).unique())
    gardes = set(produits[: max(1, len(produits) // 2)])
    reduit = travail[travail["produit"].astype(str).isin(gardes)]
    recalcule = ajouter_interaction(reduit, maille)[INTERACTION]
    attendu = enrichi[INTERACTION].loc[recalcule.index]
    if not np.array_equal(recalcule.to_numpy(), attendu.to_numpy()):
        raise AssertionError(
            "Retirer des produits du lot modifie l'interaction des produits "
            "restants : la construction n'est pas isolee par produit."
        )

    return pd.DataFrame([{
        "maille": maille,
        "variable": INTERACTION,
        "controle": "isolation produit",
        "n_instants": int(len(par_instant)),
        "n_instants_divergents": divergents,
        "n_produits_total": len(produits),
        "n_produits_conserves": len(gardes),
        "valeurs_inchangees_apres_retrait": True,
        "conforme": True,
    }])


def verifier_non_fuite(travail: pd.DataFrame, maille: str) -> pd.DataFrame:
    """L'interaction est-elle PUREMENT calendaire, sans aucune trace de la cible ?

    C'est le controle central des paragraphes 8 et 12, et il est ici plus simple
    et plus fort que pour les ablations precedentes : l'interaction ne lit
    AUCUNE colonne derivee de la cible. La preuve est directe.

    Quatre controles :

    1. **Modifier toute la cible** — y compris ``y(t)`` et ``y(t+1)`` — ne change
       AUCUNE valeur de l'interaction ;
    2. **Troncature** — reconstruire sur un historique tronque a T laisse les
       valeurs anterieures a T identiques ;
    3. **Disponibilite a l'avance** — la valeur ne depend que de la date et du
       creneau, tous deux connus au moment de predire ``y(t+1)`` ;
    4. **Correlation** — l'interaction n'est pas nettement plus correlee a la
       cible future qu'a la cible courante.
    """
    lignes = []
    reference = ajouter_interaction(travail, maille)[INTERACTION]

    # (1) LA CIBLE EST DETRUITE. On remplace `nb_transactions` par du bruit :
    # une variable qui la lirait, directement ou via un lag, changerait de
    # valeur. L'interaction ne doit pas bouger d'un bit.
    saccage = travail.copy()
    generateur = np.random.default_rng(1234)
    saccage["nb_transactions"] = generateur.integers(
        0, 10_000, size=len(saccage)
    ).astype("float64")
    for colonne in saccage.columns:
        if colonne.startswith(("lag_", "moy_", "ect_", "pred_")):
            saccage[colonne] = generateur.normal(size=len(saccage))
    apres = ajouter_interaction(saccage, maille)[INTERACTION]
    if not np.array_equal(reference.to_numpy(), apres.to_numpy()):
        n = int((reference != apres).sum())
        raise AssertionError(
            f"FUITE DETECTEE : detruire la cible et toutes les variables qui en "
            f"derivent change {INTERACTION} sur {n} lignes."
        )
    lignes.append({
        "maille": maille, "variable": INTERACTION,
        "controle": "cible et derivees randomisees",
        "n_lignes_comparees": int(len(reference)), "conforme": True,
    })

    # (2) TRONCATURE.
    dates = pd.to_datetime(travail["date"])
    coupure = dates.quantile(0.7)
    tronque = ajouter_interaction(travail[dates < coupure], maille)[INTERACTION]
    avant = reference[dates < coupure]
    if not np.array_equal(avant.to_numpy(), tronque.to_numpy()):
        raise AssertionError(
            f"FUITE DETECTEE : {INTERACTION} change sur des lignes passees quand "
            f"l'historique est tronque a {coupure.date()}."
        )
    lignes.append({
        "maille": maille, "variable": INTERACTION, "controle": "troncature",
        "date_coupure": str(coupure.date()),
        "n_lignes_comparees": int(len(avant)), "conforme": True,
    })

    # (3) DISPONIBILITE A L'AVANCE. La valeur de t+1 se calcule a partir du seul
    # calendrier de t+1, sans lire aucune ligne posterieure a t.
    colonnes_calendaires = [SOURCE_CRENEAU, SOURCE_RAMADAN]
    depend_du_passe_seulement = all(
        not colonne.startswith(("lag_", "moy_", "ect_", "pred_"))
        and colonne != "nb_transactions"
        for colonne in colonnes_calendaires
    )
    if not depend_du_passe_seulement:
        raise AssertionError(
            "L'interaction lit une colonne derivee de la cible : elle n'est pas "
            "disponible a l'avance."
        )
    lignes.append({
        "maille": maille, "variable": INTERACTION,
        "controle": "disponibilite a l'avance",
        "sources": ", ".join(colonnes_calendaires), "conforme": True,
    })

    # (4) CORRELATION FUTUR / PRESENT.
    if {"nb_transactions", "produit"} <= set(travail.columns):
        enrichi = ajouter_interaction(travail, maille)
        futur = enrichi.groupby("produit", observed=True)["nb_transactions"].shift(-1)
        present = enrichi["nb_transactions"].astype("float64")
        serie = enrichi[INTERACTION].astype("float64")
        valides = serie.notna() & futur.notna() & present.notna()
        if valides.sum() >= 50:
            vers_futur = serie[valides].corr(futur[valides].astype("float64"))
            vers_present = serie[valides].corr(present[valides])
            if (
                np.isfinite(vers_futur) and np.isfinite(vers_present)
                and vers_futur > vers_present + 0.10
            ):
                raise AssertionError(
                    f"FUITE DETECTEE : {INTERACTION} est plus correlee a la cible "
                    f"FUTURE ({vers_futur:.3f}) qu'a la courante ({vers_present:.3f})."
                )
            lignes.append({
                "maille": maille, "variable": INTERACTION,
                "controle": "correlation futur/present",
                "correlation_futur": round(float(vers_futur), 4),
                "correlation_present": round(float(vers_present), 4),
                "conforme": True,
            })

    logger.info(
        "[%s] Non-fuite verifiee : %d controles passes.", maille, len(lignes)
    )
    return pd.DataFrame(lignes)


def verifier_isolation(
    config: dict, travail: pd.DataFrame, maille: str
) -> pd.DataFrame:
    """Seule l'interaction doit differer entre A et B.

    Deux controles :

    1. **Hyperparametres** — le dictionnaire transmis a LightGBM doit etre
       rigoureusement identique pour A et B ;
    2. **Colonnes** — B doit contenir TOUTES les colonnes de A, plus la seule
       interaction, et rien d'autre.
    """
    parametres_reference = lgbm.parametres_lgbm(config, maille)
    colonnes_reference = set(lgbm.colonnes_explicatives(travail, config))

    lignes = []
    for nom in CONFIGURATIONS:
        enrichi = ajouter_interaction(travail, maille, actif=(nom == VARIANTE))
        colonnes = set(lgbm.colonnes_explicatives(enrichi, config))
        parametres = lgbm.parametres_lgbm(config, maille)

        differences = {
            cle for cle in set(parametres) | set(parametres_reference)
            if parametres.get(cle) != parametres_reference.get(cle)
        }
        if differences:
            raise AssertionError(
                f"Configuration {nom} ({maille}) : hyperparametres divergents "
                f"{sorted(differences)}."
            )

        retirees = colonnes_reference - colonnes
        if retirees:
            raise AssertionError(
                f"Configuration {nom} ({maille}) : variables RETIREES "
                f"{sorted(retirees)}. Le protocole interdit toute suppression."
            )
        attendus = {INTERACTION} if nom == VARIANTE else set()
        inattendues = colonnes - colonnes_reference - attendus
        if inattendues:
            raise AssertionError(
                f"Configuration {nom} ({maille}) : variables inattendues "
                f"{sorted(inattendues)}."
            )
        absentes = attendus - colonnes
        if absentes:
            raise AssertionError(
                f"Configuration {nom} ({maille}) : interaction attendue absente."
            )

        # Les valeurs des variables EXISTANTES doivent etre inchangees, bit a bit.
        #
        # `Series.equals` est le bon outil ici, et non `np.array_equal` : il
        # traite deux NA de meme position comme EGAUX, ce que la comparaison
        # flottante ne fait pas (NaN != NaN). Les colonnes de decalages et de
        # moyennes sont pleines de manquants legitimes — les comparer avec
        # `array_equal` signalerait une modification a chaque NA, c'est-a-dire
        # un faux positif systematique.
        for colonne in sorted(colonnes_reference):
            gauche = travail[colonne]
            droite = enrichi[colonne]
            if isinstance(gauche.dtype, pd.CategoricalDtype):
                identique = gauche.astype(str).equals(droite.astype(str))
            else:
                identique = gauche.equals(droite)
            if not identique:
                raise AssertionError(
                    f"Configuration {nom} ({maille}) : la variable existante "
                    f"{colonne} a ete modifiee."
                )

        lignes.append({
            "maille": maille,
            "configuration": nom,
            "n_variables": len(colonnes),
            "ajouts": INTERACTION if attendus else "—",
            "objective": parametres.get("objective"),
            "seed": parametres.get("seed", parametres.get("random_state")),
            "perimetre_entrainement": lgbm.perimetre_de_la_maille(config, maille),
            "hyperparametres_identiques": True,
            "aucune_variable_retiree": True,
            "aucune_variable_modifiee": True,
        })

    logger.info(
        "[%s] Isolation verifiee : memes hyperparametres, aucune variable "
        "retiree ni modifiee, +1 interaction en B.", maille,
    )
    return pd.DataFrame(lignes)


def _verifier_export_hors_test(config: dict, tableau: pd.DataFrame) -> pd.Timestamp:
    """Dernier garde-fou, sur les resultats reellement ecrits."""
    debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
    dates = pd.to_datetime(tableau["fin_validation"])
    maximum = dates.max()
    if maximum >= debut_test:
        n = int((dates >= debut_test).sum())
        raise ValueError(
            f"Export refuse : {n} ligne(s) atteignent le test (>= {debut_test.date()})."
        )
    logger.info(
        "Garde-fou export : max(fin_validation) = %s < %s (test scelle).",
        maximum.date(), debut_test.date(),
    )
    return maximum


# --- Couverture : la limite structurelle, chiffree -------------------------------


def couverture_ramadan(
    travail: pd.DataFrame, fenetres: list, maille: str
) -> pd.DataFrame:
    """Combien de Ramadan chaque fenetre porte-t-elle, en train et en validation ?

    **C'est le tableau le plus important de l'experience**, et il est calcule
    AVANT tout apprentissage. Une fenetre sans Ramadan en validation ne teste pas
    l'hypothese : la variable y est constante, et l'ecart A/B qu'on y mesurera
    n'est que du bruit d'arret anticipe.

    Sans ce tableau, la moyenne 11 fenetres se lirait comme un verdict alors
    qu'elle est mecaniquement diluee par les fenetres muettes.
    """
    lignes = []
    for fenetre in fenetres:
        index_train, index_valid = indices_de_la_fenetre(travail, fenetre)
        train = travail.loc[index_train]
        valid = travail.loc[index_valid]

        jours_valid = valid.loc[valid[SOURCE_RAMADAN] != 0, "date"].nunique()
        jours_train = train.loc[train[SOURCE_RAMADAN] != 0, "date"].nunique()
        lignes.append({
            "maille": maille,
            "fenetre": fenetre.numero,
            "debut_validation": fenetre.debut_validation.date().isoformat(),
            "fin_validation": fenetre.fin_validation.date().isoformat(),
            "jours_ramadan_entrainement": int(jours_train),
            "jours_ramadan_validation": int(jours_valid),
            "lignes_ramadan_validation": int((valid[SOURCE_RAMADAN] != 0).sum()),
            "part_ramadan_validation_pct": round(
                100 * float((valid[SOURCE_RAMADAN] != 0).mean()), 3
            ),
            "fenetre_testable": bool(jours_valid > 0),
        })
    table = pd.DataFrame(lignes)
    n_testables = int(table["fenetre_testable"].sum())
    logger.warning(
        "[%s] LIMITE STRUCTURELLE : %d fenetres sur %d contiennent du Ramadan en "
        "validation (%s). Sur les autres, l'interaction est CONSTANTE en "
        "validation et l'hypothese n'est pas testable.",
        maille, n_testables, len(table),
        list(table.loc[table["fenetre_testable"], "fenetre"]),
    )
    return table


# --- Evaluation ------------------------------------------------------------------


def _actifs(detail: pd.DataFrame) -> pd.DataFrame:
    """Produits a leur maille ET actifs en validation (D-026)."""
    return detail[detail["actif_en_validation"] & detail["a_sa_maille"]]


def evaluer_configuration(
    config: dict, travail: pd.DataFrame, fenetres: list, maille: str, nom: str,
) -> dict:
    """Entraine et evalue une configuration sur toutes les fenetres.

    Le corps de la boucle est identique pour A et B : seules les colonnes du jeu
    changent. Les PREVISIONS sont conservees ligne a ligne — ce sont elles qui
    permettront la ventilation Ramadan / hors Ramadan et par creneau, en analyse
    SECONDAIRE des memes previsions, sans retoucher le protocole.
    """
    jeu = ajouter_interaction(travail, maille, actif=(nom == VARIANTE))

    detail: list[pd.DataFrame] = []
    rapports: list[dict] = []
    importances: list[pd.DataFrame] = []
    previsions: list[pd.DataFrame] = []
    variables: list[str] = []
    depart = time.time()

    for fenetre in fenetres:
        index_train, index_valid = indices_de_la_fenetre(jeu, fenetre)
        entrainement = jeu.loc[index_train]
        validation = jeu.loc[index_valid]

        _verifier_hors_test(
            config, entrainement, f"{maille}/{nom}, fenetre {fenetre.numero}, train"
        )
        _verifier_hors_test(
            config, validation, f"{maille}/{nom}, fenetre {fenetre.numero}, valid"
        )
        _verifier_anteriorite(entrainement, validation, fenetre)
        verifier_disponibilite_variables(entrainement, config, fenetre)
        variables = lgbm.colonnes_explicatives(entrainement, config)

        modele, rapport = lgbm.entrainer(
            entrainement, validation, config, maille, filtrer_validation=True,
        )
        prevu = lgbm.predire(modele, validation, config)

        rapport["maille"] = maille
        rapport["configuration"] = nom
        rapport["fenetre"] = fenetre.numero
        rapport["n_variables"] = len(variables)
        rapports.append(rapport)

        validation_predite = validation.assign(pred_modele=prevu)
        tableau = metrics.evaluer_par_produit(
            validation_predite, entrainement, "pred_modele", config, maille,
        )
        tableau.insert(0, "configuration", nom)
        tableau.insert(0, "fenetre", fenetre.numero)
        tableau.insert(0, "maille", maille)
        tableau["fin_validation"] = fenetre.fin_validation
        detail.append(tableau)

        # Previsions ligne a ligne, pour les analyses secondaires (regime
        # Ramadan, creneau). Restreintes aux produits servis a leur maille et
        # aux cibles connues : meme perimetre que les metriques.
        garde = validation_predite["nb_transactions"].notna()
        previsions.append(pd.DataFrame({
            "maille": maille,
            "configuration": nom,
            "fenetre": fenetre.numero,
            "produit": validation_predite.loc[garde, "produit"].astype(str).to_numpy(),
            "date": validation_predite.loc[garde, "date"].to_numpy(),
            SOURCE_CRENEAU: validation_predite.loc[garde, SOURCE_CRENEAU].to_numpy(),
            "est_ramadan": (
                validation_predite.loc[garde, SOURCE_RAMADAN] != 0
            ).to_numpy(),
            "reel": validation_predite.loc[garde, "nb_transactions"].astype(
                "float64"
            ).to_numpy(),
            "prevu": validation_predite.loc[garde, "pred_modele"].to_numpy(),
        }))

        for genre in ("gain", "split"):
            importances.append(pd.DataFrame({
                "maille": maille,
                "configuration": nom,
                "fenetre": fenetre.numero,
                "variable": modele.feature_name(),
                "genre": genre,
                "importance": modele.feature_importance(importance_type=genre),
            }))

    detail_complet = pd.concat(detail, ignore_index=True)
    detail_complet["maille_du_produit"] = [
        maille_du_produit(config, p) for p in detail_complet["produit"]
    ]
    detail_complet["a_sa_maille"] = detail_complet["maille_du_produit"] == maille

    table_previsions = pd.concat(previsions, ignore_index=True)
    table_previsions["maille_du_produit"] = [
        maille_du_produit(config, p) for p in table_previsions["produit"]
    ]
    table_previsions["a_sa_maille"] = (
        table_previsions["maille_du_produit"] == maille
    )

    duree = time.time() - depart
    logger.info(
        "[%s] Configuration %s (%d variables) : %.0f s, MAE %.6f, iterations %s",
        maille, nom, len(variables), duree,
        float(_actifs(detail_complet)["mae"].mean()),
        [r["iterations_retenues"] for r in rapports],
    )

    return {
        "detail": detail_complet,
        "previsions": table_previsions,
        "entrainements": pd.DataFrame(rapports),
        "importances": pd.concat(importances, ignore_index=True),
        "variables": variables,
        "duree_s": round(duree, 1),
    }


# --- Agregations et comparaison --------------------------------------------------


def _test_de_signe(differences: pd.Series) -> float:
    """p-valeur bilaterale du test de signe. Reprise des etapes 10 et 12."""
    from math import comb

    non_nuls = differences[differences != 0]
    n = len(non_nuls)
    if n == 0:
        return float("nan")
    k = int((non_nuls < 0).sum())
    extreme = min(k, n - k)
    queue = sum(comb(n, i) for i in range(extreme + 1)) / (2 ** n)
    return float(min(1.0, 2 * queue))


def apparier(resultats: dict[str, dict]) -> pd.DataFrame:
    """Table appariee (produit x fenetre) des deux configurations."""
    gauche = _actifs(resultats[REFERENCE]["detail"])
    droite = _actifs(resultats[VARIANTE]["detail"])
    colonnes = ["maille", "produit", "fenetre", "fin_validation", "volume_reel",
                *[m for m in METRIQUES if m in gauche.columns]]
    apparie = gauche[colonnes].merge(
        droite[colonnes],
        on=["maille", "produit", "fenetre"],
        suffixes=("_A", "_B"),
    )
    for m in METRIQUES:
        if f"{m}_A" in apparie.columns:
            apparie[f"delta_{m}"] = apparie[f"{m}_B"] - apparie[f"{m}_A"]
    apparie["gain_mae_pct"] = np.where(
        apparie["mae_A"] > 0,
        100 * (apparie["mae_A"] - apparie["mae_B"]) / apparie["mae_A"],
        np.nan,
    )
    apparie["gain_mase_pct"] = np.where(
        apparie["mase_A"] > 0,
        100 * (apparie["mase_A"] - apparie["mase_B"]) / apparie["mase_A"],
        np.nan,
    )
    return apparie


def comparer(
    resultats: dict[str, dict], apparie: pd.DataFrame, maille: str
) -> pd.DataFrame:
    """Tableau global de la maille : B contre A, sur metriques appariees.

    La moyenne est NON PONDEREE sur les produits, convention du projet (D-026).
    """
    lignes = []
    for nom in CONFIGURATIONS:
        actifs = _actifs(resultats[nom]["detail"])
        lignes.append({
            "maille": maille,
            "configuration": nom,
            "libelle": LIBELLES[nom],
            "n_variables": len(resultats[nom]["variables"]),
            "n_fenetres": int(actifs["fenetre"].nunique()),
            "n_produits": int(actifs["produit"].nunique()),
            **{m: float(actifs[m].mean()) for m in METRIQUES if m in actifs.columns},
        })

    tableau = pd.DataFrame(lignes)
    base = tableau[tableau["configuration"] == REFERENCE].iloc[0]

    par_fenetre_ecart = apparie.groupby("fenetre", observed=True)["delta_mae"].mean()
    par_produit_ecart = apparie.groupby("produit", observed=True).agg(
        a=("mae_A", "mean"), b=("mae_B", "mean"),
    )
    delta_pct_produit = (
        100 * (par_produit_ecart["b"] - par_produit_ecart["a"]) / par_produit_ecart["a"]
    )

    mae_b = tableau.loc[tableau["configuration"] == VARIANTE, "mae"].iloc[0]
    gain_pct = 100 * (base["mae"] - mae_b) / base["mae"]

    tableau["gain_mae_pct"] = np.where(
        tableau["configuration"] == REFERENCE, 0.0, gain_pct
    )
    tableau["gain_mae_absolu"] = np.where(
        tableau["configuration"] == REFERENCE, 0.0, base["mae"] - tableau["mae"],
    )
    tableau["fenetres_gagnees"] = np.where(
        tableau["configuration"] == REFERENCE, 0, int((par_fenetre_ecart < 0).sum())
    )
    tableau["fenetres_perdues"] = np.where(
        tableau["configuration"] == REFERENCE, 0, int((par_fenetre_ecart > 0).sum())
    )
    tableau["fenetres_total"] = len(par_fenetre_ecart)
    tableau["ecart_type_delta_inter_fenetres"] = np.where(
        tableau["configuration"] == REFERENCE, np.nan, float(par_fenetre_ecart.std()),
    )
    tableau["produits_ameliores"] = np.where(
        tableau["configuration"] == REFERENCE, 0,
        int((delta_pct_produit < -ZONE_MORTE_PCT).sum()),
    )
    tableau["produits_degrades"] = np.where(
        tableau["configuration"] == REFERENCE, 0,
        int((delta_pct_produit > ZONE_MORTE_PCT).sum()),
    )
    tableau["produits_egalises"] = np.where(
        tableau["configuration"] == REFERENCE, 0,
        int(delta_pct_produit.abs().le(ZONE_MORTE_PCT).sum()),
    )
    tableau["p_valeur_signe"] = np.where(
        tableau["configuration"] == REFERENCE, np.nan,
        _test_de_signe(par_fenetre_ecart),
    )
    tableau["verdict"] = np.where(
        tableau["configuration"] == REFERENCE, "reference",
        np.where(
            gain_pct <= 0, "degrade",
            np.where(gain_pct < SEUIL_MODESTE_PCT, "gain modeste", "gain net"),
        ),
    )
    return tableau


def par_fenetre(
    apparie: pd.DataFrame, couverture: pd.DataFrame, maille: str
) -> pd.DataFrame:
    """Resultats de CHAQUE fenetre pour A et B, avec l'ecart apparie.

    La colonne ``jours_ramadan_validation`` est jointe ici : elle est
    indispensable a la lecture. Un ecart mesure sur une fenetre sans Ramadan ne
    dit rien de l'hypothese — c'est du bruit d'arret anticipe, et il doit etre
    lisible comme tel.
    """
    table = apparie.groupby(["fenetre"], observed=True).agg(
        fin_validation=("fin_validation_A", "max"),
        n_produits=("produit", "nunique"),
        mae_A=("mae_A", "mean"),
        mae_B=("mae_B", "mean"),
        mase_A=("mase_A", "mean"),
        mase_B=("mase_B", "mean"),
        rmse_A=("rmse_A", "mean"),
        rmse_B=("rmse_B", "mean"),
        biais_A=("biais_A", "mean"),
        biais_B=("biais_B", "mean"),
        delta_mae=("delta_mae", "mean"),
        delta_mase=("delta_mase", "mean"),
    ).reset_index()
    table.insert(0, "maille", maille)
    table["gain_mae_pct"] = 100 * (table["mae_A"] - table["mae_B"]) / table["mae_A"]
    table["gain_mase_pct"] = 100 * (table["mase_A"] - table["mase_B"]) / table["mase_A"]
    table["b_ameliore"] = table["delta_mae"] < 0

    ramadan = couverture.set_index("fenetre")["jours_ramadan_validation"]
    table["jours_ramadan_validation"] = table["fenetre"].map(ramadan).fillna(0).astype(int)
    table["fenetre_testable"] = table["jours_ramadan_validation"] > 0
    return table


def par_produit(apparie: pd.DataFrame, maille: str) -> pd.DataFrame:
    """Resultats de CHAQUE produit pour A et B, avec la stabilite inter-fenetres."""
    table = apparie.groupby("produit", observed=True).agg(
        n_fenetres=("fenetre", "nunique"),
        volume_reel=("volume_reel_A", "sum"),
        mae_A=("mae_A", "mean"),
        mae_B=("mae_B", "mean"),
        mase_A=("mase_A", "mean"),
        mase_B=("mase_B", "mean"),
        rmse_A=("rmse_A", "mean"),
        rmse_B=("rmse_B", "mean"),
        biais_A=("biais_A", "mean"),
        biais_B=("biais_B", "mean"),
        delta_mae_moyen=("delta_mae", "mean"),
        ecart_type_delta=("delta_mae", "std"),
        fenetres_ameliorees=("delta_mae", lambda s: int((s < 0).sum())),
    ).reset_index()
    table.insert(0, "maille", maille)

    table["gain_mae_pct"] = 100 * (table["mae_A"] - table["mae_B"]) / table["mae_A"]
    table["gain_mase_pct"] = 100 * (table["mase_A"] - table["mase_B"]) / table["mase_A"]
    table["verdict"] = np.where(
        table["gain_mae_pct"] > ZONE_MORTE_PCT, "ameliore",
        np.where(table["gain_mae_pct"] < -ZONE_MORTE_PCT, "degrade", "egalise"),
    )
    part_amelioree = table["fenetres_ameliorees"] / table["n_fenetres"]
    table["signe_constant"] = (part_amelioree >= 0.75) | (part_amelioree <= 0.25)
    table["depasse_bruit"] = (
        table["delta_mae_moyen"].abs() > table["ecart_type_delta"].fillna(np.inf)
    )
    table["ecart_stable"] = table["signe_constant"] & table["depasse_bruit"]
    return table.sort_values("volume_reel", ascending=False).reset_index(drop=True)


# --- Analyses secondaires : le coeur de l'experience -----------------------------


def _previsions_appariees(resultats: dict[str, dict]) -> pd.DataFrame:
    """Previsions de A et B alignees ligne a ligne, sur les produits servis.

    Analyse SECONDAIRE des previsions DEJA PRODUITES : ni le protocole, ni le
    decoupage, ni les modeles ne sont retouches. C'est exactement ce qu'exige le
    paragraphe 18.
    """
    cles = ["maille", "fenetre", "produit", "date", SOURCE_CRENEAU]
    gauche = resultats[REFERENCE]["previsions"]
    droite = resultats[VARIANTE]["previsions"]
    gauche = gauche[gauche["a_sa_maille"]]
    droite = droite[droite["a_sa_maille"]]

    apparie = gauche[[*cles, "est_ramadan", "reel", "prevu"]].merge(
        droite[[*cles, "prevu"]], on=cles, suffixes=("_A", "_B"),
    )
    apparie["erreur_A"] = (apparie["prevu_A"] - apparie["reel"]).abs()
    apparie["erreur_B"] = (apparie["prevu_B"] - apparie["reel"]).abs()
    apparie["erreur2_A"] = (apparie["prevu_A"] - apparie["reel"]) ** 2
    apparie["erreur2_B"] = (apparie["prevu_B"] - apparie["reel"]) ** 2
    apparie["biais_A"] = apparie["prevu_A"] - apparie["reel"]
    apparie["biais_B"] = apparie["prevu_B"] - apparie["reel"]
    return apparie


def par_regime_ramadan(resultats: dict[str, dict], maille: str) -> pd.DataFrame:
    """MAE de A et B, ventilee RAMADAN contre HORS RAMADAN.

    **C'est le tableau qui repond a la question posee.** L'hypothese predit une
    amelioration PENDANT le Ramadan. Une amelioration uniquement hors Ramadan
    serait incoherente avec elle — et signalerait que l'ecart mesure vient du
    budget d'iterations, pas de l'information ajoutee.

    La MAE est calculee ici sur les LIGNES (moyenne des erreurs absolues), et non
    comme la moyenne non ponderee des MAE par produit du tableau principal : les
    deux regimes n'ont pas le meme nombre de lignes par produit, et une moyenne
    de moyennes ne serait pas comparable entre eux. Les deux lectures repondent a
    des questions differentes et ne doivent pas etre confondues.
    """
    apparie = _previsions_appariees(resultats)
    lignes = []
    for regime, bloc in apparie.groupby("est_ramadan", observed=True):
        libelle = "Ramadan" if regime else "hors Ramadan"
        mae_a, mae_b = float(bloc["erreur_A"].mean()), float(bloc["erreur_B"].mean())
        lignes.append({
            "maille": maille,
            "regime": libelle,
            "n_lignes": int(len(bloc)),
            "n_produits": int(bloc["produit"].nunique()),
            "n_fenetres": int(bloc["fenetre"].nunique()),
            "volume_reel_moyen": float(bloc["reel"].mean()),
            "mae_A": mae_a,
            "mae_B": mae_b,
            "delta_mae": mae_b - mae_a,
            "gain_mae_pct": 100 * (mae_a - mae_b) / mae_a if mae_a > 0 else np.nan,
            "rmse_A": float(np.sqrt(bloc["erreur2_A"].mean())),
            "rmse_B": float(np.sqrt(bloc["erreur2_B"].mean())),
            "biais_A": float(bloc["biais_A"].mean()),
            "biais_B": float(bloc["biais_B"].mean()),
        })
    table = pd.DataFrame(lignes)
    if not table.empty:
        table["rmse_gain_pct"] = (
            100 * (table["rmse_A"] - table["rmse_B"]) / table["rmse_A"]
        )
    return table


def par_regime_et_produit(resultats: dict[str, dict], maille: str) -> pd.DataFrame:
    """Ventilation Ramadan / hors Ramadan, PRODUIT PAR PRODUIT.

    Un gain global pendant le Ramadan peut n'etre porte que par un seul produit.
    Ce tableau l'expose, conformement au paragraphe 17 qui interdit de conclure
    sur un produit isole.
    """
    apparie = _previsions_appariees(resultats)
    table = apparie.groupby(["produit", "est_ramadan"], observed=True).agg(
        n_lignes=("reel", "size"),
        volume_moyen=("reel", "mean"),
        mae_A=("erreur_A", "mean"),
        mae_B=("erreur_B", "mean"),
    ).reset_index()
    table.insert(0, "maille", maille)
    table["regime"] = np.where(table["est_ramadan"], "Ramadan", "hors Ramadan")
    table["delta_mae"] = table["mae_B"] - table["mae_A"]
    table["gain_mae_pct"] = np.where(
        table["mae_A"] > 0, 100 * (table["mae_A"] - table["mae_B"]) / table["mae_A"],
        np.nan,
    )
    return table.sort_values(
        ["regime", "volume_moyen"], ascending=[True, False]
    ).reset_index(drop=True)


def par_creneau_en_ramadan(resultats: dict[str, dict], maille: str) -> pd.DataFrame:
    """Gain par CRENEAU, sur les seules lignes de Ramadan (paragraphe 19).

    Ce tableau sert a COMPRENDRE le mecanisme, jamais a selectionner a posteriori
    les creneaux favorables. Si l'interaction fonctionne, le gain doit se
    concentrer sur les creneaux ou l'EDA a mesure la plus forte deformation du
    profil ; un gain uniformement reparti signalerait un effet de niveau, que
    ``est_ramadan`` portait deja.
    """
    apparie = _previsions_appariees(resultats)
    ramadan = apparie[apparie["est_ramadan"]]
    if ramadan.empty:
        return pd.DataFrame()

    table = ramadan.groupby(SOURCE_CRENEAU, observed=True).agg(
        n_lignes=("reel", "size"),
        volume_moyen=("reel", "mean"),
        mae_A=("erreur_A", "mean"),
        mae_B=("erreur_B", "mean"),
    ).reset_index()
    table.insert(0, "maille", maille)
    table["delta_mae"] = table["mae_B"] - table["mae_A"]
    table["gain_mae_pct"] = np.where(
        table["mae_A"] > 0, 100 * (table["mae_A"] - table["mae_B"]) / table["mae_A"],
        np.nan,
    )

    # Deformation du profil mesuree sur les MEMES previsions : rapport du volume
    # moyen en Ramadan au volume moyen hors Ramadan, creneau par creneau. C'est
    # la quantite que l'EDA situe entre 0,09 et 3,82.
    hors = apparie[~apparie["est_ramadan"]].groupby(
        SOURCE_CRENEAU, observed=True
    )["reel"].mean()
    table["volume_moyen_hors_ramadan"] = table[SOURCE_CRENEAU].map(hors)
    table["ratio_profil"] = np.where(
        table["volume_moyen_hors_ramadan"] > 0,
        table["volume_moyen"] / table["volume_moyen_hors_ramadan"],
        np.nan,
    )
    return table.sort_values(SOURCE_CRENEAU).reset_index(drop=True)


def analyser_importances(resultats: dict[str, dict], maille: str) -> pd.DataFrame:
    """Importances moyennes sur les fenetres, pour A et B.

    **Une feature importante n'est pas une preuve qu'elle ameliore le modele.**
    Ce tableau sert a comprendre, pas a trancher — le verdict vient de
    l'ablation.

    ``ecart_gain_pct`` repond a la question de la redondance : l'interaction
    PREND-ELLE LA PLACE de ``creneau`` et ``est_ramadan``, ou capte-t-elle du
    gain sans que rien ne bouge ailleurs ?
    """
    brut = pd.concat(
        [res["importances"] for res in resultats.values()], ignore_index=True,
    )
    table = brut.groupby(
        ["configuration", "variable", "genre"], observed=True
    )["importance"].mean().reset_index()

    pivot = table.pivot_table(
        index=["configuration", "variable"], columns="genre", values="importance",
    ).reset_index()
    if "gain" in pivot.columns:
        totaux = pivot.groupby("configuration", observed=True)["gain"].transform("sum")
        pivot["gain_pct"] = 100 * pivot["gain"] / totaux

    part_a = pivot[pivot["configuration"] == REFERENCE].set_index("variable")["gain_pct"]
    pivot["gain_pct_A"] = pivot["variable"].map(part_a)
    pivot["ecart_gain_pct"] = np.where(
        pivot["configuration"] == VARIANTE, pivot["gain_pct"] - pivot["gain_pct_A"],
        np.nan,
    )
    pivot.insert(0, "maille", maille)
    pivot["est_interaction"] = pivot["variable"] == INTERACTION
    pivot["est_source"] = pivot["variable"].isin({SOURCE_CRENEAU, SOURCE_RAMADAN})
    return pivot.sort_values(
        ["configuration", "gain"], ascending=[True, False]
    ).reset_index(drop=True)


def analyser_redondance(
    travail: pd.DataFrame, resultats: dict[str, dict], maille: str
) -> pd.DataFrame:
    """L'interaction est-elle redondante avec ses sources et les lags ?

    Deux mesures complementaires, conformement au paragraphe 21 :

    * **information mutuelle normalisee** entre l'interaction et ses sources —
      elle est par construction une fonction DETERMINISTE de (creneau, ramadan),
      donc totalement determinee par le couple. Ce que la mesure chiffre, c'est
      combien chacune des deux sources en explique SEULE ;
    * **redistribution d'importance** — combien de gain LightGBM retire a
      ``creneau`` et ``est_ramadan`` quand il dispose de l'interaction.

    La redondance ne condamne PAS la variable : la question du protocole est
    « ajoute-t-elle une information PREDICTIVE EXPLOITABLE », et seule l'ablation
    y repond. Ce tableau explique le resultat, il ne le decide pas.
    """
    enrichi = ajouter_interaction(travail, maille)
    lignes = []

    interaction = enrichi[INTERACTION].astype("int64")
    for source in (SOURCE_CRENEAU, SOURCE_RAMADAN):
        valeurs = enrichi[source].fillna(0).astype("int64")
        # Part de la variance de l'interaction expliquee par la seule source,
        # au sens du rapport de correlation eta^2 (variable explicative discrete).
        groupes = interaction.groupby(valeurs, observed=True)
        variance_intra = float(
            (groupes.var(ddof=0) * groupes.size()).sum() / len(interaction)
        )
        variance_totale = float(interaction.var(ddof=0))
        eta2 = 1 - variance_intra / variance_totale if variance_totale > 0 else np.nan
        lignes.append({
            "maille": maille,
            "variable": INTERACTION,
            "explicative": source,
            "eta2_variance_expliquee": round(float(eta2), 6),
            "n_modalites_explicative": int(valeurs.nunique()),
        })

    # Redistribution d'importance : ce que B retire a A, variable par variable.
    importances = analyser_importances(resultats, maille)
    variante = importances[importances["configuration"] == VARIANTE]
    for _, ligne in variante.iterrows():
        if ligne["variable"] in {INTERACTION, SOURCE_CRENEAU, SOURCE_RAMADAN} or (
            str(ligne["variable"]).startswith(("lag_", "moy_"))
        ):
            lignes.append({
                "maille": maille,
                "variable": ligne["variable"],
                "explicative": "—",
                "gain_pct_A": ligne.get("gain_pct_A"),
                "gain_pct_B": ligne.get("gain_pct"),
                "ecart_gain_pct": ligne.get("ecart_gain_pct"),
            })
    return pd.DataFrame(lignes)


# --- Orchestration ---------------------------------------------------------------


def mener_ablation_maille(
    config: dict,
    maille: str,
    jours_validation: int = JOURS_VALIDATION,
    pas_jours: int = PAS_JOURS,
    jours_train_minimum: int = JOURS_TRAIN_MINIMUM,
) -> dict:
    """Experience A/B complete sur une maille."""
    logger.info("=" * 70)
    logger.info("ABLATION RAMADAN x CRENEAU — maille %s — A/B", maille)
    logger.info("=" * 70)

    df = prep.charger_variables(config, maille)
    developpement = prep.decouper_developpement(config, df)
    _verifier_hors_test(config, developpement, f"{maille} : jeu de developpement")

    fenetres = generer_fenetres(
        config, developpement, jours_validation, pas_jours, jours_train_minimum,
    )
    travail = lgbm.preparer_categorielles(
        bl.calculer_baselines(developpement, config, maille), config
    )
    _verifier_hors_test(config, travail, f"{maille} : jeu de travail")
    logger.info(
        "[%s] %d fenetres, %d lignes de developpement.",
        maille, len(fenetres), len(travail),
    )

    # Les garde-fous AVANT tout apprentissage.
    couverture = couverture_ramadan(travail, fenetres, maille)
    definition = verifier_definition(travail, maille)
    determinisme = verifier_determinisme(travail, maille)
    independance_batch = verifier_independance_batch(travail, maille)
    independance_produit = verifier_independance_produit(travail, maille)
    non_fuite = verifier_non_fuite(travail, maille)
    isolation = verifier_isolation(config, travail, maille)

    resultats = {
        nom: evaluer_configuration(config, travail, fenetres, maille, nom)
        for nom in CONFIGURATIONS
    }

    apparie = apparier(resultats)

    return {
        "maille": maille,
        "resultats": resultats,
        "fenetres": fenetres,
        "chevauchement": fenetres_se_chevauchent(fenetres),
        "couverture": couverture,
        "definition": definition,
        "determinisme": determinisme,
        "independance_batch": independance_batch,
        "independance_produit": independance_produit,
        "non_fuite": non_fuite,
        "isolation": isolation,
        "apparie": apparie,
        "global": comparer(resultats, apparie, maille),
        "par_fenetre": par_fenetre(apparie, couverture, maille),
        "par_produit": par_produit(apparie, maille),
        "par_regime": par_regime_ramadan(resultats, maille),
        "par_regime_produit": par_regime_et_produit(resultats, maille),
        "par_creneau": par_creneau_en_ramadan(resultats, maille),
        "importances": analyser_importances(resultats, maille),
        "redondance": analyser_redondance(travail, resultats, maille),
        "entrainements": pd.concat(
            [res["entrainements"] for res in resultats.values()], ignore_index=True,
        ),
        "detail": pd.concat(
            [res["detail"] for res in resultats.values()], ignore_index=True,
        ),
    }


def mener_ablation(config: dict, mailles: tuple[str, ...] = MAILLES) -> dict:
    """Experience complete, maille par maille."""
    blocs = {maille: mener_ablation_maille(config, maille) for maille in mailles}

    concat = lambda cle: pd.concat(  # noqa: E731
        [bloc[cle] for bloc in blocs.values() if not bloc[cle].empty],
        ignore_index=True,
    )
    ensemble = {
        "blocs": blocs,
        "mailles": tuple(mailles),
        "global": concat("global"),
        "par_fenetre": concat("par_fenetre"),
        "par_produit": concat("par_produit"),
        "par_regime": concat("par_regime"),
        "par_regime_produit": concat("par_regime_produit"),
        "par_creneau": concat("par_creneau"),
        "couverture": concat("couverture"),
        "importances": concat("importances"),
        "redondance": concat("redondance"),
        "entrainements": concat("entrainements"),
        "definition": concat("definition"),
        "determinisme": concat("determinisme"),
        "independance_batch": concat("independance_batch"),
        "independance_produit": concat("independance_produit"),
        "non_fuite": concat("non_fuite"),
        "isolation": concat("isolation"),
        "detail": concat("detail"),
        "apparie": concat("apparie"),
    }
    ensemble["date_max_utilisee"] = str(
        _verifier_export_hors_test(config, ensemble["apparie"].rename(
            columns={"fin_validation_A": "fin_validation"}
        )).date()
    )
    return ensemble


def verdict_global(ensemble: dict) -> dict:
    """Verdict a quatre niveaux, applique maille par maille.

    LA REGLE DE DECISION, ET SA PARTICULARITE ICI
    ---------------------------------------------
    Le verdict ne se reduit JAMAIS a « B a un MAE moyen plus bas ». Aux criteres
    habituels — gain, majorite de fenetres, produits hors zone morte, gain devant
    la dispersion inter-fenetres — s'ajoute ici un critere PROPRE a l'hypothese :

        **le gain doit se produire PENDANT le Ramadan.**

    Une amelioration uniquement hors Ramadan est incoherente avec l'hypothese :
    elle ne peut pas venir de l'information ajoutee, puisque la variable y est
    constante. Elle signale un effet du budget d'iterations, et n'est donc pas
    recevable comme validation.

    Le gain global 11 fenetres est calcule et rapporte — le protocole l'exige et
    il assure la comparabilite avec ``delta_*`` et ``ratio_*`` — mais il est
    mecaniquement dilue par les 9 fenetres sans Ramadan en validation. Le verdict
    s'appuie donc sur le gain EN REGIME RAMADAN.
    """
    verdicts = {}
    for maille, bloc in ensemble["blocs"].items():
        ligne = bloc["global"][bloc["global"]["configuration"] == VARIANTE].iloc[0]
        gain = float(ligne["gain_mae_pct"])
        gagnees = int(ligne["fenetres_gagnees"])
        total = int(ligne["fenetres_total"])
        ameliores = int(ligne["produits_ameliores"])
        degrades = int(ligne["produits_degrades"])

        ecart_type = float(ligne["ecart_type_delta_inter_fenetres"])
        gain_absolu = abs(float(ligne["gain_mae_absolu"]))
        depasse_bruit = bool(np.isfinite(ecart_type) and gain_absolu > ecart_type)

        # Le gain par regime : le critere decisif de cette experience.
        regime = bloc["par_regime"]
        gain_ramadan = float(
            regime.loc[regime["regime"] == "Ramadan", "gain_mae_pct"].iloc[0]
        ) if (regime["regime"] == "Ramadan").any() else np.nan
        gain_hors = float(
            regime.loc[regime["regime"] == "hors Ramadan", "gain_mae_pct"].iloc[0]
        ) if (regime["regime"] == "hors Ramadan").any() else np.nan

        # Fenetres reellement testables.
        couverture = bloc["couverture"]
        testables = int(couverture["fenetre_testable"].sum())

        coherent = bool(np.isfinite(gain_ramadan) and gain_ramadan > 0)

        if (
            gain >= SEUIL_MODESTE_PCT and gagnees > total / 2
            and ameliores > degrades and coherent
        ):
            niveau = "A — amelioration robuste"
        elif gain <= -SEUIL_MODESTE_PCT and gagnees < total / 2:
            niveau = "D — degradation"
        elif abs(gain) < 0.5 and not depasse_bruit and abs(gain_ramadan) < 2.0:
            niveau = "C — aucun apport"
        else:
            niveau = "B — signal interessant mais non concluant"

        verdicts[maille] = {
            "maille": maille,
            "gain_mae_pct_global": round(gain, 4),
            "gain_mae_pct_ramadan": round(gain_ramadan, 4),
            "gain_mae_pct_hors_ramadan": round(gain_hors, 4),
            "gain_coherent_avec_hypothese": coherent,
            "fenetres_gagnees": gagnees,
            "fenetres_total": total,
            "fenetres_testables": testables,
            "produits_ameliores": ameliores,
            "produits_degrades": degrades,
            "ecart_type_delta_inter_fenetres": round(ecart_type, 6),
            "gain_depasse_le_bruit": depasse_bruit,
            "verdict": niveau,
        }
    return verdicts


def journaliser_mlflow(config: dict, ensemble: dict) -> int:
    """Enregistre A et B dans MLflow. Aucun run historique n'est modifie."""
    from src.tracking.mlflow_utils import initialiser_mlflow

    mlflow = initialiser_mlflow(config)
    n_runs = 0
    for maille, bloc in ensemble["blocs"].items():
        for nom in CONFIGURATIONS:
            ligne = bloc["global"][bloc["global"]["configuration"] == nom].iloc[0]
            with mlflow.start_run(run_name=f"ablation_ramadan_creneau_{maille}_{nom}"):
                mlflow.set_tags({
                    "experience": "ablation_ramadan_creneau",
                    "hypothese": "interaction_ramadan_creneau",
                    "variant": "baseline" if nom == REFERENCE else "ramadan_creneau",
                    "configuration": nom,
                    "maille": maille,
                    "seed": str(config["modele_lgbm"]["seed"]),
                    "interaction": INTERACTION if nom == VARIANTE else "",
                    "test_scelle": "oui",
                })
                mlflow.log_params({
                    "n_variables": int(ligne["n_variables"]),
                    "n_fenetres": int(ligne["n_fenetres"]),
                    "n_produits": int(ligne["n_produits"]),
                    "objective": config["modele_lgbm"]["objective"],
                    "seed": config["modele_lgbm"]["seed"],
                    "perimetre_entrainement": lgbm.perimetre_de_la_maille(
                        config, maille
                    ),
                })
                for metrique in METRIQUES:
                    valeur = ligne.get(metrique)
                    if valeur is not None and np.isfinite(valeur):
                        mlflow.log_metric(metrique, float(valeur))
                if nom == VARIANTE:
                    mlflow.log_metric("gain_mae_pct", float(ligne["gain_mae_pct"]))
                    mlflow.log_metric(
                        "fenetres_gagnees", float(ligne["fenetres_gagnees"])
                    )
                    regime = bloc["par_regime"]
                    if (regime["regime"] == "Ramadan").any():
                        mlflow.log_metric("gain_mae_pct_ramadan", float(
                            regime.loc[
                                regime["regime"] == "Ramadan", "gain_mae_pct"
                            ].iloc[0]
                        ))
                n_runs += 1
    logger.info("MLflow : %d runs enregistres.", n_runs)
    return n_runs


def ecrire_resultats(ensemble: dict) -> None:
    """Ecrit le fichier structure de reference et les CSV de detail."""
    DOSSIER.mkdir(parents=True, exist_ok=True)

    apparie = ensemble["apparie"].copy()
    apparie["configuration_reference"] = REFERENCE
    apparie["configuration_variante"] = VARIANTE
    apparie.to_parquet(CHEMIN_RESULTATS, index=False)

    ensemble["global"].to_csv(CHEMIN_GLOBAL, index=False)
    ensemble["par_fenetre"].to_csv(CHEMIN_PAR_FENETRE, index=False)
    ensemble["par_produit"].to_csv(CHEMIN_PAR_PRODUIT, index=False)
    ensemble["par_regime"].to_csv(CHEMIN_REGIME, index=False)
    ensemble["par_creneau"].to_csv(CHEMIN_PAR_CRENEAU, index=False)
    ensemble["couverture"].to_csv(CHEMIN_COUVERTURE, index=False)
    ensemble["redondance"].to_csv(CHEMIN_REDONDANCE, index=False)
    ensemble["detail"].to_csv(CHEMIN_DETAIL, index=False)
    ensemble["entrainements"].to_csv(CHEMIN_ENTRAINEMENTS, index=False)
    ensemble["importances"].to_csv(CHEMIN_IMPORTANCES, index=False)
    logger.info("Resultats ecrits dans %s", DOSSIER)


def main(
    chemin_config: str | Path = "config/config.yaml",
    mailles: tuple[str, ...] = MAILLES,
    avec_mlflow: bool = True,
) -> dict:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s",
    )
    config = load_config(chemin_config)
    fixer_graines(config)
    ensemble = mener_ablation(config, mailles)
    ensemble["verdicts"] = verdict_global(ensemble)
    ecrire_resultats(ensemble)
    if avec_mlflow:
        try:
            ensemble["n_runs_mlflow"] = journaliser_mlflow(config, ensemble)
        except Exception as erreur:  # pragma: no cover - MLflow est optionnel
            logger.warning("MLflow indisponible, journalisation ignoree : %s", erreur)
    return ensemble


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ablation ciblee de l'interaction Ramadan x creneau.",
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument(
        "--mailles", nargs="+", default=list(MAILLES), choices=list(MAILLES),
        help="Mailles a traiter (defaut : 15min et heure).",
    )
    parser.add_argument("--sans-mlflow", action="store_true")
    args = parser.parse_args()
    main(args.config, tuple(args.mailles), avec_mlflow=not args.sans_mlflow)
