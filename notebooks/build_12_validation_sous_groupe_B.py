"""Genere notebooks/12_validation_sous_groupe_B.ipynb.

Validation des deux regles non-ML du sous-groupe B. Aucun entrainement, aucun
appel a charger_test(), aucune modification de config.yaml ni des plis.
"""
from __future__ import annotations

import json
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "notebooks" / "12_validation_sous_groupe_B.ipynb"

cells: list[dict] = []


def _lignes(texte: str) -> list[str]:
    """Decoupe en lignes au format nbformat : newline conserve sauf sur la derniere."""
    parts = texte.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def md(source: str) -> None:
    cells.append(
        {"cell_type": "markdown", "metadata": {}, "source": _lignes(source.strip())}
    )


def code(source: str) -> None:
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _lignes(source.strip()),
        }
    )


# --- 1. Contexte --------------------------------------------------------------

md(
    """
# Validation du sous-groupe B de la Classe 1

**Étude VALIDER — aucun modèle ML, test scellé.**

Le sous-groupe B rassemble les deux produits pour lesquels le tableau consolidé
retient une règle/statistique plutôt qu'un modèle ML :

| Produit | Classe | Traitement décidé |
|---|---|---|
| Virement reçu | 2 | Jour — règle paie mensuelle |
| Annulation cash express | 2 | Jour — moyenne mobile 7 jours |

La question n'est pas « peut-on faire mieux ? » mais : **ces règles sont-elles
suffisamment définies, fiables et robustes pour être gelées avant le test ?**

Un verdict « non concluant » est acceptable ; une validation artificielle ne
l'est pas.

Rapport complet : [`reports/validation_sous_groupe_B.md`](../reports/validation_sous_groupe_B.md)
"""
)

code(
    """
import sys
from pathlib import Path

import os

RACINE = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))
# Les chemins de config.yaml sont relatifs a la racine du projet.
os.chdir(RACINE)

import numpy as np
import pandas as pd

from src.config_loader import load_config
from src.models import data_preparation as prep
from src.models import validate_subgroup_B as B

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)

config = load_config(RACINE / "config" / "config.yaml")

# Le jeu de test n'est jamais chargé : decouper_developpement() s'arrête au
# 2026-05-17 inclus. charger_test() n'est pas importé.
developpement = prep.decouper_developpement(config, prep.charger_variables(config, "jour"))
plis = prep.generer_plis(config, developpement)
feries = B.charger_feries_chomes(config)

serie_virement = B.serie_journaliere(developpement, B.PRODUITS_B["virement_recu"])
serie_annulation = B.serie_journaliere(developpement, B.PRODUITS_B["annulation_cash_express"])

print("Développement :", developpement["date"].min().date(), "->", developpement["date"].max().date())
print("Fériés chômés  :", len(feries))
prep.resume_des_plis(plis)
"""
)

# --- 2. Caracteristiques des deux series --------------------------------------

md(
    """
## 2. Caractéristiques des deux séries

La grille journalière est **réindexée sur le calendrier complet** avant tout
décalage : un `shift` positionnel sur une grille trouée désignerait la mauvaise
date et fausserait silencieusement toutes les métriques. Une date absente reçoit
`NaN`, **jamais 0** — un jour absent du jeu de variables est un jour *inconnu*,
pas un jour sans activité.
"""
)

code(
    """
descriptions = pd.DataFrame({
    "Virement reçu": B.decrire_serie(serie_virement),
    "Annulation cash express": B.decrire_serie(serie_annulation),
})
descriptions
"""
)

code(
    """
# Vérification de cadrage : les deux séries sont-elles distinctes ?
jointes = pd.concat([serie_virement, serie_annulation], axis=1).dropna()
print("Jours communs      :", len(jointes))
print("Corrélation        : %.4f" % jointes.corr().iloc[0, 1])
print("Séries identiques  :", jointes.iloc[:, 0].equals(jointes.iloc[:, 1]))
"""
)

md(
    """
### 2.1 Profil hebdomadaire

Le contraste entre les deux séries est le fait structurant de cette étude.
"""
)

code(
    """
def profil_hebdomadaire(serie):
    table = pd.DataFrame({"valeur": serie, "jour": serie.index.dayofweek}).dropna()
    return table.groupby("jour")["valeur"].agg(["count", "mean", "median", "max"]).round(2)

print("=== Virement reçu ===")
display(profil_hebdomadaire(serie_virement))
print("=== Annulation cash express ===")
display(profil_hebdomadaire(serie_annulation))
"""
)

md(
    """
**Virement reçu** : le week-end est structurellement nul (140 jours sur 140). Les
32,7 % de zéros *sont* le week-end, pas de l'intermittence. L'écart entre médiane
(222) et moyenne (3 945) révèle la superposition d'un flux ouvré de fond et de
méga-batchs.

**Annulation cash express** : profil **plat** (2,56 à 3,60 selon le jour), aucun
jour nul. Aucune saisonnalité hebdomadaire exploitable — ce qui a une conséquence
directe : les méthodes qui comparent des instants comparables (naïf saisonnier,
moyenne mobile 4 semaines) ne disposent d'aucun signal supplémentaire.
"""
)

# --- 3. Comportement temporel -------------------------------------------------

md(
    """
## 3. Comportement temporel

### 3.1 Virement reçu — 87 % du volume en 17 journées
"""
)

code(
    """
evenements = serie_virement[serie_virement > 50_000].dropna()
print("Événements > 50 000 : %d journées" % len(evenements))
print("Volume porté        : %.0f sur %.0f  (%.1f %%)" % (
    evenements.sum(), serie_virement.sum(), 100 * evenements.sum() / serie_virement.sum()))
print("Coefficient de variation des volumes : %.3f" % (evenements.std() / evenements.mean()))
evenements.to_frame("volume")
"""
)

md(
    """
Le seuil de 50 000 est sans ambiguïté : le q99 vaut 98 323 et le reste de la série
plafonne à ~20 000. **Prévoir ce produit, c'est presque entièrement prévoir quand
tombent ces 17 journées.**

### 3.2 Annulation cash express — un niveau local, et rien d'autre
"""
)

code(
    """
acf = pd.DataFrame({
    "lag": range(1, 15),
    "acf": [round(serie_annulation.autocorr(k), 4) for k in range(1, 15)],
})
print(acf.to_string(index=False))
print()
print("Dérive du niveau, par trimestre :")
print(serie_annulation.resample("QE").mean().round(2).to_string())
"""
)

md(
    """
Le **lag 7 (0,281) ne se détache pas de ses voisins** : pas de cycle hebdomadaire.
La décroissance lente et régulière de 0,36 vers 0,15 est la signature d'un niveau
local dérivant lentement. C'est exactement le régime où une moyenne mobile courte
est l'estimateur naturel — il n'y a rien d'autre à capter.

La dérive est réelle : le niveau est multiplié par **3,9** au T4 2025 (6,17 contre
1,57 au T2). Ce changement de régime détermine la difficulté des plis 1 et 2.
"""
)

# --- 4. Formalisation ---------------------------------------------------------

md(
    r"""
## 4. Formalisation des règles

### 4.1 Annulation cash express — MM7

$$\hat{y}(t) = \frac{1}{7}\sum_{i=1}^{7} y(t-i)$$

Le `shift(1)` **précède** le `rolling` : la fenêtre s'arrête à $t-1$.
`min_periods=7` rend la prévision indéfinie tant que les 7 jours ne sont pas tous
connus — une moyenne sur 2 jours porterait le même nom sans avoir la même
variance.

### 4.2 Virement reçu — règle paie mensuelle

$$\hat{y}(t) = \begin{cases}
\mathrm{med}\{v_1, v_2, v_3\} & \text{si } t \text{ est un jour de paie} \\
\frac{1}{7}\sum_{i=1}^{7} y^{\ast}(t-i) & \text{sinon}
\end{cases}$$

où $v_1,v_2,v_3$ sont les volumes des **3 derniers jours de paie antérieurs à
$t$**, et $y^{\ast}$ la série **privée de ses jours de paie** (sans cette
exclusion, un batch de 95 000 resterait 7 jours dans la fenêtre et gonflerait tous
les jours suivants).

**Détection du jour de paie**, dérivée du seul calendrier :
1. repérer le **dernier jour ouvré du mois** (ni week-end, ni férié chômé) ;
2. si c'est un **vendredi**, basculer au **lundi ouvré suivant** ; sinon ce jour même.

La date ne consomme **aucune observation de la cible** : elle est annonçable à
l'avance, ce qui est la condition d'usage en production.
"""
)

code(
    """
previsions_virement = B.regle_paie_mensuelle(serie_virement, feries)
previsions_annulation = B.regle_moyenne_mobile(serie_annulation)

est_paie = B.jours_de_paie(serie_virement.index, feries)
print("Jours de paie désignés par le calendrier : %d" % est_paie.sum())
print("Dates :", [str(d.date()) for d in est_paie[est_paie].index])
"""
)

# --- 5. Analyse paie ----------------------------------------------------------

md(
    """
## 5. Analyse spécifique « paie » — la règle est-elle vraie ?

C'est le point le plus important de l'étude, et il **ne confirme pas entièrement**
la documentation existante. On ne suppose pas que la règle est correcte : on
cherche une preuve empirique.
"""
)

code(
    """
reels = set(evenements.index)
predits = list(est_paie[est_paie].index)

vrais_positifs = [d for d in predits if d in reels]
faux_positifs = [d for d in predits if d not in reels]
faux_negatifs = [d for d in evenements.index if d not in set(predits)]

print("Événements réels        : %d" % len(reels))
print("Dates désignées         : %d" % len(predits))
print("Vrais positifs          : %d" % len(vrais_positifs))
print("Faux positifs           : %d -> %s" % (len(faux_positifs), [str(d.date()) for d in faux_positifs]))
print("Faux négatifs           : %d -> %s" % (len(faux_negatifs), [str(d.date()) for d in faux_negatifs]))
"""
)

md(
    """
**13 sur 17, et non 16 sur 16.** Le rapport `test_batch_produits.md` annonçait
« 16 mois sur 16 » — cette lecture confondait *l'existence* d'un événement par mois
de paie (qui est vraie) avec *la prédictibilité de sa date* (qui l'est moins).

### 5.1 D'où viennent les erreurs : le report du vendredi n'est pas déterministe

Les 3 faux positifs et 3 des 4 faux négatifs sont **le même phénomène**.
"""
)

code(
    """
lignes = []
for periode in pd.period_range("2025-01", "2026-04", freq="M"):
    mois = pd.date_range(periode.start_time, periode.end_time, freq="D")
    ouvres = mois[B.jours_ouvres(mois, feries).to_numpy()]
    if not len(ouvres) or ouvres[-1].dayofweek != 4:
        continue  # on ne regarde que les fins de mois tombant un vendredi
    dernier = ouvres[-1]
    fenetre = evenements[(evenements.index >= dernier) & (evenements.index <= dernier + pd.Timedelta(days=7))]
    lignes.append({
        "mois_paie": str(periode),
        "dernier_ouvre": str(dernier.date()),
        "date_evenement": str(fenetre.index[0].date()) if len(fenetre) else None,
        "volume": float(fenetre.iloc[0]) if len(fenetre) else np.nan,
        "delai_j": int((fenetre.index[0] - dernier).days) if len(fenetre) else None,
    })

vendredis = pd.DataFrame(lignes)
print(vendredis.to_string(index=False))
print()
print("Sur %d vendredis : %d reportés, %d payés le jour même" % (
    len(vendredis), (vendredis.delai_j > 0).sum(), (vendredis.delai_j == 0).sum()))
"""
)

md(
    """
**6 reports sur 9, pas 5 sur 5.** La documentation existante ne comptait que les
reports observés, sans compter les vendredis payés le jour même — un biais de
sélection.

Deux observations tempèrent ce constat :

1. **Les 3 exceptions sont toutes anciennes** (janvier, février, août 2025). Les
   **6 derniers vendredis consécutifs ont tous été reportés**.
2. **Le report reste très largement le bon pari** — mesurons-le.
"""
)

code(
    """
def variante_paie(est_paie_variante, nom):
    \"\"\"Recalcule la règle avec un autre calendrier de jours de paie.\"\"\"
    hors = serie_virement.where(~est_paie_variante)
    niveau = hors.shift(1).rolling(B.FENETRE_MM, min_periods=1).mean()
    passes = serie_virement.shift(1).where(est_paie_variante.shift(1, fill_value=False))
    engage = (passes.dropna().rolling(B.N_EVENEMENTS_VOLUME, min_periods=1)
              .median().reindex(serie_virement.index).ffill())
    previsions = niveau.where(~est_paie_variante, engage)
    resultats = B.backtester_produit(serie_virement, config, plis, previsions, nom)
    return resultats[resultats.methode == nom][["pli", "mae", "biais"]].round(1)


def dernier_ouvre_strict(index):
    \"\"\"Variante SANS report du vendredi : le dernier jour ouvré, toujours.\"\"\"
    resultat = pd.Series(False, index=index)
    for periode in index.to_period("M").unique():
        mois = pd.date_range(periode.start_time, periode.end_time, freq="D")
        ouvres = mois[B.jours_ouvres(mois, feries).to_numpy()]
        if len(ouvres) and ouvres[-1] in resultat.index:
            resultat.loc[ouvres[-1]] = True
    return resultat


avec = variante_paie(est_paie, "avec_report")
sans = variante_paie(dernier_ouvre_strict(serie_virement.index), "sans_report")

comparaison = avec.merge(sans, on="pli", suffixes=("_avec_report", "_sans_report"))
print(comparaison.to_string(index=False))
print()
print("MAE moyen AVEC report : %.1f" % avec.mae.mean())
print("MAE moyen SANS report : %.1f" % sans.mae.mean())
print("Facteur               : %.1fx" % (sans.mae.mean() / avec.mae.mean()))
"""
)

md(
    """
Appliquer le report **divise la MAE par 6,7**. La règle documentée est donc la
bonne décision malgré son imperfection — mais elle est **probabiliste (6/9), pas
déterministe**, et c'est ainsi qu'elle doit être présentée.

> **Peut-on appliquer cette règle avec les données actuellement disponibles ?**
>
> **Oui.** La date se calcule à partir du seul calendrier civil et religieux, déjà
> présent au projet. Une information métier — la convention exacte de l'émetteur
> sur les fins de mois tombant un vendredi — permettrait de lever l'ambiguïté
> résiduelle : c'est une dépendance pour la **fiabilité**, pas pour
> l'**applicabilité**.
"""
)

# --- 6. Baselines et backtesting ----------------------------------------------

md(
    """
## 6. Baselines et backtesting

Protocole : les **4 plis officiels** de `generer_plis()`, dates inchangées. Le
dénominateur du MASE est calculé sur **l'entraînement de chaque pli** (convention
officielle), et l'alpha du lissage exponentiel y est réajusté. Les 5 baselines du
projet, aucune ajoutée.

Pour une règle statistique, « apprentissage » signifie : calcul de la statistique
à partir des seules données antérieures à l'origine de prévision.
"""
)

code(
    """
resultats_virement = B.backtester_produit(
    serie_virement, config, plis, previsions_virement, "regle_paie")
resultats_annulation = B.backtester_produit(
    serie_annulation, config, plis, previsions_annulation, "regle_mm7")

print("=== Virement reçu — MAE par pli x méthode ===")
display(resultats_virement.pivot(index="pli", columns="methode", values="mae").round(1))
print("=== Annulation cash express — MAE par pli x méthode ===")
display(resultats_annulation.pivot(index="pli", columns="methode", values="mae").round(3))
"""
)

md("""### 6.1 Résultats par pli — toutes métriques de la règle""")

code(
    """
colonnes = ["pli", "mae", "rmse", "mase", "rmsse", "biais", "volume_reel",
            "n_evalues", "n_prevision_indefinie", "metrique_principale"]

print("=== Virement reçu ===")
display(resultats_virement[resultats_virement.methode == "regle_paie"][colonnes].round(4))
print("=== Annulation cash express ===")
display(resultats_annulation[resultats_annulation.methode == "regle_mm7"][colonnes].round(4))
"""
)

code(
    """
for nom, resultats, regle in [
    ("Virement reçu", resultats_virement, "regle_paie"),
    ("Annulation cash express", resultats_annulation, "regle_mm7"),
]:
    comparaison = B.comparer_a_la_reference(resultats, regle)  # vs moyenne_mobile_4s
    print("=== %s : gain contre la moyenne mobile 4 semaines ===" % nom)
    print(comparaison.round(4).to_string(index=False))
    print("gain moyen %.4f | médiane %.4f | écart-type %.4f | gagnés %d/%d\\n" % (
        comparaison.gain.mean(), comparaison.gain.median(),
        comparaison.gain.std(), comparaison.gagne.sum(), len(comparaison)))
"""
)

code(
    """
# Moyenne des 4 plis, toutes méthodes : quelle est la meilleure baseline ?
for nom, resultats in [("Virement reçu", resultats_virement),
                       ("Annulation cash express", resultats_annulation)]:
    print("=== %s ===" % nom)
    display(resultats.groupby("methode")[["mae", "rmse", "mase", "biais"]].mean().round(3))
"""
)

md(
    """
**Virement reçu** : gain moyen **+84,9 %** contre la moyenne mobile 4 semaines,
**4 plis sur 4**. La meilleure baseline est le **prédicteur zéro** (3 932) — signe
que la série est si concentrée que ne rien prévoir bat toutes les méthodes de
niveau. La règle le bat encore de **75,2 %**.

**Annulation cash express** : gain moyen +5,9 %, mais **2 plis sur 4** et un
écart-type (10,2 pp) **supérieur au gain**. MM7 est deuxième sur six, à 1,4 % du
lissage exponentiel — soit **0,035 transaction par jour**. Elle bat en revanche
nettement le naïf saisonnier (+19 %), la persistance (+22 %) et le zéro (+39 %).

Le **MASE dépasse 1 sur 2 plis** (1,315 et 1,089) : sur les plis 1 et 2, MM7 fait
moins bien que le naïf saisonnier. C'est le coût du changement de régime du T4
2025 — la moyenne mobile 4 semaines subit exactement le même sort (1,274 et 1,243).
"""
)

# --- 7. Robustesse ------------------------------------------------------------

md(
    """
## 7. Robustesse

### 7.1 Virement reçu — segmentation paie / hors paie
"""
)

code(
    """
debut, fin = plis[0].debut_validation, plis[-1].fin_validation
segments = pd.DataFrame({
    "reel": serie_virement, "prevu": previsions_virement, "paie": est_paie,
}).loc[debut:fin].dropna()

for nom, bloc in [("Jours de paie", segments[segments.paie]),
                  ("Hors paie", segments[~segments.paie])]:
    erreur = bloc.prevu - bloc.reel
    print("[%-14s] n=%3d  MAE=%8.1f  biais=%9.1f  volume=%9.0f  ratio_volume=%.3f" % (
        nom, len(bloc), erreur.abs().mean(), erreur.mean(),
        bloc.reel.sum(), bloc.prevu.sum() / bloc.reel.sum()))
"""
)

md(
    """
Le **ratio de volume de 0,978 sur les jours de paie** est le chiffre décisif : la
règle restitue 97,8 % du volume des méga-batchs, là où les modèles à perte Poisson
n'en restituent que 13 à 29 %.

**Réserve principale de l'étude** : les 3 exceptions au report du vendredi sont
toutes **antérieures au début du pli 1** (2025-10-06). Les plis de validation ne
contiennent donc aucun cas d'exception — les gains de 73–92 % sont mesurés sur une
période où la règle a été respectée 6 fois sur 6.
"""
)

code(
    """
premier_pli = plis[0].debut_validation
exceptions = vendredis[vendredis.delai_j == 0]
print("Exceptions au report (payées le jour même) :")
print(exceptions[["mois_paie", "dernier_ouvre", "delai_j"]].to_string(index=False))
print()
print("Début du pli 1 :", premier_pli.date())
print("Toutes les exceptions sont-elles antérieures aux plis ?",
      all(pd.Timestamp(d) < premier_pli for d in exceptions.dernier_ouvre))
"""
)

md("""### 7.2 Annulation cash express — comportement sur les pics""")

code(
    """
seuil_pic = serie_annulation.loc[:plis[0].fin_entrainement].quantile(0.95)
segments_mm7 = pd.DataFrame(
    {"reel": serie_annulation, "prevu": previsions_annulation}).loc[debut:fin].dropna()

print("Seuil de pic (q95 de l'entraînement du pli 1) : %.1f\\n" % seuil_pic)
for nom, bloc in [("Pics", segments_mm7[segments_mm7.reel > seuil_pic]),
                  ("Régime normal", segments_mm7[segments_mm7.reel <= seuil_pic])]:
    erreur = bloc.prevu - bloc.reel
    print("[%-14s] n=%3d  MAE=%.2f  biais=%+.2f" % (
        nom, len(bloc), erreur.abs().mean(), erreur.mean()))
"""
)

md(
    """
Le biais de **−4,82 sur les pics** est **structurel et attendu** : une moyenne
mobile est un estimateur de niveau, elle ne peut pas anticiper un dépassement. Ce
n'est pas un défaut d'implémentation mais la limite de la classe de méthode — et
cela vaut identiquement pour toutes les baselines de niveau.
"""
)

# --- 8. Extrapolation ---------------------------------------------------------

md(
    """
## 8. Test d'extrapolation

Une règle statistique ne peut pas dépasser le niveau de son historique : elle
interpole toujours. On quantifie ce que cela coûte — et surtout **quelle part du
volume** tombe hors du domaine appris, qui est le chiffre métier.
"""
)

code(
    """
print("=== Virement reçu ===")
display(B.test_extrapolation(serie_virement, plis))
print("=== Annulation cash express ===")
display(B.test_extrapolation(serie_annulation, plis))
"""
)

md(
    """
**Virement reçu, pli 4** : une journée dépasse tout l'historique (108 155 contre
100 712) et **porte à elle seule 42 % du volume du pli**. La règle prévoit 97 899
(médiane des 3 derniers) : un déficit de 9,5 %. L'événement est absorbé sans
dégradation majeure parce que la règle prévoit le **bon ordre de grandeur** au
**bon jour** — un modèle qui aurait manqué la date aurait encaissé l'erreur
complète de 108 155.

**Annulation cash express** : seul le pli 1 sort du domaine (3 journées, 14,8 % du
volume) — le pic du T4 2025, qui explique que ce soit le seul pli où MM7 est
nettement battue.
"""
)

# --- 9. Analyse MM7 -----------------------------------------------------------

md(
    """
## 9. Analyse spécifique MM7

Conformément à la consigne, **aucune fenêtre alternative (MM3, MM5, MM14, MM28…)
n'a été testée** : ce serait une recherche d'hyperparamètre, pas une validation.
MM7 est comparée aux seules baselines officielles.

Trois éléments justifient MM7 sur le plan du **mécanisme** :

1. **L'ACF ne présente aucun pic hebdomadaire** (lag 7 = 0,281, indistinct de ses
   voisins) et décroît régulièrement. Il y a un niveau local, et rien d'autre.
2. **Le profil hebdomadaire est plat** : les méthodes qui comparent des instants
   comparables n'ont aucun signal supplémentaire à exploiter — confirmé, le naïf
   saisonnier est battu de 19 %.
3. **La fenêtre de 7 jours est cohérente avec la dérive** : le niveau bouge d'un
   facteur 3,9 en un trimestre (fenêtre courte nécessaire), mais l'intensité de
   3,2/jour exige de moyenner assez de jours pour que le bruit de Poisson ne
   domine pas. 7 jours est de plus un cycle calendaire entier, donc insensible au
   jour de semaine — souhaitable sur un profil plat.

**MM7 est cohérente avec la série et correctement définie.** Ce qu'elle n'établit
pas, c'est une supériorité sur les autres méthodes de niveau.

> **Piste future, non intégrée.** Le lissage exponentiel obtient un MAE moyen
> légèrement inférieur (2,528 vs 2,563). L'écart — 0,035 transaction/jour — est
> sans portée opérationnelle et **ne justifie pas** de modifier la décision du
> projet. Documenté comme observation, pas comme recommandation.
"""
)

# --- 10. Controles anti-fuite -------------------------------------------------

md(
    """
## 10. Contrôles anti-fuite

Deux contrôles complémentaires, qui n'attrapent pas les mêmes erreurs :

- **perturbation** — multiplier par 1 000 la valeur d'une date `t` et vérifier
  qu'aucune prévision de date ≤ `t` ne bouge. Attrape une fenêtre centrée ou un
  `shift` oublié ;
- **troncature** — recalculer la règle sur la série coupée à `t` et vérifier que
  la prévision de `t` est inchangée. Attrape une statistique ajustée sur la série
  entière, que la perturbation ponctuelle laisserait passer.
"""
)

code(
    """
controles = {
    "regle_paie": B.verifier_contrat_temporel(
        serie_virement, lambda s: B.regle_paie_mensuelle(s, feries)),
    "regle_mm7": B.verifier_contrat_temporel(serie_annulation, B.regle_moyenne_mobile),
}
pd.DataFrame(controles).T[
    ["n_essais", "violations_perturbation", "violations_troncature"]
]
"""
)

code(
    """
# Déterminisme, et vérification que le test n'a jamais été touché.
assert B.regle_moyenne_mobile(serie_annulation).equals(previsions_annulation)
assert B.regle_paie_mensuelle(serie_virement, feries).equals(previsions_virement)

fin_developpement = pd.Timestamp(config["decoupage"]["date_debut_test"]) - pd.Timedelta(days=1)
assert serie_virement.index.max() <= fin_developpement
assert serie_annulation.index.max() <= fin_developpement

print("Déterminisme            : OK")
print("Dernière date utilisée  :", serie_virement.index.max().date())
print("Début du test scellé    :", config["decoupage"]["date_debut_test"])
print("Test ouvert             : NON")
"""
)

# --- 11. Limites --------------------------------------------------------------

md(
    """
## 11. Limites

1. **Les plis de validation ne contiennent aucune exception au report du
   vendredi.** Les 3 cas historiques sont antérieurs au 2025-10-06. Le gain de
   84,9 % est mesuré dans des conditions favorables à la règle. Ordre de grandeur
   du risque : une exception non anticipée coûte deux erreurs de ~95 000, soit
   ~3 400 de MAE ajoutés — la règle passerait de ~976 à ~4 400, restant meilleure
   que le prédicteur zéro (3 932), mais de peu.
2. **7 jours de paie seulement** dans la validation réunie (224 jours) : le
   segment « paie » repose sur un très petit échantillon.
3. **2 plis sur 4 seulement sont discriminants pour MM7** : les plis 1 et 2 sont
   dominés par le changement de régime du T4 2025.
4. **Aucune p-value n'est rapportée** : avec 4 plis, un test de significativité
   n'apporterait qu'une fausse précision.
5. Le seuil de 50 000 séparant méga-batchs et flux courant est choisi par
   inspection — sans ambiguïté ici, mais c'est une convention.
"""
)

# --- 12. Verdicts -------------------------------------------------------------

md(
    """
## 12. Verdict par produit

### Virement reçu — **A : règle validée**

| | |
|---|---|
| **Hypothèse** | Flux ouvré de fond + méga-batch mensuel à date calendairement prévisible ; s'engager sur un jour bat toute méthode qui dilue la masse |
| **Preuve** | 17 événements / 17 mois portant 87 % du volume ; règle correcte sur **13/17** ; report du vendredi vérifié **6/9**, dont les **6 derniers** ; le report divise la MAE par 6,7 |
| **Performance** | MAE moyenne **976** ; MASE de 0,066 à 0,212 ; ratio de volume sur les jours de paie **0,978** |
| **Baseline** | +84,9 % vs moyenne mobile 4s ; **+75,2 % vs la meilleure baseline** (zéro) ; **4 plis / 4** |
| **Robustesse** | Gains 73–92 %, σ 8,4 pp ; deux segments sains. Réserve : aucune exception au vendredi dans les plis |
| **Dépendance métier** | Aucune pour appliquer ; convention du vendredi pour fiabiliser |

Les six critères de validation sont satisfaits.

### Annulation cash express — **B : prometteuse mais non concluante**

| | |
|---|---|
| **Hypothèse** | Comptage de faible intensité, seul signal = niveau local dérivant lentement |
| **Preuve** | ACF sans pic hebdomadaire, profil plat, niveau ×3,9 en un trimestre — hypothèse confirmée |
| **Performance** | MAE moyenne **2,563** ; MASE de 0,539 à 1,315, **> 1 sur 2 plis** |
| **Baseline** | +5,9 % vs moyenne mobile 4s mais **2 plis / 4** ; **−1,1 %** vs lissage exponentiel |
| **Robustesse** | **Insuffisante pour départager** : σ du gain (10,2 pp) > gain (5,9 pp), le signe change selon le pli |
| **Dépendance métier** | Aucune |

Le critère 3 (« bat ou égale **de manière robuste** la baseline pertinente ») n'est
pas satisfait au sens strict. Mais il faut lire ce verdict correctement : **MM7
« égale » les meilleures baselines** — les trois méthodes de niveau sont à moins de
6 % les unes des autres. Ce qui n'est pas démontré, c'est la *supériorité* de MM7,
pas son *adéquation*. Les cinq autres critères sont satisfaits.

**MM7 est donc utilisable et gelable** : bien définie, sans fuite, sans dépendance
externe, cohérente avec la structure de la série, et aucune méthode disponible ne
fait significativement mieux.
"""
)

md(
    """
---

# VERDICT GLOBAL DU SOUS-GROUPE B

**B est validé comme sous-groupe non-ML, avec deux niveaux de confiance
distincts.** Les deux produits sont confirmés en Classe 2 : aucun ne justifie un
modèle ML, et pour les deux la démonstration attendue est faite.

- **Virement reçu — validé (A).** Jour de paie = dernier jour ouvré du mois,
  reporté au lundi ouvré suivant si vendredi ; volume = médiane des 3 derniers
  événements ; autres jours = moyenne des 7 derniers jours hors paie. **Prêt à
  être gelé.**
- **Annulation cash express — retenu, non démontré supérieur (B).** Moyenne des 7
  jours précédents, fenêtre strictement passée. **Gelable**, car aucune
  alternative disponible ne fait significativement mieux.

**Pourquoi ?** Pour Virement reçu, 87 % du volume tient en 17 journées dont la
date est calendairement prévisible : s'engager sur un jour bat de 75 % la
meilleure baseline sur 4 plis sur 4, et restitue 97,8 % du volume des batchs — là
où les modèles à perte Poisson n'en restituent que 13 à 29 %. Pour Annulation cash
express, la série ne contient qu'un niveau local de très faible intensité
(3,2/jour) : il n'y a aucune structure qu'un modèle ML pourrait apprendre.

**Limites.** La performance de la règle paie est mesurée sur une fenêtre sans
aucune exception au report du vendredi, alors que 3 exceptions existent dans
l'historique. Pour MM7, la dispersion inter-plis dépasse le gain.

**Information métier manquante** — une seule, non bloquante : **la convention de
l'émetteur lorsque le dernier jour ouvré du mois tombe un vendredi.** Les données
montrent 6 reports sur 9, dont les 6 derniers consécutifs. Question à poser à
l'encadrant.

**Aucune décision du projet n'a été modifiée.** La correction apportée porte sur
un chiffre (report du vendredi 6/9 et non 5/5 ; détection 13/17 et non 16/16), pas
sur la stratégie, qui reste celle du tableau consolidé et qui est confirmée par
les mesures.

---

*Test final ouvert : **NON**. Modèle ML entraîné : **NON**. Fuite détectée :
**NON**.*
"""
)

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

SORTIE.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Ecrit : {SORTIE} ({len(cells)} cellules)")
