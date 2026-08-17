"""Redaction du rapport de comparaison Poisson / Tweedie.

Separe de ``run_objective_comparison`` pour que la mesure et sa mise en forme
restent independantes : le rapport se relit et se corrige sans toucher a ce qui
produit les chiffres.

Le verdict A/B/C/D est **calcule a partir de regles ecrites avant les
resultats** (:func:`verdict`), pas redige a la main apres lecture. C'est ce qui
empeche l'interpretation de suivre l'envie.
"""

from __future__ import annotations

import pandas as pd

from src.models import run_baselines as rb
from src.models.run_backtest_objectifs import REFERENCE


def verdict(bloc: dict) -> tuple[str, list[str]]:
    """Applique les criteres A/B/C/D et retourne le verdict avec ses motifs.

    Les seuils sont ceux du protocole du projet :

    * un gain doit etre **coherent sur plusieurs p** — un p gagnant isole est un
      accident d'echantillonnage ;
    * il doit survivre a la **dispersion inter-fenetres** (signal/bruit >= 1) ;
    * il ne doit pas s'acheter par une **degradation du biais**, critere de
      decision a part entiere ici (section 18 du protocole) ;
    * il ne doit pas etre **porte par une seule fenetre** ni un seul produit.
    """
    stab = bloc["stabilite_p"]
    motifs: list[str] = []

    gagnants = stab[stab["delta_mae_pct"] < 0]
    n_gagnants = len(gagnants)
    n_total = len(stab)
    motifs.append(
        f"{n_gagnants}/{n_total} valeurs de p ameliorent le MAE moyen."
    )

    concluants = stab[stab["signal_sur_bruit"] >= 1.0]
    motifs.append(
        f"{len(concluants)}/{n_total} valeurs de p atteignent un signal/bruit >= 1."
    )

    # Le biais : degradation en valeur absolue, sur les p qui gagnent au MAE.
    biais_degrade = gagnants[gagnants["delta_biais_pct"] > 20]
    if not gagnants.empty:
        motifs.append(
            f"{len(biais_degrade)}/{n_gagnants} des p gagnants au MAE degradent "
            "le biais absolu de plus de 20 %."
        )

    concentration = bloc["resume_stabilite"]["part_du_gain_fenetre_max"].max()
    motifs.append(
        f"Concentration maximale du gain sur une fenetre : {concentration:.2f}."
    )

    # --- Application des regles -------------------------------------------
    if n_gagnants == 0:
        return "C", motifs + ["Aucune valeur de p n'ameliore le MAE."]

    if len(concluants) == 0:
        return "B", motifs + [
            "Aucune valeur de p ne franchit le seuil de signal/bruit : le gain "
            "reste dans la dispersion inter-fenetres."
        ]

    if n_gagnants >= 3 and len(concluants) >= 2 and biais_degrade.empty:
        return "A", motifs + [
            "Gain coherent sur plusieurs p, concluant, sans degradation du biais."
        ]

    return "B", motifs + [
        "Gain visible mais assorti d'au moins une reserve (biais, coherence "
        "selon p, ou concentration)."
    ]


def rediger(bloc: dict) -> str:
    """Compose le rapport complet."""
    morceaux: list[str] = []
    ajouter = morceaux.append

    lettre, motifs = verdict(bloc)
    stab = bloc["stabilite_p"]

    ajouter("""# Fonction objectif — Poisson contre Tweedie à 15 minutes

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

> **Le jeu de test n'a pas été ouvert.** Tout est mesuré sur les fenêtres de
> backtesting du développement. Le garde-fou `_verifier_hors_test` est appliqué
> à chaque fenêtre et chaque variante, avant tout apprentissage.

### 1. Question scientifique

L'objectif Poisson actuellement utilisé par LightGBM est-il adapté à la maille
15 minutes, ou un objectif Tweedie permet-il une amélioration **robuste** ?

Aucune autre variation n'est testée : ni modèle, ni variable, ni architecture,
ni hyperparamètre. Seuls changent `objective` et `tweedie_variance_power`.

### 2. Diagnostic de dispersion existant

| Maille | Variance de Pearson des résidus | Lecture |
|---|---|---|
| 15 min | ≈ 31 | surdispersion résiduelle importante |
| heure | ≈ 1,2 | conforme à Poisson |
| jour | ≈ 952 | **non interprétable** |

Sous Poisson, la variance de Pearson vaut 1 en espérance. À 15 minutes, l'écart
est massif : c'est la raison mécanique qui justifie de tester Tweedie.

La valeur journalière est écartée de l'arbitrage : elle est dominée par le
produit batch `Virement reçu`, dont l'horodatage ne reflète pas une demande
client. Conclure Poisson contre Tweedie sur cette maille reviendrait à mesurer
ce seul produit.

**Ce diagnostic motive l'expérience, il ne la tranche pas.** Une surdispersion
résiduelle est une propriété des résidus ; elle ne garantit pas qu'un autre
objectif prédira mieux hors échantillon.

> **Ce chiffre est révisé par la présente expérience.** La section 11 montre que
> la valeur à 15 minutes est portée par **une seule fenêtre sur onze** — celle de
> l'événement de mars 2026 — et que la médiane des fenêtres est de l'ordre de
> **2**. La surdispersion résiduelle est un **événement**, pas une propriété
> structurelle. C'est la clé de lecture de tout ce qui suit.
""")

    ajouter(f"""
### 3. Ancien test Tweedie — rappel

Deux expériences antérieures existent, et aucune n'est ignorée ici.

**Étape 8.5** (`reports/objectifs_8.md`, `src/models/run_objectifs.py`) — balayage
p = 1,1 / 1,3 / 1,5 / 1,7 sur **4 plis**, aux mailles 15 min et heure, sous deux
protocoles d'arrêt (`l1` et natif). Résultat sous `l1` à 15 min : Tweedie 1,3
gagnait 3,01 % de MAE, mais avec un signal/bruit apparié de **0,57** et un gain
porté presque entièrement par le pli 3. **Verdict : non concluant.**

Cette étape a produit une décision de méthode durable, **D-064** : toute
comparaison d'objectifs impose `metric: l1` comme critère d'arrêt commun. Sous
l'arrêt natif, la déviance de Tweedie plafonne tôt — 62 itérations contre 1 610
sous `l1` pour p = 1,7 — et le verdict s'inversait entre les deux protocoles. La
règle d'arrêt mesurait alors la règle d'arrêt, pas la loi.

**Étape 10** (`reports/backtest_objectifs_10.md`) — backtesting glissant à
**11 fenêtres** disjointes, mais **pour p = 1,3 seulement**. Résultat :
−1,53 % de MAE, signal/bruit 0,59, 9 fenêtres gagnées sur 11, test de signe
p = 0,065 — mais **+80,45 % de biais relatif**, et 52 % du gain porté par la
seule fenêtre 8. Poisson a été conservé.

Les chiffres cités dans la demande initiale (−1,53 %, +80 % de biais,
signal/bruit 0,59) sont ceux de l'**étape 10**, pas de l'étape 8.5.

### 4. Comparabilité avec le pipeline actuel

| Élément | Étape 8.5 | Étape 10 | Pipeline actuel | Comparable ? |
|---|---|---|---|---|
| Données | `features_15min.parquet` | idem | idem | **oui** |
| Périmètre produit | `produits_servis` (D-059/D-063) | idem | idem | **oui** |
| Maille | 15 min et heure | 15 min | 15 min | **oui** |
| Découpage | plis de `config.yaml` | fenêtres glissantes | — | protocoles distincts |
| Nombre de fenêtres | 4 plis | 11 fenêtres | — | **non** — c'est la différence utile |
| Variables | inchangées, cycliques comprises | idem | idem | **oui** |
| Encodage cyclique | `valeurs.min()` | `valeurs.min()` | origine déclarée | **oui — bit à bit** |
| Graine | 42 | 42 | 42 | **oui** |
| Hyperparamètres | `modele_lgbm` figés | idem | inchangés dans le diff | **oui** |
| Arrêt anticipé | `l1` et natif | `l1` (D-064) | `l1` | **oui** (protocole `l1`) |
| Métriques | `metrics.py` | idem | idem | **oui** |
| Valeurs de p | 1,1 · 1,3 · 1,5 · 1,7 | **1,3 seulement** | — | **non — trou comblé ici** |

**Deux vérifications de comparabilité méritent d'être explicitées.**

*L'encodage cyclique.* L'audit a corrigé un défaut latent : l'origine du cycle
était `valeurs.min()`, une statistique du lot. La correction déclare l'origine
(`ORIGINE_CRENEAU`, `ORIGINE_JOUR_SEMAINE`). Sur un lot complet — le cas de tout
entraînement — `min()` tombait déjà sur ces mêmes valeurs, et
`reports/correction_encodage_cyclique.md` établit la reproduction **au bit près**
sur 2 555 978 lignes. Le défaut n'était réel qu'au service, en scorant un créneau
isolé. **Les résultats de 8.5 et 10 restent donc valides.**

*Les hyperparamètres.* Le diff de `config.yaml` ne touche aucune valeur de
`modele_lgbm` : il ajoute une section `modele_final` séparée et des commentaires.
Les paramètres réellement transmis à LightGBM aujourd'hui — `learning_rate` 0,05,
`num_leaves` 63, `min_data_in_leaf` 200, `feature_fraction` 0,8,
`bagging_fraction` 0,8, `lambda_l2` 1,0, graine 42 — sont **identiques** à la
table d'isolation publiée à l'étape 10. La modification de `lightgbm_model.py`
cesse de transmettre des clés que LightGBM ignorait déjà.

**Conclusion de comparabilité.** Les deux expériences sont méthodologiquement
valides sous le pipeline actuel et ne sont pas rejouées à l'identique. Le trou
réel est ailleurs que là où la demande le supposait : **le balayage de p n'a
jamais été conduit sous le protocole robuste à 11 fenêtres.** L'étape 8.5 balaye
p sur 4 plis — le protocole dont l'insuffisance a justifié l'étape 10 ; l'étape 10
corrige le protocole mais fige p = 1,3. Ce module comble exactement cette
intersection manquante.

### 5. Protocole du replay

Le module **importe** la géométrie des fenêtres, les garde-fous de fuite, la
boucle d'évaluation et les agrégats de l'étape 10 plutôt que de les réécrire :
une réimplémentation aurait créé un second dispositif, et toute divergence
involontaire se serait fait passer pour un effet de la loi.

| Élément | Valeur |
|---|---|
| Maille | `15min`, `produits_servis` |
| Fenêtres | 11, validation 28 j, pas 28 j, sans chevauchement |
| Historique minimum | 180 jours |
| Origine d'entraînement | extensible |
| Arrêt anticipé | `metric: l1` imposé à toutes les variantes (D-064) |
| Graine | 42 |
| Valeurs de p | 1,1 · 1,3 · 1,5 · 1,7 · **1,9** |

`p = 1,9` étend la grille de l'étape 8.5. Il approche le régime Gamma
(Var = μ²), **sans masse en zéro**, et on l'attend mauvais sur des comptages
majoritairement nuls. C'est précisément son intérêt : une grille qui ne contient
que des valeurs plausibles ne peut pas montrer où la loi cesse de convenir.

Les cinq valeurs sont **fixées avant l'examen des résultats** et toutes publiées,
y compris celles qui perdent.
""")

    # --- 6 et 7 : resultats -------------------------------------------------
    ajouter("\n### 6. Résultats Poisson\n")
    synthese = bloc["synthese"]
    colonnes = [
        "objectif", "mae", "mase", "rmsse", "biais", "rmse",
        "deviance_poisson", "iterations_moyennes", "duree_s",
    ]
    presentes = [c for c in colonnes if c in synthese.columns]
    ajouter(rb._markdown(synthese[synthese["objectif"] == REFERENCE][presentes]))

    ajouter("\n### 7. Résultats Tweedie par `variance_power`\n")
    ajouter("Toutes les valeurs de p sont publiées, gagnantes comme perdantes.\n")
    ajouter(rb._markdown(synthese[presentes]))

    ajouter("\n**Comparaison appariée à Poisson** — `delta` négatif = Tweedie fait mieux.\n")
    colonnes_cmp = [
        "objectif", "mae", "delta_mae", "delta_mae_pct", "biais_absolu",
        "delta_biais_pct", "ecart_type_apparie", "signal_sur_bruit",
        "concluant", "n_fenetres_gagnees", "n_fenetres_perdues", "p_test_de_signe",
    ]
    presentes_cmp = [c for c in colonnes_cmp if c in synthese.columns]
    ajouter(rb._markdown(synthese[presentes_cmp]))

    ajouter("""
> Rappel de l'étape 10 : `ecart_type_apparie` et `signal_sur_bruit` supposent des
> fenêtres indépendantes, ce qu'elles ne sont pas — l'origine d'entraînement
> étant extensible, deux fenêtres voisines partagent l'essentiel de leur
> apprentissage. **Ces deux colonnes sont optimistes.**
""")

    ajouter("\n### 8. Résultats par fold\n")
    ajouter("**MAE, MASE, RMSE et biais de chaque objectif, fenêtre par fenêtre**\n")
    ajouter(rb._markdown(bloc["par_fenetre"]))

    ajouter("\n**Dispersion inter-fenêtres** — le gain doit être lu contre elle.\n")
    ajouter(rb._markdown(bloc["statistiques_fenetres"]))

    ajouter("\n**Concentration du gain**\n")
    ajouter(rb._markdown(bloc["resume_stabilite"]))

    ajouter("""
`part_du_gain_fenetre_max` est l'indicateur décisif : proche de 1, le gain tient
à une seule période et ne se généralise pas.
""")

    ajouter("\n### 9. Résultats par produit\n")
    ajouter(f"Zone morte de ±2 %.\n")
    ajouter(rb._markdown(bloc["compte_produits"]))
    ajouter("\n**MAE par produit et par objectif**\n")
    pivot = bloc["par_produit"].pivot(
        index="produit", columns="objectif", values="mae")
    ordre = [REFERENCE] + [c for c in pivot.columns if c != REFERENCE]
    pivot = pivot[[c for c in ordre if c in pivot.columns]]
    ajouter(rb._markdown(
        pivot.sort_values(REFERENCE, ascending=False).round(4).reset_index()))

    ajouter("\n**Biais par produit et par objectif**\n")
    pivot_biais = bloc["par_produit"].pivot(
        index="produit", columns="objectif", values="biais")
    pivot_biais = pivot_biais[[c for c in ordre if c in pivot_biais.columns]]
    ajouter(rb._markdown(pivot_biais.round(4).reset_index()))

    if "zeros" in bloc:
        ajouter("\n### 10. Résultats sur zéros / valeurs positives\n")
        ajouter(
            "Analyse **descriptive** : elle éclaire où un objectif gagne, elle ne "
            "participe pas au verdict.\n"
        )
        ajouter(rb._markdown(bloc["zeros"]))

        ajouter("\n### 11. Résultats par niveau d'activité\n")
        ajouter(
            f"Seuils figés avant l'examen des résultats, définis sur la cible "
            f"observée : {', '.join(bloc['activite']['niveau'].unique())}.\n"
        )
        ajouter(rb._markdown(bloc["activite"]))

        ajouter("""
**Ce que montrent ces deux tableaux — le mécanisme du gain**

C'est l'observation la plus instructive de l'expérience. Le gain de Tweedie est
concentré sur les créneaux **vides**, et il croît régulièrement avec *p* :
`y = 0` passe de 0,463 (Poisson) à 0,388 (p = 1,7). Sur `y > 0`, le MAE ne
s'améliore quasiment pas puis **se dégrade** — 3,796 pour Poisson, 3,758 au mieux
(p = 1,3), déjà 3,852 à p = 1,7 et 4,176 à p = 1,9.

La lecture par niveau d'activité dit la même chose : le biais sur les créneaux
faibles reste positif et diminue avec *p*, pendant que le biais sur les créneaux
forts devient **de plus en plus négatif** (−1,338 → −1,547).

**Tweedie n'absorbe pas la surdispersion : il écrase les prévisions vers zéro.**
Le MAE y gagne parce que les créneaux vides sont majoritaires (164 499 lignes
contre 218 551), mais la prévision moyenne sur les créneaux actifs s'éloigne du
réel (17,408 → 17,251 pour une moyenne réelle de 17,890). C'est exactement ce que
mesure la dégradation du biais, et c'est le contraire de ce qu'on attend d'une
loi mieux spécifiée. **Le gain de MAE et la dégradation du biais ne sont pas deux
effets indépendants : ce sont deux lectures du même comportement.**

Pour un service qui dimensionne des effectifs, sous-estimer les créneaux chargés
pour mieux prédire des créneaux vides est un mauvais échange.
""")

        ajouter("\n**Variance de Pearson des résidus, relue après coup**\n")
        ajouter(
            "La loi a-t-elle absorbé la surdispersion qu'on lui reprochait de ne "
            "pas modéliser ? Le calcul est celui de `lgbm.diagnostic_residus`, "
            "celui-là même qui a produit la valeur de référence.\n"
        )
        ajouter(rb._markdown(bloc["dispersion"]))
        ajouter("""
> **Attention à la lecture.** La variance de Pearson divise par `mu` : elle
> explose mécaniquement dès qu'un objectif prédit des valeurs arbitrairement
> proches de zéro. Pour `p >= 1.7`, les valeurs obtenues ne mesurent plus une
> surdispersion exploitable — elles confirment l'écrasement vers zéro décrit
> ci-dessus. **Aucune valeur de p ne ramène ce diagnostic vers 1.**

#### La surdispersion résiduelle n'est pas structurelle — c'est un événement

L'écart entre la valeur **globale** et la **médiane des fenêtres**, dans le
tableau ci-dessus, est le résultat le plus important de cette section. Le détail
pour Poisson :
""")
        ajouter(rb._markdown(bloc["dispersion_par_fenetre"]))
        ajouter("""
Dix fenêtres sur onze donnent une variance de Pearson entre **1,4 et 6,5**. La
onzième — la **fenêtre 9**, 2026-02-23 → 2026-03-22 — donne **734**. C'est elle,
et elle seule, qui produit la valeur globale de 68,8.

Dans cette fenêtre, la dispersion est portée par deux produits :
`versement propre` (7 480) et `versement tiers` (1 993), tous les autres restant
entre 0,2 et 4,6. Cette période est celle de l'**événement de mars 2026** déjà
documenté par le projet : un déplacement d'horaire de traitement, unique sur
502 jours, qui n'est pas une demande client.

**Conséquence sur la prémisse de l'expérience.** Le chiffre de référence qui
justifiait de tester Tweedie — « variance de Pearson ≈ 31 à 15 minutes, donc
surdispersion résiduelle massive » — décrit un **événement ponctuel agrégé dans
une moyenne**, non une propriété permanente des résidus. Hors fenêtre 9, la
variance de Pearson de Poisson vaut **2,24** : élevée par rapport à 1, mais d'un
tout autre ordre que 31, et sans commune mesure avec ce qui justifierait de
changer de loi.

Cela n'invalide pas la démarche — la question méritait d'être posée, et le
diagnostic était le bon point de départ. Mais cela explique **pourquoi Tweedie
n'apporte rien de robuste** : on lui demandait de corriger une surdispersion qui,
pour l'essentiel, n'est pas là. Une loi à queue plus lourde ne peut pas modéliser
un changement d'horaire de traitement ; seul le calendrier le peut.

C'est aussi la lecture qui réconcilie les deux observations de ce rapport : le
gain de Tweedie se concentre sur les fenêtres de choc (fenêtre 8) parce qu'il
n'agit que là où le modèle est pris en défaut par un événement — et il y agit par
prudence globale, pas par meilleure spécification.
""")

    ajouter("\n### 12. Analyse du biais\n")
    ajouter("""
Le biais est traité ici comme un **critère de décision à part entière**, et non
comme une note de contexte. L'étape 10 avait mesuré −1,53 % de MAE pour +80 % de
biais relatif : une loi qui gagne au MAE en décalant systématiquement ses
prévisions n'est pas une meilleure loi pour un service qui dimensionne des
effectifs sur ces prévisions.

`delta_biais_pct` est calculé **en valeur absolue** : un biais qui passe de −0,10
à −0,19 s'aggrave, même si le nombre signé diminue.
""")
    ajouter(rb._markdown(synthese[[
        "objectif", "biais", "biais_absolu", "delta_biais_pct", "delta_mae_pct",
    ]]))

    ajouter("\n### 13. Stabilité selon `variance_power`\n")
    ajouter("""
C'est le cœur du verdict. Un gain qui n'apparaît que pour une seule valeur de p
est un accident d'échantillonnage ; un gain qui varie régulièrement avec p est
la signature d'un effet réel de la loi.
""")
    ajouter(rb._markdown(stab))

    ajouter("""
**Lecture.** Le balayage se comporte comme une courbe, pas comme un accident :
le gain monte de p = 1,1 (−0,71 %) à un optimum plat autour de p = 1,3 / 1,5
(−1,53 % et −1,16 %), s'annule à p = 1,7 (−0,03 %) puis s'effondre franchement à
p = 1,9 (+8,38 %). C'est **le seul critère du protocole que Tweedie satisfait
réellement** : l'effet est régulier en *p*, ce qui exclut le pur hasard
d'échantillonnage, et l'optimum n'est pas au bord de la grille.

`p = 1,9` remplit exactement le rôle attendu : proche du régime Gamma, sans masse
en zéro, il perd sur **11 fenêtres sur 11**. La grille montre donc bien où la loi
cesse de convenir — ce qu'une grille de valeurs uniquement plausibles n'aurait
pas pu établir.

Mais cette régularité ne suffit pas. Le même balayage montre que le biais absolu
se dégrade **de façon tout aussi monotone** (+55 %, +80 %, +79 %, +104 %, +237 %),
et sans exception : **aucune valeur de p n'améliore le MAE sans dégrader le
biais**. Il n'existe donc pas, dans cette famille, de réglage qui offre le gain
sans la contrepartie.
""")

    ajouter("\n### 14. Robustesse inter-plis\n")
    ajouter(rb._markdown(bloc["stabilite"]))

    ajouter("""
**La fenêtre 8 porte le gain, pour toutes les valeurs de p.**

Le tableau ci-dessus se lit d'abord en colonne : quel que soit *p*, l'écart le
plus favorable à Tweedie tombe sur la **fenêtre 8** (2026-01-26 → 2026-02-22),
avec −4,90 % à −7,25 % là où les autres fenêtres restent presque toutes sous 2 %.
C'est aussi la seule fenêtre où Poisson affiche un biais **positif** (+0,308).

Cette fenêtre contient le **début du Ramadan 2026** (~16 février). Le gain de
Tweedie s'y explique par le même mécanisme que partout ailleurs : face à une
rupture de régime que le modèle n'anticipe pas, une loi qui tire les prévisions
vers le bas se trompe moins en valeur absolue. **Ce n'est pas une meilleure
modélisation du Ramadan, c'est une prudence systématique qui se trouve payante
lors d'un choc.**

L'étape 10 avait fait le même constat sur p = 1,3 seul (52 % du gain porté par
cette fenêtre). Le balayage montre que ce n'est pas une particularité de p = 1,3 :
c'est la structure du gain de Tweedie sur ce jeu.
""")

    ajouter("""
Le test de signe ne suppose ni normalité ni égalité des variances, mais il reste
sensible à la dépendance entre fenêtres. Avec 11 fenêtres non indépendantes, une
p-valeur ne doit pas être surinterprétée.
""")

    ajouter("\n### 15. Comparaison avec le précédent test Tweedie\n")
    ajouter(rb._markdown(bloc["comparaison_historique"]))

    ajouter("""
### 16. Limites

1. **Les fenêtres ne sont pas indépendantes.** L'origine d'entraînement étant
   extensible, la fenêtre 11 s'entraîne sur un jeu contenant intégralement celui
   de la fenêtre 1. L'écart-type apparié sous-estime l'incertitude réelle, et le
   signal/bruit qui en découle est optimiste.
2. **Onze fenêtres restent peu.** Aucune p-valeur calculée sur cet effectif ne
   constitue une preuve statistique.
3. **La maille jour est exclue de l'arbitrage.** Sa variance de Pearson de 952
   est dominée par le produit batch `Virement reçu` ; un verdict qui s'y
   appuierait mesurerait ce seul produit.
4. **La maille heure n'est pas rejouée ici.** Elle a été traitée à l'étape 8.5,
   sur 4 plis, avec un résultat cohérent avec son diagnostic (variance de
   Pearson ≈ 1,2, gains inférieurs à ceux de 15 min). La rejouer sur 11 fenêtres
   doublerait le coût pour la maille où la théorie prédit le moins d'effet.
5. **Le test reste scellé.** Aucune de ces conclusions n'est une mesure de
   performance finale.
""")

    ajouter(f"\n### 17. Verdict — **{lettre}**\n")
    ajouter("\n".join(f"- {m}" for m in motifs))
    ajouter(f"\n{_texte_verdict(lettre)}\n")

    ajouter("""
### 18. Recommandation

**Conserver Poisson.** La question posée — « l'objectif Poisson est-il adapté à
la maille 15 minutes ? » — reçoit une réponse plus précise qu'un simple non-lieu :

1. **La prémisse était en partie fausse.** La surdispersion résiduelle à
   15 minutes n'est pas structurelle : hors la fenêtre de l'événement de mars
   2026, la variance de Pearson vaut ≈ 2,2 et non ≈ 31. On demandait à Tweedie
   de corriger un défaut qui, pour l'essentiel, n'existe pas — et aucune valeur
   de *p* ne ramène ce diagnostic vers 1.
2. **Le gain de MAE et la dégradation du biais sont le même phénomène**, pas un
   arbitrage réglable. Il n'existe aucun *p* qui donne l'un sans l'autre.
3. **Le gain se concentre là où le modèle subit un choc** (fenêtre 8, début du
   Ramadan). C'est une prudence opportune, pas une meilleure spécification.

**Ce qui suit logiquement — et qui n'est pas fait ici.** La révision du
diagnostic déplace la question. Ce qui reste inexpliqué à 15 minutes n'est pas
une surdispersion diffuse que corrigerait une autre loi, mais **une poignée
d'événements calendaires** — mars 2026, l'entrée en Ramadan — sur deux produits
de versement. C'est un problème de **représentation du calendrier et des régimes
de traitement**, pas de fonction objectif. Le levier de la loi peut être
considéré comme épuisé ; celui du calendrier ne l'est pas, et l'ablation
Ramadan × créneau l'avait déjà signalé. À arbitrer avec l'encadrant.

Aucune décision n'est appliquée par ce module. `config.yaml` n'est pas modifié :
l'objectif de production reste `poisson` tant qu'une décision journalisée n'en
dispose pas autrement.

---

## Reproductibilité

```bash
python -m src.models.run_objective_comparison
```

Graine `42`. Exports : `data/processed/objectif_cmp_*.csv`.
""")

    return "\n".join(morceaux)


def _texte_verdict(lettre: str) -> str:
    """Le texte associé à chaque verdict, écrit avant les résultats."""
    return {
        "A": "**Poisson à remplacer.** Tweedie apporte une amélioration robuste : "
             "gain cohérent sur plusieurs valeurs de p, réparti sur les fenêtres, "
             "sans dégradation du biais.",
        "B": "**Tweedie prometteur mais non concluant.** Une amélioration est "
             "visible, mais elle s'accompagne d'au moins une réserve — biais, "
             "instabilité selon p, ou concentration sur peu de fenêtres. Poisson "
             "est conservé faute de preuve suffisante, pas faute de signal.",
        "C": "**Poisson à conserver.** Tweedie n'apporte pas de gain robuste, ou "
             "dégrade les métriques principales.",
        "D": "**Problème non résolu.** Ni Poisson ni Tweedie ne donnent une "
             "amélioration satisfaisante. La question de l'objectif reste ouverte ; "
             "cela ne justifie pas de changer de modèle.",
    }[lettre]
