# Entraînement final du modèle horaire — modèle C

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

> ## ⚠️ LE TEST SCELLÉ N'A PAS ÉTÉ OUVERT
>
> `charger_test()` n'a été appelé nulle part. **Aucune performance de test ne
> figure dans ce rapport**, et aucune métrique n'a été calculée sur la période
> 2026-05-18 → 2026-07-27. L'artefact est **gelé** et son empreinte SHA-256
> publiée ci-dessous **avant** toute évaluation.
>
> ```
> ENTRAÎNEMENT FINAL → ARTEFACT GELÉ → SHA-256 → ÉVALUATION DU TEST (étape suivante)
> ```

| | |
|---|---|
| Notebook | [`notebooks/10_modele_final_heure.ipynb`](../notebooks/10_modele_final_heure.ipynb) (30 cellules, exécuté sans erreur) |
| Générateur | `notebooks/build_modele_final_heure.py` |
| Pipeline | `src/models/run_final_heure.py` |
| Tests | `tests/test_run_final_heure.py` — 50 tests, tous verts |
| Décision | **D-067**, `docs/decisions.md` |
| Artefact | `models/final_heure.txt` |
| Métadonnées | `models/final_heure_metadonnees.json` |

---

## 1. Pourquoi le modèle C existe

Le projet couvre 46 produits aux comportements très hétérogènes. La Classe 1 —
les produits pour lesquels un modèle ML est adapté — s'est scindée en
sous-groupes qui **ne se prévoient pas à la même maille** :

| Sous-groupe | Produits | Maille | Modèle |
|---|---:|---|---|
| **A** | 13 denses | 15 min | Modèle 1 — LightGBM Poisson (**final et gelé**) |
| **C** | **5 intermédiaires** | **1 h** | **Modèle 2 — le présent modèle** |
| B | 2 (1 série réelle, éteinte) | — | aucun ; règle non-ML proposée |

Les 5 produits du groupe C sont trop creux pour être prévus à 15 minutes, mais
trop structurés pour être abandonnés à la maille jour. Un modèle **global
multi-produits** les traite ensemble : `produit` étant une catégorielle native,
les cinq séries se mutualisent tout en restant différenciées — l'option « un
modèle par produit » a été instruite et rejetée (coût ×5, bénéfice nul).

**Les 5 produits** : `Virement émis vers un confrère`, `Virement émis vers AWB`,
`distribution cash express`, `resiliation`, `Alimentation carte Floussy Propre`.

La liste n'est écrite **ni dans le code, ni dans `config.yaml`** : elle se déduit
de `maille_prevision` via `maille_du_produit`, source unique de vérité. Seul
l'effectif attendu (5) est déclaré, comme contrôle — un produit déporté vers une
autre maille sans décision fait échouer le pipeline au lieu de le laisser dériver.

## 2. Pourquoi la maille heure

Question tranchée avant cette étape, et **non rejouée ici**. Elle est rappelée
parce qu'elle conditionne tout le reste :

| Maille | Bat la meilleure baseline | Gain médian |
|---|---|---:|
| **heure** | **5 / 5** | **+6,1 %** |
| 15 min | **0 / 5** | −46,4 % |

À 15 minutes, 82 à 93 % des créneaux de ces produits sont vides : le prédicteur
zéro y obtient un excellent MAE pour une valeur métier nulle. À l'heure, le signal
redevient exploitable produit par produit.

La **restitution** 15 minutes reste possible par **clé uniforme ÷4** — méthode
démontrée séparément (les 5 produits sont statistiquement uniformes intra-heure,
χ² p = 0,065 à 0,768, et le profil appris n'apporte rien). C'est une étape de
service, distincte de l'apprentissage, et hors périmètre de ce rapport.

Source : `reports/modelisation_sous_groupe_C.md`, `reports/selection_modeles_finaux.md` §4.

## 3. Pourquoi LightGBM Poisson

Décision déjà prise (`reports/selection_modeles_finaux.md`), rappelée pour la
traçabilité.

**Pourquoi LightGBM** : les trois alternatives de boosting, mesurées sur le
protocole officiel, dégradent toutes le MAE — XGBoost +5,97 %, CatBoost +4,45 %,
HistGB +10,73 % — et perdent 10 ou 11 fenêtres sur 11. *L'implémentation du
booster n'est pas un levier.* LightGBM apporte en outre les catégorielles natives
(`produit` sans one-hot) et une importance de variables exploitable.

**Pourquoi Poisson** : il détient le **meilleur biais de tous les modèles testés**.
C'est le critère qui a tranché la sélection — pas le MAE. Pour un objectif de
dimensionnement de guichets, une prévision légèrement moins précise mais bien
calibrée vaut mieux qu'une prévision plus précise qui sous-estime
systématiquement l'affluence.

**Pourquoi pas Tweedie sur C** : choix argumenté, pas une omission. La variance de
Pearson à l'heure vaut **1,188** pour 1,000 attendu sous Poisson, et le rapport
variance/moyenne des 5 produits (1,31 à 1,70) en fait le régime le plus proche de
Poisson du catalogue. La surdispersion qui justifiait la question se situe à
15 minutes — et elle y est portée par **une seule fenêtre sur onze**.

**Pourquoi pas Optuna** : D-061. L'apport mesuré à l'heure est de **+0,49 %**, deux
ordres de grandeur sous la dispersion inter-plis. Les hyperparamètres restent ceux,
figés, de `modele_lgbm`.

## 4. Pourquoi 43 variables

**Ce n'est pas un sous-ensemble des 47 du modèle A**, et c'est le point le plus
facile à se tromper. Les décalages et les fenêtres glissantes sont définis **en
pas de la maille** (`features.lags_slots`, `features.rolling_windows`) :

| Modèle A — 15 min | Modèle C — heure | Rôle |
|---|---|---|
| `lag_1` (t−15 min) | `lag_1` (t−1 h) | période précédente |
| `lag_96` | **`lag_24`** | même créneau, la veille |
| `lag_672` | **`lag_168`** | même créneau, semaine précédente |
| `moy_4/24/96/672` | **`moy_3/12/24/168`** | fenêtres courte → hebdomadaire |

35 variables sont communes, 8 sont propres à C, 12 sont propres à A. La
correspondance est **fonctionnelle, jamais nominale** — transposer les 47 aurait
été une erreur.

La liste n'est pas un choix discrétionnaire : elle est **imposée par la maille**
via `colonnes_explicatives`. Aucune recherche de variables n'a été relancée pour
cette étape — trois ablations indépendantes (ratios, dynamique, variables 8.4)
concluent que le canal features est saturé.

**Leur ordre fait partie du contrat.** Il diffère de celui du modèle A dès la 2ᵉ
position (`creneau` y est en 2ᵉ, contre 4ᵉ à 15 minutes). LightGBM stocke ses
variables par position : un jeu horaire servi dans l'ordre 15 minutes prédirait
faux **sans lever la moindre erreur**. Le notebook vérifie explicitement que le
garde-fou de C refuse le jeu de A **et réciproquement**.

## 5 et 6. Les 300 itérations — pourquoi, et comment elles ont été déterminées

Le modèle final n'a **aucune fenêtre de validation** : `num_iterations` ne peut
pas être découvert par arrêt anticipé, il doit être fixé à l'avance.

La règle appliquée est celle, **pré-enregistrée**, du modèle A :
*minimiser le regret moyen sur `mae_projet`* — moyenne non pondérée par produit
(D-026), le regret d'un pli étant l'écart relatif entre son MAE à *n* et le
meilleur MAE qu'il pouvait atteindre. **Aucune règle nouvelle n'a été inventée
pour C**, et le chiffre n'a jamais été ajusté après observation d'un résultat de
test.

Mesure sur les **4 plis officiels** (non modifiés), hyperparamètres figés,
graine 42, `metric: l1` (D-064) :

| Itérations | Regret moyen % | Regret max % | `mae_projet` moyen | Biais moyen | Ratio volume |
|---:|---:|---:|---:|---:|---:|
| 100 | 2,595 | 3,521 | 0,6682 | −0,0298 | 0,972 |
| 200 | 0,417 | 0,979 | 0,6548 | −0,0196 | 0,972 |
| 250 | 0,246 | 0,848 | 0,6537 | −0,0209 | 0,969 |
| **300** | **0,176** | **0,615** | **0,6532** | **−0,0241** | **0,966** |
| 400 | 0,225 | 0,301 | 0,6533 | −0,0271 | 0,964 |
| 600 | 0,212 | 0,488 | 0,6531 | −0,0380 | 0,951 |
| 2000 | 1,023 | 1,955 | 0,6583 | −0,0766 | 0,897 |

> **Ces chiffres sont des performances de BACKTESTING, sur le développement.**
> Ils sont rappelés **uniquement** comme justification du choix de 300, jamais
> comme performance du modèle final.

Deux remarques de lecture, qui **ne modifient pas** le résultat :

1. Le critère **minimax** donnerait 400 (regret max 0,301 %). Le projet retient
   le regret **moyen**, comme pour A ; 400 est mentionné pour transparence.
2. Le biais et le ratio de volume se dégradent **de façon monotone** avec les
   itérations (ratio 0,972 à 100 → 0,897 à 2000 : sous-prévision croissante).
   300 se situe dans la zone où le MAE est plat *et* le biais encore contenu —
   cohérent avec le critère qui a tranché la sélection finale.

Les `best_iteration` des 4 plis s'étalent de 171 à 229, les optima par pli de
250 à 600 : dispersion d'un facteur **2,4**, nettement plus resserrée que le
facteur 4,4 observé sur A. Leur moyenne aurait été un choix par défaut, pas un
choix raisonné.

Détail complet : `reports/audit_modele_A_preparation_C.md` §C3.

## 7. Comment le leakage a été contrôlé

### Étanchéité du test scellé — trois barrières

1. **`decouper_developpement`** filtre sur `date < 2026-05-18` ;
2. **`verifier_hors_test`** *constate* que le filtre a opéré, sur le **maximum des
   dates réellement présentes** — pas sur les bornes théoriques d'un découpage.
   Il est appelé **quatre fois** : au chargement, à la préparation, à
   l'entraînement, et sur le jeu de travail final ;
3. **contrôle textuel** : un test vérifie que `charger_test` n'apparaît dans
   **aucun code** du module (commentaires et docstrings exclus du scan), et
   qu'aucun `read_parquet` direct ne court-circuite le découpage.

C'est le garde-fou le plus important du dispositif : une fuite de test ne laisse
**aucune trace mesurable**. Le modèle s'améliorerait silencieusement, et le
chiffre publié serait optimiste sans qu'aucune métrique ne le signale.

**Résultat : `max(date_train) = 2026-05-17` < `2026-05-18`.** ✅

### Fuite temporelle dans les variables

L'audit complet — 20 contrôles de reconstruction indépendante à partir de la cible
brute, sur les 5 produits — a été mené sur ce jeu horaire :
`reports/audit_modele_A_preparation_C.md` §C2. **Aucune fuite détectée**, écart
maximal 3,8 × 10⁻⁷ (précision `float32`). Le mécanisme est structurellement sain :
`ajouter_fenetres_glissantes` applique `shift(1)` **avant** `rolling`, la période
courante n'entre donc jamais dans sa propre fenêtre.

Le notebook re-vérifie que **le jeu qui part réellement à l'entraînement**
respecte ces invariants :

| Contrôle | Résultat |
|---|---|
| Aucune ligne ≥ 2026-05-18 | ✅ |
| Aucune colonne interdite (cible, `date`, `slot`, `heure`, marqueurs) | ✅ |
| Aucune baseline `pred_*` en variable | ✅ |
| Aucune variable ne reproduit la cible (\|r\| > 0,999) | ✅ |
| Aucune cible `NA` dans l'apprentissage | ✅ |
| Panel trié (produit, date) — prérequis des lags | ✅ |

### Les deux natures de valeur manquante

| Nature | Origine | Traitement |
|---|---|---|
| `NA` de **cible** | masque d'anomalie | la ligne **sort** de l'entraînement |
| `NA` de **variable** | amorce des lags, fenêtre calendaire restreinte | **conservé** — LightGBM le gère nativement |

**Jamais rempli par zéro** (D-007) : un zéro signifie une absence réelle
d'activité ; le confondre avec l'inconnu détruirait le contrat de données du
projet. Sur ce jeu, 0 ligne a été écartée pour cible inconnue.

## 8. Comment le modèle final a été entraîné

**Un seul modèle global**, entraîné sur **tout le développement** — aucun pli de
validation n'est mis de côté :

- `valid_sets` est **vide**, aucun callback n'est posé : rien ne peut tronquer le
  booster. Un test textuel vérifie l'absence des deux dans le code ;
- le nombre d'arbres réellement construits est **contrôlé après coup** (300) : une
  troncature silencieuse lèverait une `RuntimeError` ;
- `verifier_configuration` contrôle le dictionnaire **réellement transmis à
  LightGBM**, pas l'intention écrite dans le YAML, et refuse tout paramètre
  d'arrêt anticipé résiduel ;
- `verifier_coherence_declarative` confronte `config.yaml` §`modele_final_heure`
  aux constantes du module : le désaccord **lève**, il ne se résout pas
  silencieusement en faveur de l'une ou de l'autre.

**Pourquoi aucune validation terminale** : amputer le développement d'une fenêtre
pour re-choisir un nombre d'itérations *déjà décidé* coûterait des données
d'entraînement sans rien apprendre de neuf. Un second choix, fait sur une seule
fenêtre, serait moins fiable que celui fait sur quatre.

| Paramètre | Valeur |
|---|---|
| `objective` | `poisson` |
| `metric` | `l1` (D-064 — aucune métrique évaluée, cohérence de la trace) |
| `learning_rate` | 0,05 |
| `num_leaves` | 63 |
| `min_data_in_leaf` | 200 |
| `feature_fraction` / `bagging_fraction` | 0,8 / 0,8 |
| `bagging_freq` | 1 |
| `lambda_l2` | 1,0 |
| `num_iterations` | **300**, fixe |
| Arrêt anticipé | **désactivé** |
| Graine | **42** |

### Contrôle de sanité sur l'entraînement

Ces chiffres sont calculés **sur les données d'apprentissage** : ils ne mesurent
aucune capacité de généralisation et **ne sont pas une performance**. Ils servent
à détecter un modèle dégénéré.

| Indicateur | Valeur |
|---|---|
| Prévisions négatives | **0** (Poisson ⇒ toujours ≥ 0) |
| `NaN` | **0** |
| Prévisions distinctes | 54 814 sur 59 400 — modèle non dégénéré |
| min / médiane / max | 0,0027 / 0,3316 / 6,73 |

## 9. Quelles données ont été utilisées

| | |
|---|---|
| Source | `data/processed/features_horaire.parquet` |
| Lignes du jeu horaire | 514 656 |
| Après découpage développement | 450 768 (87,6 %) |
| **Après périmètre `produits_servis`** | **59 400** |
| Produits | **5** |
| Période | **2025-01-08 → 2026-05-17** |
| Jours couverts | 495 |
| Lignes écartées pour cible inconnue | 0 |

> **Note sur la date de début.** Le jeu horaire démarre au **2025-01-08** et non au
> 2025-01-01 : les premières périodes sont consommées par l'amorce des décalages
> et des fenêtres glissantes. C'est le comportement attendu du jeu de variables,
> identique à celui sur lequel les 300 itérations ont été déterminées.

**La période de test 2026-05-18 → 2026-07-27 n'a été ni chargée, ni lue, ni
utilisée à aucun titre.**

## 10. Le test scellé n'a PAS été ouvert

- `charger_test()` **n'a été appelé nulle part** — vérifié par un test textuel sur
  le code du module, commentaires et docstrings exclus du scan ;
- **aucune métrique n'a été calculée** sur la période 2026-05-18 → 2026-07-27 ;
- la période de test **n'a pas été chargée en mémoire** ;
- les métadonnées de l'artefact portent `"test_ouvert": false` et
  `"statut": "TEST SCELLE NON OUVERT"` ;
- **les 300 itérations n'ont été ajustées après aucun résultat de test** : elles
  proviennent des 4 plis officiels du développement, sous une règle
  pré-enregistrée.

## 11 et 12. L'artefact et son empreinte

| | |
|---|---|
| **Modèle** | `models/final_heure.txt` |
| **Métadonnées** | `models/final_heure_metadonnees.json` |
| Format | texte natif LightGBM — lisible et rechargeable sans dépendre de la version de Python ni de pandas |
| Taille | 2 099 312 octets |
| Date d'entraînement | 2026-08-15T18:06:58+00:00 |

### SHA-256 de l'artefact

```
a509187c18af12e3be8241670dd83558b6f40fb5381bbc0889be685f1a396716
```

Le condensat est calculé **sur le fichier livré**, après son écriture — un
condensat calculé sur autre chose que le fichier ne prouverait rien — et **avant
toute ouverture du test scellé**. Il devra être **identique** après l'évaluation
finale : c'est ce qui prouve que le modèle évalué est bien celui gelé ici, et
qu'aucun réglage n'a suivi l'observation d'un résultat de test.

### Contrôles post-entraînement

| Contrôle | Résultat |
|---|---|
| Arbres réellement construits = 300 | ✅ |
| `objective` = `poisson` | ✅ |
| Nombre de variables = 43 | ✅ |
| Ordre des variables conservé | ✅ |
| Produits = 5 | ✅ |
| Maille = `heure` | ✅ |
| Périmètre = `produits_servis` | ✅ |
| Catégorielles = `produit`, `regime_tarifaire` | ✅ |
| Graine = 42 | ✅ |
| Arrêt anticipé désactivé | ✅ |
| Aucune donnée ≥ 2026-05-18 | ✅ |
| Aucun `NaN` ni prévision négative | ✅ |

### Importance des variables (gain), sur le modèle final

| Variable | Gain % |
|---|---:|
| `moy_meme_creneau_28j` | 61,36 |
| `moy_3` | 7,73 |
| `moy_meme_creneau_7j` | 4,21 |
| `jour_semaine` | 3,28 |
| `lag_1` | 2,58 |
| `produit` | 2,57 |
| `creneau_cos` | 1,97 |
| `moy_24` | 1,57 |
| `ect_168` | 1,52 |
| `moy_168` | 1,50 |

La structure est conforme à celle mesurée en 6b (fenêtres ≫ décalages >
temporelles > `produit` > calendaires). La domination de
`moy_meme_creneau_28j` (61 %) confirme que **le profil intra-journalier moyen
sur 28 jours est le prédicteur central** de ces cinq séries.

## 13. Limites connues

| # | Limite | Portée |
|---|---|---|
| 1 | **Le modèle C n'a jamais été évalué sur le test scellé** | Sa performance hors échantillon est **inconnue** à ce jour. C'est l'objet de l'étape suivante |
| 2 | **`regime_tarifaire` et `jours_depuis_bascule` sont inertes pour C** | Les 5 produits n'ont connu **aucune bascule tarifaire** : `regime_tarifaire` vaut `sans_objet` partout et `jours_depuis_bascule` est `NaN` sur 100 % des lignes. Les deux ont un **gain exactement nul**. Elles sont **conservées** — les retirer changerait le jeu de variables sous lequel les 300 itérations ont été sélectionnées, pour un effet nul sur les prévisions. À arbitrer pour une éventuelle version ultérieure, jamais après l'ouverture du test |
| 3 | **`Alimentation carte Floussy Propre` viole la stationnarité** | Densité horaire ×4 entre le pli 1 et le pli 4 : ses quatre plis ne mesurent pas la même série. C'est aussi le produit à la plus forte sous-prévision au backtesting (ratio 0,864, biais −0,0797) |
| 4 | **`distribution cash express` : marge de +1,0 % seulement** | Le membre le plus fragile du groupe C ; sa décision de maille tient, mais n'est pas démontrée au sens statistique |
| 5 | **300 a été choisi sur 4 plis, non sur 11** | Protocole plus court que celui du modèle A. La dispersion y est cependant plus faible (facteur 2,4 contre 4,4) |
| 6 | **Aucun écart n'est statistiquement significatif** | Les seuils utilisés sont des règles pratiques, pas des tests. C'est d'ailleurs l'argument central pour garder le modèle le plus simple |
| 7 | **Le biais se dégrade de façon monotone avec les itérations** | À 300, il vaut −0,024 et le ratio de volume 0,966 : légère **sous-prévision** structurelle, qui se traduirait en attente client aux heures de pointe |
| 8 | **Les 4 plis officiels ne couvrent qu'un Ramadan partiel** | Le levier calendaire Ramadan × créneau — seul gain mesuré du projet (+1,95 % en régime Ramadan) — **n'est pas intégré** à ce modèle. Il reste ouvert pour une version ultérieure |
| 9 | **La restitution 15 min n'est pas incluse dans l'artefact** | La clé uniforme ÷4 est démontrée mais reste une étape de service, à appliquer en aval |

---

## Conclusion

### MODÈLE A
**FINAL — ne pas modifier.** `models/final_15min.txt` : 13 produits, maille
15 minutes, 47 variables, 1100 itérations. Ni touché, ni réentraîné, ni
reconfiguré par cette étape. Sa section `modele_final`, ses constantes de module
et ses garde-fous sont inchangés, et sa suite de tests reste verte.

### MODÈLE C
**ENTRAÎNÉ ET GELÉ — PRÊT POUR L'ÉVALUATION DU TEST SCELLÉ.**

`models/final_heure.txt` : 5 produits, maille heure, 43 variables, LightGBM
Poisson, 300 itérations, graine 42, entraîné sur tout le développement
(2025-01-08 → 2026-05-17, 59 400 lignes).

```
SHA-256 : a509187c18af12e3be8241670dd83558b6f40fb5381bbc0889be685f1a396716
```

> **L'artefact ne doit plus être modifié.** Son évaluation sur le test scellé est
> l'étape suivante, et elle sera **une mesure, pas une sélection** : aucun
> réglage, aucun choix d'itérations, aucune sélection de variables ne doit la
> suivre.

---

## Annexe — Reproductibilité

```bash
# Validation technique du pipeline, sur fixture synthétique (aucune donnée réelle)
python -m src.models.run_final_heure

# Entraînement final réel
python -m src.models.run_final_heure --je-confirme-entrainement-final

# Ou, de façon équivalente, le notebook :
python notebooks/build_modele_final_heure.py
jupyter nbconvert --to notebook --execute --inplace notebooks/10_modele_final_heure.ipynb

# Garde-fous
python -m pytest tests/test_run_final_heure.py -q   # 50 tests — modèle C
python -m pytest tests/test_run_final.py -q         # modèle A, non-régression
```

| Élément | Valeur |
|---|---|
| Graine | 42 |
| `config/config.yaml` | section `modele_final_heure` **ajoutée** ; `modele_final` (modèle A) **inchangée** |
| Plis officiels | **non modifiés** |
| `charger_test()` | **jamais appelé** |
| Modèle A | **non touché** |
