# Synthèse EDA 4a — cible, sparsité et profils

Sous-étapes 4.1, 4.2 et 4.6. Source : `notebooks/04a_cible_et_sparsite.ipynb`,
sur `data/processed/panel_15min.parquet`. Détail complet dans
`data/processed/synthese_4a.csv`.

**Périmètre de calcul.** Les 4 journées de bascule horaire (2025-02-23,
2025-04-06, 2026-02-15, 2026-03-22) sont écartées : leur grille de 96 créneaux
est fausse (`reports/changement_heure.md`). Reste 569 jours sur 573.
Créneaux à `pd.NA` exclus : **0** (`anomalies.periodes_suspectes` est vide).

**Constat d'ensemble : 17,19 % des créneaux de la grille portent au moins une
transaction.** La cible est massivement intermittente.

## Tableau de synthèse par produit

Sparsité = part de créneaux **non nuls** (%). Ratio = variance / moyenne.

| Produit | Volume | 15 min | heure | jour | Ratio | Régime | Cycle de vie | Prévisibilité |
|---|---:|---:|---:|---:|---:|---|---|---|
| retrait | 2 172 277 | 52.0 | 60.3 | 99.8 | 261.1 | continu | actif | 15 min |
| Virement reçu | 2 163 265 | 0.7 | 2.9 | 67.5 | 78174.1 | **batch** | actif | **batch** |
| mobile to mobile réception | 1 383 175 | 93.0 | 97.6 | 100.0 | 27.5 | continu | actif | 15 min |
| mobile to mobile emission | 1 383 173 | 93.0 | 97.6 | 100.0 | 27.5 | continu | actif | 15 min |
| versement propre | 1 035 150 | 65.5 | 77.0 | 100.0 | 60.7 | continu | actif | 15 min |
| payement binga | 126 954 | 63.8 | 87.7 | 100.0 | 5.0 | continu | actif | 15 min |
| Paiment facture | 126 093 | 58.4 | 78.4 | 99.8 | 4.2 | continu | actif | 15 min |
| CMI TO WALLET | 100 511 | 69.0 | 90.7 | 99.8 | 2.1 | continu | actif | 15 min |
| mobile to mobile Réception Confrère | 87 521 | 54.0 | 78.3 | 100.0 | 3.8 | continu | actif | 15 min |
| versement tiers | 85 976 | 40.9 | 57.5 | 99.8 | 38.7 | continu | actif | 15 min |
| mobile to mobile emission Confrère | 65 448 | 44.0 | 66.7 | 92.3 | 3.9 | continu | actif | 15 min |
| Micro Paiement - Paiement commerçant Réception | 25 292 | 21.4 | 33.5 | 59.6 | 2.7 | continu | actif | 15 min |
| Micro Paiement - Paiement commerçant Emission | 25 292 | 21.4 | 33.5 | 59.6 | 2.7 | continu | actif | 15 min |
| emission cash express | 20 136 | 25.1 | 54.4 | 99.8 | 1.6 | continu | actif | 15 min |
| Virement émis vers AWB | 11 638 | 17.3 | 46.9 | 100.0 | 1.3 | continu | actif | heure |
| Virement émis vers un confrère | 11 162 | 16.6 | 45.8 | 99.8 | 1.3 | continu | actif | heure |
| resiliation | 9 990 | 13.7 | 30.5 | 91.6 | 1.5 | continu | actif | heure |
| Alimentation carte Floussy Propre | 7 406 | 9.6 | 24.0 | 69.4 | 1.8 | continu | actif | heure |
| distribution cash express | 5 957 | 9.2 | 27.6 | 97.9 | 1.3 | mixte | actif | heure |
| Paiement Commerçant emission | 3 920 | 6.1 | 16.3 | 54.1 | 1.3 | continu | actif | jour |
| Paiement commerçant réception | 3 920 | 6.1 | 16.3 | 54.1 | 1.3 | continu | actif | jour |
| Extourne | 3 082 | 1.2 | 3.6 | 48.7 | 65.0 | indéterminé | actif | non prév. |
| Prélèvement CNSS | 2 369 | 0.0 | 0.1 | 2.6 | 195.9 | **batch** | naissant | **batch** |
| Annulation cash express | 1 775 | 2.9 | 10.1 | 81.9 | 1.2 | indéterminé | actif | jour |
| Paiement Télecom | 901 | 1.6 | 5.6 | 36.2 | 1.1 | indéterminé | **éteint** | non prév. |
| Alimentation Détaillant émission | 387 | 0.6 | 2.3 | 32.3 | 1.2 | indéterminé | actif | non prév. |
| Alimentation Détaillant réception | 387 | 0.6 | 2.3 | 32.3 | 1.2 | indéterminé | actif | non prév. |
| Retour Cash Express | 337 | 0.6 | 2.4 | 41.1 | 1.1 | indéterminé | actif | non prév. |
| Paiement Vignette | 333 | 0.5 | 1.7 | 15.5 | 1.4 | indéterminé | actif | non prév. |
| *— seuil de 300 lignes de l'encadrant —* | | | | | | | | |
| Paiement Commerçant emission Confrère | 212 | 0.3 | 1.0 | 18.1 | 2.0 | indéterminé | actif | non prév. |
| Retrait Détaillant réception | 184 | 0.3 | 1.2 | 19.9 | 1.1 | indéterminé | actif | non prév. |
| Retrait Détaillant émission | 184 | 0.3 | 1.2 | 19.9 | 1.1 | indéterminé | actif | non prév. |
| Alimentation carte Floussy Tier | 145 | 0.3 | 1.0 | 18.3 | 1.0 | indéterminé | actif | non prév. |
| MINTROUTE | 84 | 0.1 | 0.5 | 8.4 | 1.3 | indéterminé | naissant | non prév. |
| Commerçant to commerçant emission | 66 | 0.1 | 0.4 | 4.6 | 1.1 | indéterminé | naissant | non prév. |
| Commerçant to commerçant réception | 66 | 0.1 | 0.4 | 4.6 | 1.1 | indéterminé | naissant | non prév. |
| Paiement commerçant réception Confrère | 38 | 0.1 | 0.3 | 6.2 | 1.1 | indéterminé | actif | non prév. |
| Transfert Wafacash | 26 | 0.0 | 0.2 | 4.2 | 1.0 | indéterminé | actif | non prév. |
| CTM | 22 | 0.0 | 0.1 | 2.5 | 1.1 | indéterminé | naissant | non prév. |
| Alimentation Détaillant émission Tiers | 17 | 0.0 | 0.1 | 2.6 | 1.1 | indéterminé | naissant/éteint | non prév. |
| Alimentation Détaillant réception Tiers | 16 | 0.0 | 0.1 | 2.5 | 1.1 | indéterminé | naissant/éteint | non prév. |
| CASH IN EMISSION | 7 | 0.0 | 0.0 | 0.5 | 1.9 | indéterminé | naissant/éteint | non prév. |
| CASH IN RECEPTION | 6 | 0.0 | 0.0 | 0.4 | 2.0 | indéterminé | naissant/éteint | non prév. |
| Réception de Regul | 6 | 0.0 | 0.0 | 0.9 | 1.3 | indéterminé | naissant/éteint | non prév. |
| Micro Paiement - Commerçant to commerçant Réc | 1 | 0.0 | 0.0 | 0.2 | 1.0 | indéterminé | naissant | non prév. |
| Micro Paiement - Commerçant to commerçant Emission | 1 | 0.0 | 0.0 | 0.2 | 1.0 | indéterminé | naissant | non prév. |

## Proposition de régimes de prévisibilité

Critères chiffrés, tous paramétrés dans `eda.previsibilite` et appliqués dans cet ordre.

| Régime | Critère | Produits | % du volume |
|---|---|---:|---:|
| `batch_a_exclure` | régime de journalisation `batch` | **2** | **24,4 %** |
| `non_previsible` | < 90 jours actifs **ou** < 50 % de jours actifs | 23 | 0,1 % |
| `previsible_15min` | ≥ 20 % de créneaux non nuls à 15 min | **13** | **74,9 %** |
| `previsible_horaire` | trop creux à 15 min, ≥ 20 % d'heures non nulles | 5 | 0,5 % |
| `previsible_journalier` | signal subsistant au seul pas journalier | 3 | 0,1 % |

**13 produits, portant 74,9 % du volume, sont prévisibles au pas de 15 minutes.**

## Trois résultats structurants

**1. `Virement reçu` est un batch nocturne, pas de l'activité client.** 24,4 % du
volume total sur 0,72 % des créneaux ; tout le volume d'une journée tombe sur un
créneau unique, le même dans 56,8 % des journées, vers 4 h ; jusqu'à **108 155
transactions en un créneau de 15 minutes**. Le prévoir à t+1 reviendrait à
prévoir l'heure de lancement d'un script. `Prélèvement CNSS` est le même
phénomène, en mensuel (15 journées actives sur 569).

**2. La surdispersion est générale — l'objectif Poisson du CDC §5.4 est à
réexaminer.** Sur les 21 produits porteurs de signal : ratio médian **2,7**,
maximum 261. 14 produits sur 21 dépassent 1,5. Poisson suppose un ratio ≈ 1.
Réserve : ce ratio est **inconditionnel** ; un modèle conditionnant sur l'heure
et le jour verra une dispersion résiduelle moindre. La mesure décisive se fera
sur les résidus (étape 8), mais une binomiale négative ou un objectif Tweedie
doivent être prévus.

**3. Le modèle global multi-produits est confirmé, à condition d'exclure les
batches.** La CAH sur profils normalisés place **20 des 23 produits exploitables
dans un même groupe** : même bande diurne 9 h–20 h, même creux nocturne, même
affaissement dominical. Les deux batches forment des groupes isolés d'un seul
produit. (`payement binga` sort seul, avec un profil décalé vers la soirée — à
regarder à l'étape 4.6 suivante, sans que cela remette en cause l'architecture.)

## Confrontation au critère de l'encadrant

Le seuil de 300 lignes retient 29 produits sur 46. Croisé avec la prévisibilité :

- **aucun produit écarté par le seuil ne porte de signal exploitable** — le seuil
  ne fait donc pas de faux négatif ;
- **8 produits retenus par le seuil n'ont aucun signal utilisable** : `Virement
  reçu` et `Prélèvement CNSS` (batches), `Extourne`, `Paiement Télecom` (éteint
  depuis le 2025-11-29), `Alimentation Détaillant` ×2, `Retour Cash Express`,
  `Paiement Vignette`.

Le seuil est donc **prudent mais lâche** : il ne perd rien, il retient trop.

## Questions ouvertes

1. **`Virement reçu` — 24 % du volume.** L'exclure, ou le traiter à part en
   prévision journalière ? Quelle est l'attente métier réelle sur ce produit ?
2. **L'objectif Poisson est-il tenable** au vu des ratios variance/moyenne ?
3. **Les 8 produits `horaire` et `journalier`** entrent-ils dans le périmètre ?
   Ils ont un signal réel, mais pas à l'horizon t+1 de 15 minutes du CDC §2.
4. **`Extourne` est-il un batch ?** Signature ambiguë (ratio 65, max 244 en un
   créneau, mais pas de régularité horaire). Réponse système, pas statistique.
5. **Les 12 produits `naissant` / `naissant_eteint`** : fenêtre d'entraînement
   raccourcie, ou exclusion ? Rejoint l'étape 5.8.
6. **Le seuil de 300 lignes est-il maintenu**, ou remplacé par un critère de
   prévisibilité ?
7. **Point 3.7 non tranché** : marquer les journées de bascule comme suspectes
   (option A, recommandée) ou passer en fuseau fixe (option B) ?

**Aucune décision de périmètre n'est prise ici** (plan 4.11).
