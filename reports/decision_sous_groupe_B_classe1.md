# Décision — Sous-groupe B de la CLASSE 1

**Livrable de décision.** Détail complet et justifications :
[`reports/validation_sous_groupe_B_classe1.md`](validation_sous_groupe_B_classe1.md).

---

## ⚠️ Périmètre — lever l'ambiguïté avant de lire le tableau

Ce document porte sur le **sous-groupe B de la CLASSE 1**, tel que défini par le
tableau d'architecture courant (`reports/selection_modeles_finaux.md` §8) :

1. `Paiement Commerçant emission`
2. `Paiement commerçant réception`

**Il ne porte PAS sur la CLASSE 2** — `Virement reçu`, `Annulation cash express`,
`Retour Cash Express` — dont les règles sont gelées et le test déjà consommé, et
qu'un document antérieur (`reports/validation_sous_groupe_B.md`) appelle par
erreur « sous-groupe B de la Classe 1 ».

---

## Décision

| Produit | Décision | Méthode | Niveau de confiance | Test |
|---|---|---|---|---|
| `Paiement Commerçant emission` | **C — aucun apport** ; ML **non justifié** ; règle non-ML gelée | `zero_marque` : prévision **0**, mention obligatoire **« produit inactif depuis le 2025-10-20 »** | **Élevé** sur le diagnostic (rupture datée, série unique, 4/4 plis non informatifs) · **conditionnel** sur la prévision (juste tant que le produit reste éteint) | 🔒 |
| `Paiement commerçant réception` | **C — aucun apport** ; ML **non justifié** ; règle non-ML gelée | `zero_marque` — **identique** : les deux libellés portent une seule et même série (corrélation 1,0000000000, 0 différence sur 488 jours) | **Élevé** sur le diagnostic · **conditionnel** sur la prévision | 🔒 |

---

## Fondement en une ligne par fait

| Fait | Mesure |
|---|---|
| Les deux libellés sont **une seule série** | 488 jours comparables, **0 différence**, corrélation 1,0000000000 |
| La série est **éteinte** | rupture le **2025-10-20** ; dernière transaction le 2026-02-07 ; **99 jours finaux à zéro** |
| La structure existait, mais **hors du domaine à servir** | ACF(7) = 0,49 avant la rupture → 0,21 après ; 13,45 → 0,11 tx/jour (**× 122**) |
| Le protocole **ne peut pas** évaluer un modèle ici | 4/4 plis débutent à la rupture ou après ; **le pli 4 a un volume réel NUL** |
| Le gain apparent est un **artefact** | `zero_marque` capture **0 % du volume** ; MASE 0,004 au pli 3 ; **perd −67 %** au seul pli interprétable |
| Le ML a **déjà été testé** ici | option « fusion B + C » : MAE 0,006 pour un **ratio de volume de 8,4 × 10⁹** |

---

## Paramètres gelés

| Élément | Valeur |
|---|---|
| Stratégie | `zero_marque` |
| Valeur prévisionnelle | **0,0 pour toute date** |
| Mention obligatoire | « produit inactif depuis le 2025-10-20 » — **et non** « prévision nulle » |
| Paramètres à ajuster | **AUCUN** |
| Graine / aléatoire | sans objet |
| Dépendances | **aucune** — ne lit ni l'historique ni un autre produit |
| Garde-fou de périmètre | `verifier_perimetre()` lève une erreur sur tout produit de Classe 2 |
| Garde-fou de reprise | **volume mensuel ≥ 10 tx ⇒ règle suspendue**, ré-instruction au protocole C |

---

## Contrôles

| Contrôle | Résultat |
|---|---|
| Fuite | **aucune** — 5 contrôles + 2 injections de faute |
| Reproductibilité | **exacte** — aucune graine, aucun apprentissage |
| Tests | `tests/test_sous_groupe_B_classe1.py` — **43 passed** |
| ML entraîné | **NON** |
| Nouvelles variables | **NON** |
| Optuna | **NON** |
| `config/config.yaml` | **non modifié** |
| Plis officiels | **non modifiés** |
| Test scellé (2026-05-18 → 2026-07-27) | 🔒 **NON OUVERT** |

---

## Verdict

> ## ✅ GO POUR GEL
>
> Le GO porte sur le **gel de la décision**, pas sur une performance : il n'y a
> pas de performance à geler, et c'est le résultat de l'étude.

### Réserve maintenue — décision réservée à l'encadrant

**La sortie de Classe 1 reste une proposition et n'est pas appliquée.** Le
reclassement d'un produit hors de la Classe 1 est une décision de périmètre.
L'argument est documenté : les sous-groupes A et C sont définis par une **maille
de service**, le sous-groupe B par une **propriété de régime** — l'extinction.
Un produit éteint n'est pas un produit « à maille jour » : c'est un produit sans
maille de service utile.

### Point à signaler à l'équipe source

Les deux libellés portent exactement les mêmes valeurs et **comptent double** dans
toute moyenne non pondérée par produit — un constat qui dépasse ce sous-groupe.
