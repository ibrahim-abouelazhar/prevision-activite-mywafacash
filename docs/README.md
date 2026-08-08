# Documents du projet — ordre d'autorité

Les documents Word sont versionnés ici précisément pour qu'il n'existe plus de
copies externes divergentes. **Aucun document Word ne fait foi sur une décision** :
c'est [`decisions.md`](decisions.md) qui la porte. Les documents décrivent et
argumentent ; le journal enregistre.

| Document | Version | Autorité |
|---|---|---|
| [`decisions.md`](decisions.md) | courante | **Source de vérité unique** sur toute décision |
| `note_synthese_mywafacash.docx` | 5 août 2026 | Document de référence courant — problème, maille, architecture, évaluation |
| `note_cadrage_revisee.docx` | 4 août 2026 | ⚠️ **Antérieure à la révision d'architecture** — voir ci-dessous |
| `plan_de_travail.docx` | 3 août 2026 | Numérotation des étapes, amendée par la note de cadrage §6 |
| `cahier_des_charges.docx` | 3 août 2026 | Document de départ — plusieurs choix depuis remplacés |

## ⚠️ `note_cadrage_revisee.docx` est antérieure à la révision d'architecture

Ce document décrit en §4.1 à §4.3 une architecture à **deux mailles de
restitution**, les produits creux modélisés au jour étant restitués à l'heure par
désagrégation de leur profil intra-journalier moyen.

**Cette couche a été supprimée.** L'architecture retenue compte trois mailles et
la restitution est égale à la maille de modélisation, avec le produit batch pour
seule exception — voir [D-003](decisions.md) et son entrée remplacée D-052.

Deux autres passages du document ne s'appliquent plus :

- **§6.4, point 5.9** — la fonction de désagrégation n'est plus une étape du
  pipeline. Elle devient un utilitaire d'affichage, appelé uniquement pour le
  produit batch. Le reste de la section 5.0 est inchangé.
- **§6.4, point 5.4 étendu** — la variable de position relative au ftour est
  écartée, mesure faite (D-021, remplace D-054).

Le document est conservé tel quel : il porte l'argumentaire de l'exploration, et
son historique a une valeur propre. Il n'a pas été réécrit.

## Décisions du cahier des charges qui ne s'appliquent plus

Le cahier des charges est le document de départ, antérieur à l'exploration. Trois
de ses choix ont été remplacés, chacun par une entrée du journal :

| Passage | Choix initial | Remplacé par |
|---|---|---|
| §4.2 | Seuil de 300 lignes, 29 produits sur 46 | D-001 |
| §2 et §5.4 | Pas unique de 15 minutes | D-002 |
| §5.5 | SMAPE au panel de métriques | D-024 |

Ses autres dispositions restent en vigueur — règle de comptage (D-006), montant
hors périmètre (D-009), validation strictement temporelle (D-029), lecture par
blocs obligatoire, discipline anti-fuite.
