# Dashboard Flask — étape P9-3

Interface de restitution, dernière couche de la chaîne :

```
SQL Server  ->  API Flask P9-2  ->  Dashboard Flask  ->  navigateur
```

Le dashboard **n'accède jamais à SQL Server**. Il ne calcule aucune prévision,
aucun profil, aucune statistique : toute la science a été faite en amont, il
affiche.

Référence de non-régression du pipeline, inchangée : `10.705375321004464` (P5-G).
Contrat de données : [`docs/dashboard_data_contract.md`](dashboard_data_contract.md).
API consommée : [`docs/p9_2_api_lecture.md`](p9_2_api_lecture.md).

---

## 1. Lancer

Deux processus, dans cet ordre :

```bash
python -m src.api.app        # API P9-2   -> http://127.0.0.1:5000
python -m dashboard.app      # dashboard  -> http://127.0.0.1:8050
```

Puis ouvrir **<http://127.0.0.1:8050/>**.

Si l'API n'est pas lancée, le dashboard le dit explicitement
(`503 api_injoignable`, avec la commande à exécuter) plutôt que d'afficher un
graphique vide.

Une vue est directement adressable, ce qui rend une vérification reproductible :

```
http://127.0.0.1:8050/?produit_id=39&date=2026-05-01
```

### Configuration

| Variable | Défaut | Rôle |
|---|---|---|
| `MYWAFACASH_API_URL` | `http://127.0.0.1:5000` | adresse de l'API P9-2 |
| `MYWAFACASH_API_TIMEOUT` | `30` | délai avant de déclarer l'API injoignable |

Le dashboard n'a **aucun** paramètre SQL : il n'en a pas l'usage.

---

## 2. Fichiers

| Fichier | Rôle | État |
|---|---|---|
| `dashboard/app.py` | serveur Flask : une page + relais HTTP | réécrit (était un squelette Streamlit) |
| `dashboard/templates/index.html` | structure de la page | créé |
| `dashboard/static/css/dashboard.css` | palette et mise en page | créé |
| `dashboard/static/js/dashboard.js` | appels API, graphique, états | créé |
| `dashboard/static/js/chart.umd.min.js` | Chart.js 4.4.1, **vendu localement** | ajouté |
| `tests/test_dashboard_p9_3.py` | 20 tests | créé |

`dashboard/app.py` contenait un squelette **Streamlit** de l'ancien plan
(étape 11), sans implémentation. Streamlit étant explicitement interdit à cette
étape, le fichier a été remplacé par le serveur Flask. Rien d'autre n'a été
supprimé.

Chart.js est servi depuis `static/` et non depuis un CDN : le dashboard reste
utilisable sur un poste sans accès Internet, et la version affichée ne peut pas
changer sous les pieds de la démonstration.

---

## 3. Pourquoi un relais, et pas un `fetch` direct vers l'API

Le JavaScript appelle **ce serveur** (`/api/...`), qui relaie vers l'API P9-2.
Deux raisons, aucune n'est cosmétique :

1. l'API tourne sur un **autre port** ; un appel direct depuis la page serait
   une requête *cross-origin*, refusée par le navigateur tant que l'API
   n'expose pas CORS — or modifier l'API P9-2 est hors périmètre de P9-3 ;
2. le relais est un **tuyau, pas une couche**. Il recopie le corps en **octets**
   et le code HTTP tels quels. Il ne décode pas le JSON, donc il ne peut ni
   combler un `null`, ni arrondir une prédiction, ni déplacer une décimale.

La liste des routes relayées est **fermée** (`produits`, `activite`, `sante`) :
le dashboard n'est pas un proxy ouvert vers l'API.

---

## 4. `null` n'est pas `0` — la règle la plus facile à casser

C'est la contrainte centrale du contrat (§20), et celle dont la violation coûte
le plus cher : afficher `0` là où la donnée est absente invente une activité
nulle qui n'a jamais été mesurée.

| Valeur reçue | Sens | Affichage |
|---|---|---|
| `0` | zéro **mesuré** | point sur l'axe |
| `null` | **absence** de donnée | interruption de la courbe |

Le client n'utilise nulle part `?? 0`, `|| 0` ni `Number(null)` sur une valeur
de série — les trois écritures qui transformeraient une absence en zéro. Les
`null` sont transmis **tels quels** à Chart.js, qui interrompt la courbe grâce
à `spanGaps: false`.

C'est vérifiable à l'œil : sur `produit_id=39` au 2026-05-01, la courbe est
**coupée** vers 08h30, là où l'API renvoie `reel: null`. Elle ne retombe pas à
zéro.

Deux tests le verrouillent (`test_11`, `test_13`).

---

## 5. Les trois mailles

Le niveau vient de l'API (`produit.niveau_agregation`), il n'est jamais deviné.

| Maille | Abscisse | Créneaux | Vérifié sur |
|---|---|---|---|
| `15min` | `heure_debut` | ceux **reçus**, jamais 96 fabriqués | `produit_id=10`, `39` |
| `heure` | `heure_debut` | ceux **reçus**, jamais 24 fabriqués | `produit_id=5` |
| `jour` | `Journée` (point unique) | aucun créneau horaire | `produit_id=33` |

Les heures affichées viennent **toujours** de `heure_debut` / `heure_fin`
fournis par l'API. Aucun horaire n'est recalculé à partir du
`plage_horaire_id` : `slot 2 = 00:15` serait faux à la maille `heure` et
absurde à la maille `jour` (contrat §20.4). `test_15` l'interdit sur le source.

À la maille `jour`, le sélecteur « Plage horaire » est désactivé plutôt que
rempli de créneaux inventés.

### Un tri d'affichage, et rien d'autre

L'API construit sa réponse à partir du réel, puis **ajoute à la fin** les
créneaux prévus sans réel (contrat §7). Cet ordre est correct pour un
transport, mais il plaçait le créneau de 08h00 **après** celui de 09h30 : l'axe
du temps reculait.

Le client trie donc les points par `heure_debut` avant de tracer. Ce tri ne
modifie aucune valeur, n'ajoute ni ne retire aucun point — il remet les points
reçus dans l'ordre où un axe temporel doit les lire. C'est une correction
d'**affichage**, faite côté affichage, sans toucher à l'API.

---

## 6. Hors périmètre : un état métier, pas une erreur

Pour un produit `statut_perimetre: "hors_perimetre"` (25 produits) :

- le **réel est tracé** ;
- les séries prévision et profil ne sont **pas ajoutées du tout** (plutôt
  qu'ajoutées vides) ;
- une mention discrète s'affiche : « Hors périmètre de prévision — réel
  uniquement » ;
- **aucun message d'erreur**, aucune couleur d'alerte.

La distinction se fait sur `statut_perimetre`, jamais en devinant à partir
d'une prédiction manquante (`test_17`).

---

## 7. États affichés

Un graphique vide n'est **jamais** affiché en silence (demande §14) :

| Situation | Affichage |
|---|---|
| lecture en cours | « Chargement… » + produit et date visés |
| `series: []` (HTTP 200) | « Aucune donnée pour cette journée » — la lecture **a abouti** |
| erreur API (400/404/503) | « Erreur de lecture » + `code — message` de l'API |
| API éteinte | `api_injoignable` + la commande à lancer |

« Journée sans donnée » et « base injoignable » restent **deux messages
distincts** : c'est exactement ce que le contrat de l'API cherchait à préserver
en refusant de masquer une erreur SQL par une réponse vide.

Un jeton de course garantit qu'après deux changements rapides de produit, seule
la réponse la plus récente s'affiche — sinon les données du mauvais produit
pourraient rester à l'écran.

---

## 8. Ce qui n'est pas implémenté, et pourquoi

**Les seuils** (`seuil_jaune`, `seuil_orange`, `seuil_rouge`) sont hors
périmètre de P9-3 : aucune alerte, aucun code couleur, aucune politique métier.
`test_18` le vérifie sur les quatre fichiers.

**PAYS / RÉGION / VILLE** sont présents sur la capture de référence et
reproduits, mais **désactivés** : `region_id`, `ville_id` et `secteur_id` sont
toujours `NULL` en base par décision (contrat §6). Les rendre actifs laisserait
croire à une dimension d'analyse qui n'existe pas.

**NOMBRE DE SEMAINES** est reproduit et désactivé pour la même raison :
`/api/activite` restitue **une journée**. Le rendre actif supposerait un
endpoint multi-jours qui n'existe pas, ou un calcul côté client — les deux sont
hors périmètre.

**Les onglets** (Homme, Suivis, Paramètres, Notifications) sont reproduits mais
inertes : P9-3 ne livre qu'une page, et un lien mort serait pire qu'un bouton
sans action.

---

## 9. Fidélité à la capture de référence

Éléments reproduits : bandeau orange `#E8853C` avec marque à gauche et pastilles
de navigation à droite ; badge de date en toutes lettres ; carte « Monitoring
Par : » à quatre colonnes ; carte produit à quatre colonnes ; carte graphique
avec **titre centré** (« Plage Horaire: 10h00-10h15 ») et **légende alignée à
droite** sur la même ligne ; aire bleue lissée avec marqueurs ; courbe de profil
en **pointillés rouges** ; grille horizontale claire ; horodatage en bas à
droite.

Toutes les couleurs sont des variables CSS (`--primary-color`,
`--serie-prediction`, …) : corriger une teinte après comparaison ne demande
qu'une seule modification.

La légende native de Chart.js est désactivée au profit d'une légende maison :
Chart.js la placerait au-dessus du canevas, alors que la référence la montre à
droite du titre. Chaque entrée reste cliquable pour masquer sa série.

### Passe de correction effectuée

Comparaison capture locale ↔ référence, puis deux corrections :

1. **axe des abscisses non chronologique** — corrigé par le tri d'affichage
   (§5). C'était un vrai défaut, visible : l'axe affichait `… 09:30 → 08:00`.
2. **courbe dominante sans aire remplie** — la référence montre une aire bleue
   dégradée ponctuée de marqueurs ; le réel a reçu ce traitement.

---

## 10. Tests

```bash
python -m pytest tests/test_dashboard_p9_3.py -q     # 20 passed
python -m pytest tests/test_api_p9_2.py -q           # 57 passed (inchangés)
```

Non-régression élargie (P8-3 → P9-3) : **185 passed**.

Les 20 tests couvrent trois familles :

- **isolation SQL** (`test_01`, `test_02`) — vérifiée sur le **source** :
  aucun fichier du dashboard ne nomme `pyodbc`, `database.connexion` ni une
  table `monitoring_*`. Un contrôle sur le seul comportement observé laisserait
  passer une connexion ouverte dans une branche rarement prise ;
- **relais** (`test_06` à `test_10`) — paramètres transmis, erreurs 400/404/503
  conservées avec leur code et leur corps, API éteinte signalée, route non
  listée refusée ;
- **contrat d'affichage** (`test_11` à `test_20`) — `null`/`0`, pas de créneau
  fabriqué, trois mailles, hors périmètre, absence de seuils, sélecteur peuplé
  par l'API, états de chargement et d'erreur.

Ces tests ne pilotent pas de navigateur : la fidélité visuelle a été contrôlée
par capture d'écran (§9), ce qu'un test automatique ne remplace pas.

---

## 11. Limite connue

Les **25 produits hors périmètre n'ont aucune ligne** dans
`monitoring_activite_produits` sur `MyWafacash_Dev` : seuls les trois produits
de Classe 2 ont un réel à la maille `jour`. Le rendu « hors périmètre avec
données réelles » n'a donc pas pu être observé à l'écran sur la vraie base ; il
est couvert par `test_17` sur le comportement du client.

C'est un **manque de données de développement**, pas un défaut du dashboard —
et il n'a pas été comblé par des données inventées (demande §20).
