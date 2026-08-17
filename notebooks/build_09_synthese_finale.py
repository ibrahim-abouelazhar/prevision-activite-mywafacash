"""Construit notebooks/09_synthese_finale.ipynb.

Notebook de RESTITUTION, pas d'experimentation. Il charge les artefacts
d'evaluation finale deja produits, reconstruit les tableaux de la synthese,
regenere les figures et affiche l'architecture finale.

Il n'entraine aucun modele, n'ouvre pas le jeu de test et ne recalcule aucune
metrique de performance : toutes les valeurs proviennent des CSV/parquet du
depot. Reference : reports/synthese_finale_46_produits.md
"""

from __future__ import annotations

import nbformat as nbf

PREAMBULE = """
import os
import sys
from pathlib import Path

RACINE = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))
os.chdir(RACINE)

import pandas as pd
from IPython.display import Image, display

from src.evaluation import figures_synthese_finale as F
from src.evaluation.synthese_finale import (
    TEST_DEBUT, TEST_FIN, TEST_JOURS,
    charger_resultats_test, construire_tableau_maitre,
)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 60)
pd.set_option("display.max_colwidth", 60)

print(f"Test final : {TEST_DEBUT} -> {TEST_FIN} ({TEST_JOURS} jours)")
"""

CELLULES: list[tuple[str, str]] = [
    ("md", """# Synthese finale — Architecture et resultats MyWafacash

**Notebook de restitution.** Il ne reentraine aucun modele, ne relance aucune
optimisation et n'ouvre pas le jeu de test. Il lit les artefacts d'evaluation
finale deja produits et les met en forme.

Rapport correspondant : [`reports/synthese_finale_46_produits.md`](../reports/synthese_finale_46_produits.md)

| Bloc | Maille | Produits | Rapport source |
|---|---|---:|---|
| Modele A — LightGBM Poisson | 15 min | 13 | `evaluation_finale_15min.md` |
| Modele C — LightGBM Poisson | heure | 5 | `evaluation_finale_heure.md` |
| Classe 2 — regles statistiques | jour | 3 | `evaluation_finale_classe2.md` |
| Classe 1 / B + Classe 3 | jour | 25 | decisions documentees, test non ouvert |
"""),
    ("code", PREAMBULE),
    ("md", "## 1. Chargement des artefacts d'evaluation finale"),
    ("code", """resultats = charger_resultats_test()

for nom, df in resultats.items():
    print(f"{nom:16s} {df.shape[0]:>4d} lignes x {df.shape[1]:>2d} colonnes")
"""),
    ("md", """## 2. Tableau maitre des 46 produits

`construire_tableau_maitre` leve une `AssertionError` si un produit du catalogue
officiel manque, est en trop ou apparait deux fois. Le controle d'exhaustivite
est donc execute a chaque lancement du notebook.
"""),
    ("code", """tableau = construire_tableau_maitre(resultats)

assert len(tableau) == 46, "le tableau maitre doit contenir exactement 46 produits"
assert not tableau["produit"].duplicated().any()

print(f"Produits consolides : {len(tableau)}")
tableau["classe"].value_counts().rename("produits").to_frame()
"""),
    ("code", """colonnes = ["n", "produit", "classe", "maille", "strategie",
            "baseline", "resultat_test", "mae", "biais",
            "gain_vs_baseline_pct", "verdict"]
tableau[colonnes]
"""),
    ("md", """### Repartition entre produits evalues et produits a decision documentee

Les 25 produits sans metrique ne sont pas des trous : leur test n'a jamais ete
ouvert, par decision. Toutes leurs colonnes de metrique valent `N/A`.
"""),
    ("code", """evalues = tableau[tableau["resultat_test"] != "N/A"]
non_evalues = tableau[tableau["resultat_test"] == "N/A"]

print(f"Evalues sur le test final          : {len(evalues)}")
print(f"Decision documentee, test non ouvert : {len(non_evalues)}")

assert len(evalues) == 21
assert (non_evalues[["mae", "rmse", "biais", "gain_vs_baseline_pct"]] == "N/A").all().all(), \\
    "aucun produit non evalue ne doit porter de metrique"
"""),
    ("md", """## 3. Classe 1 — modeles ML

### 3.A Sous-groupe A — LightGBM Poisson, maille 15 minutes
"""),
    ("code", """a = resultats["a_produits"].sort_values("mase")
a[["produit", "n_evalues", "moyenne_reelle", "mase", "mae", "rmse",
   "biais", "biais_relatif_pct", "verdict"]]
"""),
    ("code", """print("Global modele A (moyenne non ponderee) :")
resultats["a_global"]
"""),
    ("md", """> **Lecture des deux Micro Paiement.** Leur MASE de 0,0061 et leur gain negatif
> de ~54 % coexistent sans se contredire : la moyenne reelle est de 0,0015
> transaction par creneau, donc toute methode qui predit presque zero obtient des
> metriques flatteuses. Ce sont de plus deux libelles **identiques**, comptes
> deux fois dans toute moyenne non ponderee.
"""),
    ("md", "### 3.C Sous-groupe C — LightGBM Poisson, maille horaire"),
    ("code", """c = resultats["c_produits"].sort_values("mase")
c[["produit", "n_evalues", "moyenne_reelle", "mase", "mae", "rmse",
   "biais", "biais_relatif_pct", "verdict"]]
"""),
    ("code", """print("Global modele C (moyenne non ponderee) :")
resultats["c_global"]
"""),
    ("md", """> Le modele C bat la baseline metier sur **5 produits sur 5**, mais son MASE
> global de 1,2118 reste **au-dessus de 1** : il ne bat pas le naif saisonnier en
> agregat. `Alimentation carte Floussy Propre` (MASE 2,943) porte cet ecart a lui
> seul — non-stationnarite documentee, densite x4 entre les plis 1 et 4.
"""),
    ("md", """### 3.B Sous-groupe B — regle `zero_marque`

Deux libelles, **une seule serie**, eteinte le 2025-10-20. Test non ouvert :
il n'y a pas de performance a geler, et c'est le resultat de l'etude.
"""),
    ("code", """tableau[tableau["classe"] == "Classe 1 (sous-groupe B)"][
    ["produit", "strategie", "verdict", "commentaire"]
]
"""),
    ("md", """## 4. Classe 2 — regles statistiques, maille jour

Test ouvert **une seule fois**, apres un audit de gel a 47 controles sans anomalie.
"""),
    ("code", """c2 = resultats["c2_synthese"]
c2[["produit", "strategie", "verdict_developpement", "mase_test", "mae_test",
    "rmse_test", "biais_test", "gain_dev", "gain_test",
    "jours_gagnes_test", "jours_evalues_test", "volume_test"]]
"""),
    ("md", """### Developpement vs test — les ecarts sont assumes

Le gain de `Virement recu` chute de **+84,94 %** a **+15,97 %** (−69,0 pp) : la
convention du report du vendredi a echoue sur le seul cas testes. Le biais de
+1 667,65 en est la trace directe — un mega-batch place au mauvais jour produit
un faux positif **et** un faux negatif.
"""),
    ("code", """ecarts = c2.assign(
    gain_dev_pct=(c2["gain_dev"] * 100).round(2),
    gain_test_pct=(c2["gain_test"] * 100).round(2),
)
ecarts["ecart_pp"] = (ecarts["gain_test_pct"] - ecarts["gain_dev_pct"]).round(1)
ecarts[["produit", "strategie", "mase_dev", "mase_test",
        "gain_dev_pct", "gain_test_pct", "ecart_pp"]]
"""),
    ("md", """### Toutes les methodes evaluees, par produit

La strategie retenue n'est pas toujours celle qui minimise le MAE au test :
sur `Annulation cash express` et `Retour Cash Express`, le lissage exponentiel
fait mieux. C'est exactement ce que disait le verdict de developpement B pour
`Annulation CE` — la regle est *adequate*, pas *optimale* — et le test ne le
reecrit pas.
"""),
    ("code", """m = resultats["c2_metriques"]
m[["produit", "methode", "mae", "rmse", "mase", "biais", "volume_reel"]]
"""),
    ("md", """## 5. Classe 3 — hors perimetre

23 produits. Aucune justification metier n'est creee ici : toutes proviennent des
rapports de decision cites en colonne `source`.
"""),
    ("code", """c3 = tableau[tableau["classe"].str.startswith("Classe 3")]
print(f"Classe 3 : {len(c3)} produits")
c3[["produit", "classe", "maille", "verdict", "source"]]
"""),
    ("md", """### Groupe G — le diagnostic commun

123 transactions au total sur 502 jours, soit **0,0016 %** du volume de
developpement. Le denominateur du MASE est sous le seuil d'instabilite du projet
pour les 13 produits, d'un facteur 69 a l'infini.

> **Aucune metrique du protocole n'est definissable sur ces series.** Ce n'est ni
> un probleme d'algorithme, ni un probleme de choix de metrique.
"""),
    ("code", """catalogue = resultats["catalogue"].set_index("produit")
g = tableau[tableau["classe"] == "Classe 3 (groupe G)"]["produit"]
catalogue.loc[g, ["volume_total", "part_non_nuls_jour",
                  "statut_cycle_de_vie", "statut_mase"]].sort_values("volume_total")
"""),
    ("md", """## 6. Comparaison aux baselines du projet

`gain_*_pct` positif = le modele **reduit** l'erreur. Aucune baseline n'a ete
creee ni recalibree sur le test.
"""),
    ("code", """print("Modele A — 15 min")
display(resultats["a_baselines"])
print("Modele C — heure")
display(resultats["c_baselines"])
"""),
    ("md", """> **La baseline la plus forte n'est pas la meme aux deux mailles.** A 15 min,
> c'est `persistance` (MASE 0,747) ; a l'heure, c'est `moyenne_mobile_4s`
> (1,360). Le gain de +60,40 % du modele A est mesure contre l'outil metier ;
> **contre la meilleure baseline, son gain reel est de +18,29 %**. C'est ce
> second chiffre qui est defendable techniquement.
"""),
    ("md", """## 7. Figures

Les figures sont regenerees a partir des memes artefacts et ecrites dans
`reports/figures/final/`.
"""),
    ("code", """chemins = F.generer_toutes()
for chemin in chemins:
    print(chemin.relative_to(RACINE))
"""),
    ("code", """for chemin in chemins:
    display(Image(filename=str(chemin)))
"""),
    ("md", """## 8. Synthese

### Ce que dit le test final

| Bloc | Produits | Metrique | Resultat | Gain vs baseline metier | Produits gagnants |
|---|---:|---|---:|---:|---|
| Modele A — 15 min | 13 | MASE global | **0,6111** | +25,03 % (MASE) | **11 / 13** |
| Modele C — heure | 5 | MASE global | **1,2118** | +10,92 % (MASE) | **5 / 5** |
| Classe 2 — jour | 3 | MASE par produit | 0,520 · 0,735 · 0,742 | +16,40 / +15,97 / +3,82 % | **3 / 3** |

**19 des 21 produits evalues battent l'outil affiche aujourd'hui par le pilotage
interne.** Les deux exceptions sont les Micro Paiement, dont les metriques n'ont
pas de portee operationnelle.

### Les trois reserves a ne pas perdre

1. Le modele C reste **au-dessus de MASE 1** : il bat la baseline metier, pas le
   naif saisonnier en agregat.
2. Sur `Virement recu`, la regle de paie a **echoue sur le seul cas de report
   teste** ; sa convention de date doit etre confirmee par l'emetteur.
3. **Une seule periode de test de 71 jours**, non repetable : elle dit ce qui
   s'est passe, pas la performance moyenne.

### Ce qui n'a pas ete fait ici

Aucun entrainement, aucune optimisation, aucune ouverture du test, aucun
recalage. Les resultats du test sont **consommes** : les utiliser pour
selectionner quoi que ce soit transformerait le test en jeu de validation.
"""),
    ("code", """print(f"Produits consolides   : {len(tableau)} / 46")
print(f"Evalues au test final : {len(evalues)}")
print(f"Decision documentee   : {len(non_evalues)}")
print()
print("Aucun modele entraine, aucun test rouvert.")
"""),
]


def construire() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(contenu.strip())
        if genre == "md"
        else nbf.v4.new_code_cell(contenu.strip())
        for genre, contenu in CELLULES
    ]
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    return nb


if __name__ == "__main__":
    from pathlib import Path

    chemin = Path(__file__).resolve().parent / "09_synthese_finale.ipynb"
    nbf.write(construire(), chemin)
    print(chemin)
