"""EXPERIMENTAL — Phases 1 a 3 : comprendre, calendrier, regularite des batchs.

Aucun fichier officiel n'est modifie. Le test reste scelle : on passe par
decouper_developpement() et on n'appelle jamais charger_test().
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from src.config_loader import load_config
from src.models.data_preparation import charger_variables, decouper_developpement

PRODUITS = ["Virement recu", "Prelevement CNSS"]
SORTIE = Path("_exp_batch")
SORTIE.mkdir(exist_ok=True)


def normaliser(nom: str) -> str:
    """Retire les accents pour comparer des libelles encodes de facon incertaine."""
    import unicodedata
    sans = unicodedata.normalize("NFKD", nom)
    return "".join(c for c in sans if not unicodedata.combining(c)).lower().strip()


def trouver_produits(disponibles: list[str]) -> dict[str, str]:
    """Fait correspondre nos deux cibles aux libelles reels du panel."""
    table = {normaliser(p): p for p in disponibles}
    resolus = {}
    for cible in PRODUITS:
        cle = normaliser(cible)
        if cle in table:
            resolus[cible] = table[cle]
            continue
        # recherche approchee sur les mots-cles
        mots = cle.split()
        candidats = [orig for norm, orig in table.items() if all(m in norm for m in mots)]
        if len(candidats) == 1:
            resolus[cible] = candidats[0]
        else:
            print(f"[!] Produit non resolu : {cible!r} -> candidats {candidats}")
    return resolus


def decrire_serie(serie: pd.DataFrame, nom: str) -> dict:
    """Statistiques descriptives de la serie journaliere d'un produit."""
    y = serie["nb_transactions"]
    actifs = serie[y > 0]
    total = float(y.sum())
    tri = np.sort(y.values)[::-1]
    cumul = np.cumsum(tri)
    n_pour_50 = int(np.searchsorted(cumul, 0.5 * total) + 1) if total > 0 else 0
    n_pour_80 = int(np.searchsorted(cumul, 0.8 * total) + 1) if total > 0 else 0
    return {
        "produit": nom,
        "premiere_date": str(serie["date"].min().date()),
        "derniere_date": str(serie["date"].max().date()),
        "premiere_transaction": str(actifs["date"].min().date()) if len(actifs) else None,
        "derniere_transaction": str(actifs["date"].max().date()) if len(actifs) else None,
        "volume_total": total,
        "nb_jours": int(len(serie)),
        "nb_jours_actifs": int(len(actifs)),
        "part_jours_actifs_pct": round(100 * len(actifs) / max(len(serie), 1), 2),
        "max": float(y.max()),
        "mediane_globale": float(y.median()),
        "mediane_jours_actifs": float(actifs["nb_transactions"].median()) if len(actifs) else 0.0,
        "moyenne_jours_actifs": float(actifs["nb_transactions"].mean()) if len(actifs) else 0.0,
        "q25_actifs": float(actifs["nb_transactions"].quantile(0.25)) if len(actifs) else 0.0,
        "q75_actifs": float(actifs["nb_transactions"].quantile(0.75)) if len(actifs) else 0.0,
        "q90_actifs": float(actifs["nb_transactions"].quantile(0.90)) if len(actifs) else 0.0,
        "jours_pour_50pct_volume": n_pour_50,
        "jours_pour_80pct_volume": n_pour_80,
    }


def evenements(serie: pd.DataFrame, seuil: float = 0.0) -> pd.DataFrame:
    """Tableau des journees actives, avec leurs marqueurs calendaires."""
    ev = serie[serie["nb_transactions"] > seuil].copy()
    ev = ev.sort_values("date")
    ev["ecart_jours"] = ev["date"].diff().dt.days
    colonnes = [
        "date", "nb_transactions", "jour_semaine", "jour_du_mois",
        "jours_avant_fin_mois", "jours_depuis_debut_mois", "mois",
        "est_weekend", "est_ferie", "ecart_jours",
    ]
    return ev[[c for c in colonnes if c in ev.columns]]


def profil_calendaire(serie: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Taux d'activite et volume moyen par marqueur calendaire."""
    d = serie.copy()
    d["actif"] = (d["nb_transactions"] > 0).astype(int)
    profils = {}
    for cle in ["jour_semaine", "jour_du_mois", "jours_avant_fin_mois", "mois"]:
        if cle not in d.columns:
            continue
        g = d.groupby(cle).agg(
            n_jours=("actif", "size"),
            n_actifs=("actif", "sum"),
            taux_actif=("actif", "mean"),
            volume_moyen=("nb_transactions", "mean"),
            volume_median=("nb_transactions", "median"),
            volume_total=("nb_transactions", "sum"),
        ).reset_index()
        g["taux_actif"] = (100 * g["taux_actif"]).round(1)
        profils[cle] = g
    return profils


def heure_du_batch(nom_reel: str, config: dict) -> pd.DataFrame:
    """Repartition intra-journaliere : sur quels creneaux tombe le volume ?"""
    df = charger_variables(config, "15min")
    df = decouper_developpement(config, df)
    d = df[df["produit"] == nom_reel].copy()
    if d.empty or "slot" not in d.columns:
        return pd.DataFrame()
    actifs = d[d["nb_transactions"] > 0]
    par_slot = actifs.groupby("slot").agg(
        n_creneaux_actifs=("nb_transactions", "size"),
        volume_total=("nb_transactions", "sum"),
        volume_median=("nb_transactions", "median"),
        volume_max=("nb_transactions", "max"),
    ).reset_index().sort_values("volume_total", ascending=False)
    par_slot["heure"] = ((par_slot["slot"] - 1) // 4).astype(int)
    par_slot["minute"] = (((par_slot["slot"] - 1) % 4) * 15).astype(int)
    par_slot["horaire"] = (
        par_slot["heure"].astype(str).str.zfill(2) + ":" + par_slot["minute"].astype(str).str.zfill(2)
    )
    # concentration intra-jour : part du volume du jour portee par le plus gros creneau
    pic = actifs.groupby("date")["nb_transactions"].max()
    jour = actifs.groupby("date")["nb_transactions"].sum()
    concentration = (pic / jour).describe()
    par_slot.attrs["concentration_intra_jour"] = concentration.to_dict()
    par_slot.attrs["part_creneaux_non_nuls_pct"] = round(100 * len(actifs) / max(len(d), 1), 3)
    return par_slot


def main() -> None:
    config = load_config()
    jour = charger_variables(config, "jour")
    jour = decouper_developpement(config, jour)
    resolus = trouver_produits(sorted(jour["produit"].unique()))
    print("Produits resolus :", resolus)

    resume, tous_ev, profils_txt = [], [], []
    for cible, reel in resolus.items():
        serie = jour[jour["produit"] == reel].sort_values("date").reset_index(drop=True)
        resume.append(decrire_serie(serie, cible))

        ev = evenements(serie)
        ev.insert(0, "produit", cible)
        tous_ev.append(ev)

        for cle, tab in profil_calendaire(serie).items():
            tab.insert(0, "produit", cible)
            tab.insert(1, "marqueur", cle)
            profils_txt.append(tab.rename(columns={cle: "valeur"}))

        slots = heure_du_batch(reel, config)
        if not slots.empty:
            slots.insert(0, "produit", cible)
            slots.to_csv(SORTIE / f"slots_{normaliser(cible).replace(' ', '_')}.csv", index=False)
            print(f"\n[{cible}] part de creneaux 15 min non nuls : "
                  f"{slots.attrs['part_creneaux_non_nuls_pct']} %")
            print(f"[{cible}] concentration intra-jour (part du plus gros creneau) :")
            print(pd.Series(slots.attrs["concentration_intra_jour"]).round(3).to_string())
            print(f"[{cible}] top 10 creneaux par volume :")
            print(slots.head(10)[["horaire", "n_creneaux_actifs", "volume_total", "volume_median"]].to_string(index=False))

        # serie mensuelle et hebdomadaire
        s = serie.set_index("date")["nb_transactions"]
        s.resample("MS").sum().to_frame("volume").to_csv(
            SORTIE / f"mensuel_{normaliser(cible).replace(' ', '_')}.csv")
        s.resample("W").sum().to_frame("volume").to_csv(
            SORTIE / f"hebdo_{normaliser(cible).replace(' ', '_')}.csv")

    df_resume = pd.DataFrame(resume)
    df_resume.to_csv(SORTIE / "phase1_resume.csv", index=False)
    print("\n=== PHASE 1 — RESUME ===")
    print(df_resume.to_string(index=False))

    df_ev = pd.concat(tous_ev, ignore_index=True)
    df_ev.to_csv(SORTIE / "phase3_evenements.csv", index=False)
    print("\n=== PHASE 3 — EVENEMENTS ACTIFS (extrait) ===")
    for cible in resolus:
        sous = df_ev[df_ev["produit"] == cible]
        print(f"\n--- {cible} : {len(sous)} journees actives ---")
        print(sous.head(40).to_string(index=False))
        if len(sous) > 40:
            print(f"... ({len(sous) - 40} lignes de plus, voir CSV)")
        if sous["ecart_jours"].notna().any():
            print("Ecarts entre evenements (jours) :")
            print(sous["ecart_jours"].describe().round(2).to_string())

    df_prof = pd.concat(profils_txt, ignore_index=True)
    df_prof.to_csv(SORTIE / "phase2_profils_calendaires.csv", index=False)
    print("\n=== PHASE 2 — PROFILS CALENDAIRES ===")
    for cible in resolus:
        for marqueur in ["jour_semaine", "jour_du_mois", "jours_avant_fin_mois"]:
            sous = df_prof[(df_prof["produit"] == cible) & (df_prof["marqueur"] == marqueur)]
            if sous.empty:
                continue
            print(f"\n--- {cible} / {marqueur} ---")
            print(sous[["valeur", "n_jours", "n_actifs", "taux_actif", "volume_moyen", "volume_total"]]
                  .to_string(index=False))

    (SORTIE / "phase1_resume.json").write_text(json.dumps(resume, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
