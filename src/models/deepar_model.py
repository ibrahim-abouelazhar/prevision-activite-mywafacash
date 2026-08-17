import logging
import time
import pandas as pd
import numpy as np
import torch
from gluonts.dataset.common import ListDataset
from gluonts.torch.model.deepar import DeepAREstimator
from gluonts.torch.distributions import NegativeBinomialOutput, StudentTOutput
from gluonts.evaluation.backtest import make_evaluation_predictions
from tqdm import tqdm

from src.config_loader import maille_du_produit

logger = logging.getLogger(__name__)

def preparer_dataset_gluonts(df: pd.DataFrame, config: dict, maille: str) -> tuple[ListDataset, list]:
    freqs = {"15min": "15min", "heure": "h", "jour": "D"}
    freq = freqs[maille]
    
    exclues_base = {
        "nb_transactions", "date", "produit", "dans_perimetre", 
        "donnee_suspecte", "echantillon", "actif_en_test", "regime_tarifaire",
        "_horodatage", "slot", "heure"
    }
    feat_cols = [
        c for c in df.columns 
        if c not in exclues_base and not c.startswith(("lag_", "moy_", "ect_", "pred_"))
    ]
    
    df_feats = df[feat_cols].astype(np.float32)
    df_feats.fillna(0.0, inplace=True)
    
    dataset_list = []
    produits_ordonnes = []
    
    for produit, grp in df.groupby("produit", observed=True):
        if maille_du_produit(config, str(produit)) != maille:
            continue
            
        grp = grp.sort_values("date")
        target = grp["nb_transactions"].values.astype(np.float32)
        start = grp["date"].min()
        
        feat_dynamic_real = df_feats.loc[grp.index].values.T
        
        dataset_list.append({
            "target": target,
            "start": pd.Period(start, freq=freq),
            "item_id": str(produit),
            "feat_dynamic_real": feat_dynamic_real
        })
        produits_ordonnes.append(produit)
        
    return ListDataset(dataset_list, freq=freq), produits_ordonnes

def entrainer(train_df: pd.DataFrame, valid_df: pd.DataFrame, config: dict, maille: str):
    params = config["modele_deepar"]
    ctx_len = params["context_length"][maille]
    pred_len = params["prediction_length"]
    epochs = params["epochs"]
    batch_size = params["batch_size"]
    lr = params["learning_rate"]
    
    train_ds, _ = preparer_dataset_gluonts(train_df, config, maille)
    valid_ds, _ = preparer_dataset_gluonts(valid_df, config, maille) # Optionnel pour early stopping si utilise
    
    freqs = {"15min": "15min", "heure": "h", "jour": "D"}
    freq = freqs[maille]
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"DeepAR s'execute sur : {device}")
    
    first_entry = next(iter(train_ds))
    num_feat = first_entry["feat_dynamic_real"].shape[0] if "feat_dynamic_real" in first_entry else 0
    
    if params["distribution"] == "NegativeBinomial":
        distr = NegativeBinomialOutput()
    else:
        distr = StudentTOutput()
        
        
    trainer_kwargs = {
        "max_epochs": epochs,
        "accelerator": "gpu" if device == "cuda" else "cpu",
        "devices": 1,
        "enable_progress_bar": False,
        "enable_model_summary": False
    }
    
    estimator = DeepAREstimator(
        freq=freq,
        prediction_length=pred_len,
        context_length=ctx_len,
        num_layers=params["num_layers"],
        hidden_size=params["hidden_size"],
        dropout_rate=params["dropout_rate"],
        distr_output=distr,
        num_feat_dynamic_real=num_feat,
        batch_size=batch_size,
        lr=lr,
        trainer_kwargs=trainer_kwargs
    )
    
    t0 = time.time()
    predictor = estimator.train(training_data=train_ds, validation_data=valid_ds, num_workers=0)
    duree_s = time.time() - t0
    
    return predictor, {
        "maille": maille,
        "epochs": epochs,
        "device": device,
        "context_length": ctx_len,
        "hidden_size": params["hidden_size"],
        "num_layers": params["num_layers"],
        "distribution": params["distribution"],
        "duree_entrainement_s": round(duree_s, 1),
        "iterations_retenues": epochs,  # compatibilite avec lightgbm
    }

def predire(predictor, entrainement: pd.DataFrame, validation: pd.DataFrame, config: dict, maille: str) -> np.ndarray:
    """Produit des predictions a 1 pas d'horizon pour toute la fenetre de validation.
    
    Pour comparer strictement avec LightGBM, on doit predire chaque `t+1` de `validation`
    en connaissant l'historique reel jusqu'a `t`. GluonTS ne propose pas de backtest glissant
    natif rapide pour cela, donc on construit un jeu de sequences artificielles.
    """
    freqs = {"15min": "15min", "heure": "h", "jour": "D"}
    freq = freqs[maille]
    
    exclues_base = {
        "nb_transactions", "date", "produit", "dans_perimetre", 
        "donnee_suspecte", "echantillon", "actif_en_test", "regime_tarifaire",
        "_horodatage", "slot", "heure"
    }
    feat_cols = [
        c for c in entrainement.columns 
        if c not in exclues_base and not c.startswith(("lag_", "moy_", "ect_", "pred_"))
    ]
    
    df_complet = pd.concat([entrainement, validation], ignore_index=False)
    df_feats = df_complet[feat_cols].astype(np.float32)
    df_feats.fillna(0.0, inplace=True)
    
    dataset_list = []
    # On va conserver l'index global pour reaffecter les predictions correctement
    indices_globaux = []
    
    logger.info("Construction du dataset roulant pour validation...")
    for produit, grp_valid in validation.groupby("produit", observed=True):
        if maille_du_produit(config, str(produit)) != maille:
            continue
            
        grp_complet = df_complet[df_complet["produit"] == produit].sort_values("date")
        grp_valid = grp_valid.sort_values("date")
        
        target_complet = grp_complet["nb_transactions"].values.astype(np.float32)
        start = grp_complet["date"].min()
        feat_dynamic_real_complet = df_feats.loc[grp_complet.index].values.T
        
        # L'index du debut de la validation dans le tableau complet du produit
        idx_debut_valid = len(grp_complet) - len(grp_valid)
        
        # Pour chaque pas de temps dans la validation, on cree une sequence qui s'arrete juste avant,
        # plus le pas de temps a predire pour les features (feat_dynamic_real doit couvrir le pas a predire).
        for i in range(len(grp_valid)):
            end_idx = idx_debut_valid + i
            dataset_list.append({
                "target": target_complet[:end_idx],
                "start": pd.Period(start, freq=freq),
                "item_id": str(produit),
                "feat_dynamic_real": feat_dynamic_real_complet[:, :end_idx + 1]
            })
            indices_globaux.append(grp_valid.index[i])
            
    eval_ds = ListDataset(dataset_list, freq=freq)
    
    # Acceleration des predictions
    if hasattr(predictor, "batch_size"):
        predictor.batch_size = 256
    
    logger.info("Generation des predictions DeepAR...")
    with torch.no_grad():
        forecast_it = predictor.predict(eval_ds, num_samples=50)
        forecasts = list(tqdm(forecast_it, total=len(dataset_list), desc="Predictions"))
    
    # On extrait la moyenne predictive
    predictions = np.array([f.mean[0] for f in forecasts])
    
    # On reconstruit une Series indexee comme `validation`
    res = pd.Series(predictions, index=indices_globaux)
    
    # On retourne un array numpy aligne sur l'ordre de `validation`
    # Les produits hors maille n'ont pas ete predits, on les met a 0
    return res.reindex(validation.index, fill_value=0.0).values

def diagnostic_residus(
    reel: pd.Series, prevu: np.ndarray | pd.Series
) -> dict:
    y = pd.Series(reel).astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
    mu = np.asarray(prevu, dtype="float64")
    garde = ~np.isnan(y) & ~np.isnan(mu)
    y, mu = y[garde], mu[garde]
    if not len(y):
        return {"n": 0}

    residus = y - mu
    positifs = mu > 0
    pearson = np.zeros_like(y)
    pearson[positifs] = residus[positifs] / np.sqrt(mu[positifs])

    return {
        "n": len(y),
        "moyenne_reelle": float(np.mean(y)),
        "moyenne_prevue": float(np.mean(mu)),
        "variance_residus": float(np.var(residus)),
        "ratio_variance_moyenne_residus": (
            float(np.var(residus) / np.mean(y)) if np.mean(y) > 0 else np.nan
        ),
        "variance_pearson": float(np.var(pearson[positifs])) if positifs.any() else np.nan,
        "surdispersion_pearson": (
            float(np.sum(pearson[positifs] ** 2) / max(positifs.sum() - 1, 1))
            if positifs.any() else np.nan
        ),
    }
