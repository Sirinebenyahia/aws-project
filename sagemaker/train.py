"""Script d'entraînement SageMaker (conteneur XGBoost 1.7-1, script mode) - FD001.

Canaux attendus :
  train : train_FD001.txt
  test  : test_FD001.txt + RUL_FD001.txt
Sortie : /opt/ml/model/xgboost-model (chargé par model_fn dans l'endpoint),
         métriques dans /opt/ml/output/data/metriques.json.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb

from common.features import (DATASET, FEATURES, ajouter_rul, creer_features,
                             lire_cmapss)


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def nasa_score(y, p):
    d = np.asarray(p) - np.asarray(y)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def model_fn(model_dir):
    """Appelé par l'endpoint SageMaker pour charger le modèle."""
    booster = xgb.Booster()
    booster.load_model(os.path.join(model_dir, "xgboost-model"))
    return booster


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_estimators", type=int, default=1000)
    ap.add_argument("--learning_rate", type=float, default=0.03)
    ap.add_argument("--max_depth", type=int, default=4)
    ap.add_argument("--subsample", type=float, default=0.8)
    ap.add_argument("--colsample_bytree", type=float, default=0.8)
    ap.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "model_out"))
    ap.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN", "data"))
    ap.add_argument("--test", default=os.environ.get("SM_CHANNEL_TEST", "data"))
    a = ap.parse_args()

    train = ajouter_rul(lire_cmapss(f"{a.train}/train_{DATASET}.txt"))
    ft = creer_features(train)

    # même découpage que sur Kaggle : 80 moteurs train / 20 validation
    moteurs = np.random.default_rng(42).permutation(ft["unit"].unique())
    tr, val = ft[ft["unit"].isin(moteurs[20:])], ft[ft["unit"].isin(moteurs[:20])]

    model = xgb.XGBRegressor(
        n_estimators=a.n_estimators, learning_rate=a.learning_rate, max_depth=a.max_depth,
        subsample=a.subsample, colsample_bytree=a.colsample_bytree,
        early_stopping_rounds=50, random_state=42,
    )
    model.fit(tr[FEATURES], tr["RUL"], eval_set=[(val[FEATURES], val["RUL"])], verbose=100)
    print(f"val_rmse={rmse(val['RUL'], model.predict(val[FEATURES])):.3f};")

    # évaluation officielle : dernier cycle de chaque moteur de test
    test = lire_cmapss(f"{a.test}/test_{DATASET}.txt")
    rul = pd.read_csv(f"{a.test}/RUL_{DATASET}.txt", header=None, names=["RUL_vraie"])
    rul["unit"] = range(1, len(rul) + 1)
    der = creer_features(test).groupby("unit").tail(1).merge(rul, on="unit")
    pred = model.predict(der[FEATURES]).clip(min=0)
    metriques = {"test_rmse": rmse(der["RUL_vraie"], pred),
                 "test_nasa_score": nasa_score(der["RUL_vraie"], pred),
                 "best_iteration": int(model.best_iteration)}
    # format "nom=valeur;" pour les metric_definitions SageMaker
    print(f"test_rmse={metriques['test_rmse']:.3f}; test_nasa_score={metriques['test_nasa_score']:.1f};")

    os.makedirs(a.model_dir, exist_ok=True)
    booster = model.get_booster()
    booster.save_model(os.path.join(a.model_dir, "xgboost-model"))
    # arbres au format JSON : l'agent IA s'en sert pour expliquer chaque prédiction
    # (contributions par feature) sans avoir besoin d'installer xgboost dans la Lambda.
    if model.best_iteration is not None:
        booster = booster[: model.best_iteration + 1]
    base = json.loads(booster.save_config())["learner"]["learner_model_param"]["base_score"]
    base = float(str(base).strip("[]"))   # "1.2E2" (xgboost 1.7) ou "[1.2E2]" (xgboost 3)
    json.dump({"base_score": base, "features": FEATURES,
               "arbres": [json.loads(t) for t in booster.get_dump(with_stats=True, dump_format="json")]},
              open(os.path.join(a.model_dir, "arbres.json"), "w"))
    out_dir = os.environ.get("SM_OUTPUT_DATA_DIR", a.model_dir)
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"features": FEATURES, **metriques},
              open(os.path.join(out_dir, "metriques.json"), "w"), indent=2)
