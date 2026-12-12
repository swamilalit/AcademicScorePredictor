"""Train, compare, tune and register the grade model.

    python -m scorepredictor.train --stage start --trials 40
    python -m scorepredictor.train --stage mid   --trials 40

1. Compare a mean baseline, Ridge, Random Forest, XGBoost and LightGBM with 5-fold CV.
2. Tune XGBoost and LightGBM with Optuna (same folds, RMSE objective); keep the better one.
3. Pick the at-risk threshold on out-of-fold predictions (max F2: missing a struggling
   student costs more than an extra check-in).
4. Score once on the held-out test set, log everything to MLflow, register the model, and
   promote it to the `champion` alias only if it beats the current champion on test RMSE.
"""

from __future__ import annotations

import argparse
import json

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    fbeta_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from .data import PASS_MARK, ROOT, SEED, TARGET, features, load, split, validate

MODELS_DIR = ROOT / "models"
# Types skops may load back from the registry (MLflow refuses anything not listed).
TRUSTED_TYPES = [
    "collections.OrderedDict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMRegressor",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBRegressor",
]
REPORTS = ROOT / "reports"
FOLDS = KFold(5, shuffle=True, random_state=SEED)


def preprocessor(stage: str, scale: bool = False) -> ColumnTransformer:
    cats, nums = features(stage)
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
            ("num", StandardScaler() if scale else "passthrough", nums),
        ],
        verbose_feature_names_out=False,
    )


def candidates(stage: str) -> dict[str, Pipeline]:
    return {
        "Mean baseline": Pipeline([("pre", preprocessor(stage)), ("m", DummyRegressor())]),
        "Ridge": Pipeline([("pre", preprocessor(stage, scale=True)), ("m", Ridge(alpha=10))]),
        "Random forest": Pipeline(
            [
                ("pre", preprocessor(stage)),
                (
                    "m",
                    RandomForestRegressor(
                        n_estimators=400, min_samples_leaf=3, random_state=SEED, n_jobs=-1
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("pre", preprocessor(stage)),
                (
                    "m",
                    XGBRegressor(
                        n_estimators=400,
                        learning_rate=0.03,
                        max_depth=4,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=SEED,
                        n_jobs=4,
                    ),
                ),
            ]
        ),
        "LightGBM": Pipeline(
            [
                ("pre", preprocessor(stage)),
                (
                    "m",
                    lgb.LGBMRegressor(
                        n_estimators=400,
                        learning_rate=0.03,
                        num_leaves=15,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        random_state=SEED,
                        verbose=-1,
                    ),
                ),
            ]
        ),
    }


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def regression_metrics(y, p) -> dict[str, float]:
    return {
        "rmse": round(rmse(y, p), 3),
        "mae": round(float(mean_absolute_error(y, p)), 3),
        "r2": round(float(r2_score(y, p)), 3),
    }


def risk_metrics(y, p, threshold: float) -> dict[str, float]:
    actual, flagged = np.asarray(y) < PASS_MARK, np.asarray(p) < threshold
    return {
        "at_risk_recall": round(float(recall_score(actual, flagged)), 3),
        "at_risk_precision": round(float(precision_score(actual, flagged)), 3),
        "flag_rate": round(float(flagged.mean()), 3),
    }


def pick_threshold(y, oof) -> float:
    """Flag a student if predicted grade < threshold; choose the threshold that maximises F2."""
    actual = np.asarray(y) < PASS_MARK
    grid = np.arange(8.0, 13.01, 0.25)
    scores = [fbeta_score(actual, np.asarray(oof) < t, beta=2) for t in grid]
    return float(grid[int(np.argmax(scores))])


def tune(kind: str, stage: str, X, y, trials: int) -> tuple[Pipeline, float]:
    def build(params: dict) -> Pipeline:
        if kind == "xgb":
            m = XGBRegressor(**params, random_state=SEED, n_jobs=4)
        else:
            m = lgb.LGBMRegressor(**params, subsample_freq=1, random_state=SEED, verbose=-1)
        return Pipeline([("pre", preprocessor(stage)), ("m", m)])

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        }
        if kind == "xgb":
            params["max_depth"] = trial.suggest_int("max_depth", 2, 6)
            params["min_child_weight"] = trial.suggest_float("min_child_weight", 1, 20, log=True)
        else:
            params["num_leaves"] = trial.suggest_int("num_leaves", 4, 48)
            params["min_child_samples"] = trial.suggest_int("min_child_samples", 5, 60)
        return rmse(y, cross_val_predict(build(params), X, y, cv=FOLDS))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=trials)
    return build(study.best_params), study.best_value


def register(stage: str, model: Pipeline, params: dict, metrics: dict, report: dict) -> dict:
    """Log to MLflow, register a new version, promote to `champion` only if it is better."""
    try:
        import mlflow
        from mlflow import MlflowClient
    except ImportError:
        return {"registered": False, "reason": "mlflow not installed"}
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("student-grade")
    name = f"student-grade-{stage}"
    with mlflow.start_run(run_name=f"{stage}-{params['model']}"):
        mlflow.log_params(params)
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        mlflow.log_dict(report, "report.json")
        info = mlflow.sklearn.log_model(
            model, name="model", registered_model_name=name, skops_trusted_types=TRUSTED_TYPES
        )
    client = MlflowClient()
    version = info.registered_model_version
    try:
        champ = client.get_model_version_by_alias(name, "champion")
        champ_rmse = client.get_run(champ.run_id).data.metrics["test_rmse"]
    except Exception:  # no champion yet
        champ_rmse = float("inf")
    promoted = metrics["rmse"] < champ_rmse
    if promoted:
        client.set_registered_model_alias(name, "champion", version)
    return {
        "registered": True,
        "model_name": name,
        "version": int(version),
        "promoted_to_champion": promoted,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["start", "mid"], default="start")
    ap.add_argument("--trials", type=int, default=40)
    args = ap.parse_args()

    df = load()
    if problems := validate(df):
        raise SystemExit(f"data validation failed: {problems}")
    train, test = split(df)
    cats, nums = features(args.stage)
    X, y = train[cats + nums], train[TARGET].to_numpy()
    Xt, yt = test[cats + nums], test[TARGET].to_numpy()

    cv = {}
    for name, pipe in candidates(args.stage).items():
        cv[name] = regression_metrics(y, cross_val_predict(pipe, X, y, cv=FOLDS))
        print(f"{name:<16} CV {cv[name]}", flush=True)

    tuned = {kind: tune(kind, args.stage, X, y, args.trials) for kind in ("xgb", "lgbm")}
    for kind, (_, score) in tuned.items():
        label = "XGBoost (tuned)" if kind == "xgb" else "LightGBM (tuned)"
        cv[label] = {"rmse": round(score, 3)}
        print(f"{label:<16} CV rmse {score:.3f}", flush=True)
    best_kind = min(tuned, key=lambda k: tuned[k][1])
    model = tuned[best_kind][0]
    best_name = "XGBoost (tuned)" if best_kind == "xgb" else "LightGBM (tuned)"

    oof = cross_val_predict(model, X, y, cv=FOLDS)
    threshold = pick_threshold(y, oof)
    model.fit(X, y)
    pred = model.predict(Xt)
    metrics = regression_metrics(yt, pred) | risk_metrics(yt, pred, threshold)
    baseline = regression_metrics(yt, np.full_like(yt, y.mean(), dtype=float))

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    out = MODELS_DIR / f"{args.stage}.joblib"
    meta = {
        "stage": args.stage,
        "model": best_name,
        "threshold": threshold,
        "categorical": cats,
        "numeric": nums,
        "test": metrics,
        "params": model.named_steps["m"].get_params(),
    }
    joblib.dump({"pipeline": model, "meta": meta}, out)
    report = {
        "stage": args.stage,
        "n_train": len(train),
        "n_test": len(test),
        "cv": cv,
        "chosen": best_name,
        "threshold": threshold,
        "test": metrics,
        "test_mean_baseline": baseline,
    }
    flat = {"model": best_name, "stage": args.stage, "threshold": threshold}
    report["registry"] = register(args.stage, model, flat, metrics, report)
    (REPORTS / f"{args.stage}.json").write_text(json.dumps(report, indent=2, default=float))
    pd.DataFrame({"actual": yt, "predicted": pred}).to_csv(
        REPORTS / f"{args.stage}_test_predictions.csv", index=False
    )
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
