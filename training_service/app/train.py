"""Training service (Practice 4).

    docker compose run --rm trainer

data -> descriptive stats -> baseline Ridge run -> Optuna search (parent run
+ one nested child run per trial) -> final XGBoost run (model with signature,
data_stats.json, target_distributions.png, reference_data.parquet, dataset
input with digest) -> register a new version of the model -> alias @prod.

The baseline is registered too (alias @baseline): it is the second, distinct
version used for the rollback experiment (R3.5).
"""

import logging
import os
import tempfile
import time
from pathlib import Path

import mlflow
import mlflow.data
import mlflow.sklearn
import optuna
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from .model import (
    DATA_PATH,
    FEATURES,
    SEED,
    TARGET,
    TEST_SIZE,
    build_baseline,
    build_model,
    evaluate,
    load_data,
)
from .stats import compute_stats, target_figure

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("trainer")

MODEL_NAME = os.getenv("MODEL_NAME", "house-price")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "prod")
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT_NAME", "house-price")
N_TRIALS = int(os.getenv("N_TRIALS", "20"))
CV_FOLDS = 5
REGISTER_BASELINE = os.getenv("REGISTER_BASELINE", "1") == "1"


def search_space(trial: optuna.Trial) -> dict:
    """Bounded search space (R2.5)."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
    }


def log_data_artifacts(dataset, stats: dict, fig, X_train) -> None:
    """Artifacts that travel with every registered version (R2.8-R2.10)."""
    mlflow.log_input(dataset, context="train")
    mlflow.log_dict(stats, "data_stats.json")
    mlflow.log_metrics({
        "data_n_rows": stats["n_rows"],
        "target_skew_before": stats["target"]["skew_before"],
        "target_skew_after_log1p": stats["target"]["skew_after_log1p"],
    })
    mlflow.log_figure(fig, "target_distributions.png")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "reference_data.parquet"
        X_train[FEATURES].to_parquet(path, index=False)
        mlflow.log_artifact(str(path))


def register(run_id: str, alias: str) -> str:
    version = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
    MlflowClient().set_registered_model_alias(MODEL_NAME, alias, version.version)
    log.info("registered %s version %s, alias @%s -> v%s", MODEL_NAME, version.version, alias, version.version)
    return version.version


def main() -> None:
    t_start = time.perf_counter()
    mlflow.set_experiment(EXPERIMENT)

    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED
    )
    log.info("data: %s rows, train=%s, test=%s", len(df), len(X_train), len(X_test))

    stats = compute_stats(df)
    fig = target_figure(df)
    dataset = mlflow.data.from_pandas(df, source=str(DATA_PATH), targets=TARGET, name="ames_train")
    log.info(
        "target skew: before=%.3f, after log1p=%.3f; dataset digest=%s",
        stats["target"]["skew_before"], stats["target"]["skew_after_log1p"], dataset.digest,
    )

    # ---- 1. baseline under identical conditions (R2.1) -------------------
    with mlflow.start_run(run_name="ridge-baseline") as run:
        baseline = build_baseline().fit(X_train, y_train)
        base_metrics = evaluate(baseline, X_test, y_test)
        mlflow.log_params({"model": "Ridge", "alpha": 1.0, "test_size": TEST_SIZE, "random_state": SEED})
        mlflow.log_metrics(base_metrics)
        log_data_artifacts(dataset, stats, fig, X_train)
        mlflow.sklearn.log_model(
            baseline, name="model",
            signature=infer_signature(X_train, baseline.predict(X_train)),
        )
        baseline_run_id = run.info.run_id
    log.info("baseline Ridge hold-out: %s", {k: round(v, 4) for k, v in base_metrics.items()})

    # ---- 2. Optuna search: parent run + nested child per trial (R2.4) ----
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    with mlflow.start_run(run_name="xgboost-optuna") as parent:
        mlflow.log_params({"n_trials": N_TRIALS, "sampler": "TPE", "sampler_seed": SEED, "cv_folds": CV_FOLDS})
        mlflow.log_input(dataset, context="train")

        def objective(trial: optuna.Trial) -> float:
            params = search_space(trial)
            with mlflow.start_run(run_name=f"trial-{trial.number:02d}", nested=True):
                scores = cross_val_score(build_model(params), X_train, y_train, cv=cv, scoring="r2")
                mlflow.log_params(params)
                mlflow.log_metrics({"cv_r2": float(scores.mean()), "cv_r2_std": float(scores.std())})
            return float(scores.mean())

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED),
            study_name="house-price-xgb",
        )
        study.optimize(objective, n_trials=N_TRIALS)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_cv_r2", study.best_value)
    log.info("best trial #%s cv_r2=%.4f params=%s", study.best_trial.number, study.best_value, study.best_params)

    # ---- 3. final model, registration and alias (R2.6-R2.11) -------------
    with mlflow.start_run(run_name="xgboost-final") as run:
        final_model = build_model(study.best_params)
        final_model.fit(X_train, y_train)
        mlflow.log_params(study.best_params)
        mlflow.log_param("optuna_parent_run_id", parent.info.run_id)
        final_metrics = evaluate(final_model, X_test, y_test)
        mlflow.log_metrics(final_metrics)
        log_data_artifacts(dataset, stats, fig, X_train)
        signature = infer_signature(X_train, final_model.predict(X_train))
        mlflow.sklearn.log_model(final_model, name="model", signature=signature)
        final_run_id = run.info.run_id
    log.info("final XGBoost hold-out: %s", {k: round(v, 4) for k, v in final_metrics.items()})

    if REGISTER_BASELINE:
        register(baseline_run_id, "baseline")
    version = register(final_run_id, MODEL_ALIAS)

    log.info("comparison (hold-out, same split random_state=%s):", SEED)
    log.info("  %-10s %10s %10s %10s %8s", "model", "R2", "MAE", "RMSE", "MAPE")
    for name, m in (("Ridge", base_metrics), ("XGBoost", final_metrics)):
        log.info("  %-10s %10.4f %10.0f %10.0f %7.2f%%", name, m["test_r2"], m["test_mae"], m["test_rmse"], 100 * m["test_mape"])
    log.info("done in %.1fs: models:/%s@%s -> version %s", time.perf_counter() - t_start, MODEL_NAME, MODEL_ALIAS, version)


if __name__ == "__main__":
    main()
