"""Compare two tree methods to a prior-mean baseline, then lock the 2023 test."""
import os
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from src.features import COLUMNS, INPUTS, TARGET, prepare, transformer
from src.sources import ROOT
from src.modeling.evaluate import blocks, evaluate, scores

REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
SEED = 42
BASELINE = "Mean baseline"
RF = "Random Forest"
GB = "Gradient Boosting"
TEST_YEAR = 2023


def candidate(name):
    choices = {
        BASELINE: DummyRegressor(),
        RF: RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_depth=5,
                                  max_features=0.7, random_state=SEED),
        GB: GradientBoostingRegressor(n_estimators=80, learning_rate=0.04,
                                      max_depth=2, min_samples_leaf=5, random_state=SEED)}
    return Pipeline([("prep", transformer()), ("model", choices[name])])


def train():
    # The skinny MLflow client is sufficient for local experiment records.
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    import mlflow
    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment("Maize day 90")
    for folder in [REPORTS, MODELS]:
        folder.mkdir(exist_ok=True, parents=True)
    df = prepare()
    dev, holdout = df[df.Year < TEST_YEAR], df[df.Year == TEST_YEAR]
    results, predictions, logs = [], [], []

    def log_run(name, stage, metrics, model, n, years):
        with mlflow.start_run(run_name=f"{name} | {stage}") as run:
            mlflow.log_params({"algorithm": name, "period": years, "validation": stage,
                               "n_scored": n, **model["model"].get_params()})
            mlflow.log_metrics(metrics)
            logs.append(dict(run_id=run.info.run_id, model=name, stage=stage, years=years,
                             rows=n, **metrics))

    for name in [BASELINE, RF, GB]:
        folds = []
        for train_rows, valid_rows in blocks(dev):
            year = int(valid_rows.Year.min())
            model = candidate(name)
            scored, metrics = evaluate(model, train_rows, valid_rows)
            folds.append(scored)
            results.append(dict(model=name, stage="fold", year=year, train_n=len(train_rows),
                                n=len(valid_rows), **metrics))
        oof = pd.concat(folds)
        pooled = scores(oof[TARGET], oof.prediction)
        log_run(name, "forward", pooled, model, len(oof), "2019-2022")
        results.append(dict(model=name, stage="forward", year="2019-2022", n=len(oof), **pooled))
        predictions.append(oof.assign(model=name, stage="forward"))

    # Pick the ML model by pooled validation RMSE, with MAPE as tie breaker.
    best = min((r for r in results if r["stage"] == "forward" and r["model"] != BASELINE),
               key=lambda row: (row["rmse"], row["mape_pct"]))["model"]
    for name in [BASELINE, best]:
        model = candidate(name)
        scored, metrics = evaluate(model, dev, holdout)
        predictions.append(scored.assign(model=name, stage="test"))
        log_run(name, "test", metrics, model, len(holdout), str(TEST_YEAR))
        results.append(dict(model=name, stage="test", year=TEST_YEAR, train_n=len(dev),
                            n=len(holdout), **metrics))
    # This is the exact selected model tested above. No refit on test rows.
    joblib.dump(model, MODELS / "maize.joblib", compress=3)
    model_info = {"selected": best, "training_rows": len(dev), "test_rows": len(holdout),
                  "test": metrics, "predictors": COLUMNS, "params": model["model"].get_params(),
                  "ranges": {k: [float(dev[k].min()), float(dev[k].max())]
                             for k in INPUTS if k != "texture"},
                  "textures": sorted(dev.texture.dropna().unique().tolist())}
    (MODELS / "summary.json").write_text(json.dumps(model_info, indent=2), encoding="utf8")
    table = pd.DataFrame(results)
    table.to_csv(REPORTS / "metrics.csv", index=False)
    pd.concat(predictions).to_csv(REPORTS / "predictions.csv", index=False)
    pd.DataFrame(logs).to_csv(REPORTS / "mlflow_runs.csv", index=False)
    print(table.round(3).to_string(index=False))
    return model, df, model_info


if __name__ == "__main__":
    train()
