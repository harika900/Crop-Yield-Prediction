"""Print MLflow experiment records created by a local rebuild."""
import os
from src.sources import ROOT
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
import mlflow

if __name__ == "__main__":
    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    exp = mlflow.get_experiment_by_name("Maize day 90")
    if exp is None:
        print("Rebuild first, or view reports/mlflow_runs.csv for the original scores.")
    else:
        print(mlflow.search_runs([exp.experiment_id])[
            ["run_id", "tags.mlflow.runName", "metrics.rmse", "metrics.mape_pct", "metrics.r2"]
        ].to_string(index=False))
