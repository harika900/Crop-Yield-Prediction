"""Predict a trial mean, explain it and recommend checks on the inputs."""
import argparse
import json
import math
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from src.sources import ROOT
from src.features import COLUMNS, INPUTS, NUMERIC, LABELS, engineer

LIMITS = {"ph": [0, 14], "n_ppm": [0, 10000], "p_ppm": [0, 10000],
          "k_ppm": [0, 10000], "om_pct": [0, 100], "rain_mm": [0, 10000],
          "temp_c": [-50, 60], "humidity_pct": [0, 100],
          "late_max_c": [-50, 65], "hot_days": [0, 90]}
CHECKS = {
    "om_pct": "Verify the organic matter result and sampling depth against prior soil tests.",
    "ph": "Check pH with a local lab before discussing any soil amendments.",
    "n_ppm": "Confirm the sample date and nitrate N units with the soil lab.",
    "p_ppm": "Check that phosphorus came from a Mehlich III test before comparing sites.",
    "k_ppm": "Check the potassium units and compare with a recent test from the same field.",
    "texture": "Verify the texture class for the sampled plot.",
    "rain_mm": "Compare 90-day rainfall with the farm rain gauge and review irrigation records.",
    "rain_temp": "Check that rainfall and mean temperature use the same 90-day window.",
    "temp_c": "Check the planting date and verify that daily mean temperatures use Celsius.",
    "humidity_pct": "Check the 90-day humidity average against a nearby weather station.",
    "hot_days": "Review days at or above 32 °C against field notes about heat stress.",
    "late_max_c": "Verify the daily highs on days 61 to 90 and check for heat stress in field notes."
}


def load():
    folder = ROOT / "models"
    return (joblib.load(folder / "maize.joblib"),
            json.loads((folder / "summary.json").read_text(encoding="utf8")))


def validate(row, info):
    if not isinstance(row, dict) or set(row) != set(INPUTS):
        raise ValueError("Use the exact fields in examples/farm.json.")
    if row["texture"] not in info["textures"]:
        raise ValueError("Unknown soil texture. Options: " + ", ".join(info["textures"]))
    warnings = []
    for key, (lo, hi) in LIMITS.items():
        x = row[key]
        if type(x) not in (int, float) or not math.isfinite(x) or not lo <= x <= hi:
            raise ValueError(f"{key} must be a number between {lo} and {hi}")
        a, b = info["ranges"][key]
        if not a <= x <= b:
            warnings.append(f"{LABELS[key]} falls outside the training range ({a:.2f} to {b:.2f}).")
    if row["hot_days"] % 1:
        raise ValueError("Count whole hot days only.")
    if row["hot_days"] == 0 and row["late_max_c"] >= 32:
        raise ValueError("Late highs averaging at least 32 °C imply at least one hot day.")
    if row["hot_days"] == 90 and row["late_max_c"] < 32:
        raise ValueError("90 hot days require a late average high of at least 32 °C.")
    return warnings


def impacts(model, rows):
    z = model["prep"].transform(rows[COLUMNS])
    exp = shap.TreeExplainer(model["model"], feature_perturbation="tree_path_dependent")(z)
    # Sum the signed one-hot terms first. Each row still adds back to the prediction.
    sv = pd.DataFrame(exp.values[:, :len(NUMERIC)], columns=NUMERIC, index=rows.index)
    sv["texture"] = exp.values[:, len(NUMERIC):].sum(axis=1)
    if not np.allclose(exp.base_values + sv.sum(axis=1), model.predict(rows[COLUMNS]), atol=1e-6):
        raise RuntimeError("SHAP does not reconstruct the forecast")
    return exp.base_values, sv


def forecast(row, bundle=None):
    model, info = bundle or load()
    warnings = validate(row, info)
    x = engineer(pd.DataFrame([row]))
    y = float(model.predict(x[COLUMNS])[0])
    base, sv = impacts(model, x)
    impact = sv.iloc[0].sort_values(key=abs, ascending=False)
    top_soil = next(k for k in impact.index if k in ["om_pct", "ph", "n_ppm", "k_ppm", "p_ppm"])
    top_weather = next(k for k in impact.index if k in NUMERIC[5:])
    return {"yield_t_ha": y, "baseline_t_ha": float(base[0]), "shap_t_ha": impact.to_dict(),
            "checks": [CHECKS[top_soil], CHECKS[top_weather]], "warnings": warnings,
            "scope": "Research demo for G2F maize trial means. No fertilizer or irrigation doses."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, nargs="?", default=ROOT / "examples/farm.json")
    args = parser.parse_args()
    try:
        print(json.dumps(forecast(json.loads(args.profile.read_text(encoding="utf8"))),
                         indent=2, ensure_ascii=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
