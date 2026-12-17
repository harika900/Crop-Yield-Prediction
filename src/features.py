"""Features available at the forecast date. Fit imputers and encoders in each fold."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from src.dataset import PROCESSED, assemble

LABELS = {
    "ph": "Soil pH", "n_ppm": "Nitrate N", "p_ppm": "Mehlich III P",
    "k_ppm": "Potassium K", "om_pct": "Organic matter",
    "rain_mm": "Rainfall", "temp_c": "Mean temperature",
    "humidity_pct": "Relative humidity", "late_max_c": "Late maximum temperature",
    "hot_days": "Hot days", "rain_temp": "Rainfall × temperature",
    "texture": "Soil texture",
}
NUMERIC = list(LABELS)[:-1]
COLUMNS = NUMERIC + ["texture"]
INPUTS = [c for c in COLUMNS if c != "rain_temp"]
TARGET = "yield_t_ha"


def engineer(df):
    frame = df.copy()
    frame["rain_temp"] = frame.rain_mm * frame.temp_c
    return frame


def transformer():
    return ColumnTransformer([
        ("numbers", SimpleImputer(strategy="median"), NUMERIC),
        ("soil", make_pipeline(SimpleImputer(strategy="constant", fill_value="Unreported"),
                               OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
         ["texture"])])


def prepare():
    df = engineer(assemble()).sort_values(["Year", "Env"])
    PROCESSED.mkdir(exist_ok=True, parents=True)
    path = PROCESSED / "training.csv"
    df[["Env", "Year", *COLUMNS, TARGET]].to_csv(path, index=False)
    return pd.read_csv(path)


if __name__ == "__main__":
    print(prepare().describe().T)
