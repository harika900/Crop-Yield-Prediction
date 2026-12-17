"""Reduce G2F plots to trial means. Require inputs known by the end of day 90."""
import pandas as pd
import numpy as np
from src.sources import ROOT, RAW

INTERIM = ROOT / "data/interim"
PROCESSED = ROOT / "data/processed"
KEY = ["Env", "Year"]
DAYS = 90


def trial_means(plots):
    plots = plots.copy()
    for col in ["Date_Planted", "Date_Harvested"]:
        plots[col] = pd.to_datetime(plots[col], format="%m/%d/%y")
    # For staggered planting, use the most frequent date (earliest in a tie).
    trials = plots.groupby(KEY, as_index=False).agg(
        planted=("Date_Planted", lambda d: d.mode().iloc[0]),
        harvest=("Date_Harvested", "min"),
        plots=("Yield_Mg_ha", "count"), yield_t_ha=("Yield_Mg_ha", "mean"))
    trials["cutoff"] = trials.planted + pd.Timedelta(days=DAYS-1)
    return trials


def seasonal_weather(daily, trials):
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily.Date, format="%Y%m%d")
    if daily.duplicated(["Env", "date"]).any():
        raise ValueError("Duplicate weather day for the same trial")
    daily["Year"] = daily.date.dt.year
    w = daily.merge(trials[KEY + ["planted"]], on=KEY, validate="many_to_one")
    w["day"] = (w.date - w.planted).dt.days + 1
    w = w.loc[w.day.between(1, DAYS)].copy()
    valid = (w.PRECTOTCORR.ge(0) & w.RH2M.between(0, 100) &
             w.T2M.between(-50, 60) & w.T2M_MAX.between(-50, 65))
    w = w.loc[valid].copy()
    w["late_max"] = w.T2M_MAX.where(w.day.between(61, 90))
    w["hot"] = w.T2M_MAX.ge(32)
    return w.groupby(KEY, as_index=False).agg(
        weather_days=("day", "size"), rain_mm=("PRECTOTCORR", "sum"),
        temp_c=("T2M", "mean"), humidity_pct=("RH2M", "mean"),
        late_max_c=("late_max", "mean"), hot_days=("hot", "sum"))


def assemble():
    read = lambda name: pd.read_csv(RAW / f"{name}.csv.gz")
    trials = trial_means(read("trials"))
    soil = read("soil").rename(columns={
        "1:1 Soil pH": "ph", "Nitrate-N ppm N": "n_ppm", "Mehlich P-III ppm P": "p_ppm",
        "Potassium ppm K": "k_ppm", "Organic Matter LOI %": "om_pct", "Texture": "texture"})
    soil["reported"] = pd.to_datetime(soil.pop("Date Reported"), format="%m/%d/%Y")
    weather = seasonal_weather(read("weather"), trials)
    all_rows = (trials.merge(soil, on=KEY, how="left", validate="one_to_one")
                .merge(weather, on=KEY, how="left", validate="one_to_one"))
    all_rows["status"] = np.select(
        [all_rows.reported.isna(), all_rows.reported.gt(all_rows.cutoff),
         all_rows.weather_days.ne(DAYS), all_rows.harvest.le(all_rows.cutoff) | all_rows.harvest.isna(),
         all_rows.yield_t_ha.isna() | all_rows.yield_t_ha.le(0)],
        ["no soil report", "late soil report", "incomplete weather",
         "harvest date check", "no usable yield"], default="included")
    INTERIM.mkdir(exist_ok=True, parents=True)
    all_rows.to_csv(INTERIM / "audit.csv", index=False)
    usable = all_rows.loc[all_rows.status.eq("included")].drop(columns="status")
    usable.to_csv(INTERIM / "merged.csv", index=False)
    return usable


if __name__ == "__main__":
    print(assemble().groupby("Year").yield_t_ha.describe())
