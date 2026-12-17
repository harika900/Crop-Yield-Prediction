"""Forward validation by season. Each environment counts once."""
from sklearn.metrics import root_mean_squared_error, r2_score, mean_absolute_percentage_error, mean_absolute_error
import pandas as pd
from src.features import COLUMNS, TARGET


def blocks(frame):
    years = sorted(frame.Year.unique())
    for year in years[4:]:
        yield frame.loc[frame.Year < year], frame.loc[frame.Year == year]


def scores(y, pred):
    return dict(rmse=float(root_mean_squared_error(y, pred)),
                mae=float(mean_absolute_error(y, pred)),
                mape_pct=100*float(mean_absolute_percentage_error(y, pred)),
                r2=float(r2_score(y, pred)))


def evaluate(model, train, test):
    if train.Year.max() >= test.Year.min() or set(train.Env) & set(test.Env):
        raise ValueError("Time blocks overlap or are out of order")
    model.fit(train[COLUMNS], train[TARGET])
    pred = model.predict(test[COLUMNS])
    out = test[["Env", "Year", TARGET]].copy()
    out["prediction"] = pred
    out["error"] = pred - test[TARGET]
    return out, scores(test[TARGET], pred)
