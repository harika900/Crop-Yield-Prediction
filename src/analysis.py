"""Recreate the report graphics and the signed TreeSHAP export."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.sources import ROOT
from src.features import TARGET, LABELS
from src.modeling.predict import load, impacts

FIG = ROOT / "reports/figures"
GREEN, GOLD, INK, GRID = "#197254", "#B85823", "#153E31", "#DAE4DC"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRID, "xtick.color": INK, "ytick.color": INK,
                     "axes.titlelocation": "left", "axes.titleweight": "bold",
                     "axes.titlepad": 11, "axes.axisbelow": True, "grid.color": GRID})


def save(fig, name):
    FIG.mkdir(exist_ok=True, parents=True)
    fig.savefig(FIG / name, dpi=170, facecolor="white")
    plt.close(fig)


def explore(df):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    ax[0].hist(df[TARGET], bins=np.arange(1, 16), color=GREEN, edgecolor="white")
    ax[0].set(title="Distribution across trials", xlabel="Grain yield (t/ha)", ylabel="Trial count")
    ax[0].grid(axis="y")
    years = sorted(df.Year.unique())
    ax[1].boxplot([df.loc[df.Year == y, TARGET] for y in years], tick_labels=years, widths=.6,
                  medianprops={"color": GOLD, "linewidth": 2},
                  boxprops={"color": GREEN}, flierprops={"markersize": 4})
    ax[1].tick_params(axis="x", rotation=45)
    ax[1].set(title="Spread within each season", ylabel="Grain yield (t/ha)")
    ax[1].grid(axis="y")
    save(fig, "yield.png")
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.25), layout="constrained")
    for i, (ax, key) in enumerate(zip(axes.flat, ["ph", "n_ppm", "p_ppm", "k_ppm", "om_pct", "rain_mm"])):
        x = df[[key, TARGET]].dropna()
        bins = pd.qcut(x[key], 5, duplicates="drop")
        medians = x.groupby(bins, observed=True).median()
        ax.scatter(x[key], x[TARGET], alpha=.48, s=14, color=GREEN, edgecolor="none")
        ax.plot(medians[key], medians[TARGET], "o-", lw=2, ms=4, color=GOLD)
        unit = "" if key == "ph" else " (%)" if key == "om_pct" else " (mm)" if key == "rain_mm" else " (ppm)"
        ax.set(xlabel=LABELS[key]+unit, ylim=(0,16))
        ax.grid(axis="y")
        if i % 3 == 0:
            ax.set_ylabel("Yield (t/ha)")
    save(fig, "bivariate.png")


def evaluation_plot(name):
    scored = pd.read_csv(ROOT / "reports/predictions.csv")
    pred = scored.loc[(scored.model == name) & (scored.stage == "test")]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    ax[0].plot([5,15],[5,15], ls="--", color="#85968D", label="Perfect prediction")
    ax[0].scatter(pred[TARGET], pred.prediction, color=GREEN, s=38)
    ax[0].set(title="Measured and predicted yields", xlabel="Measured (t/ha)",
              ylabel="Predicted (t/ha)", xlim=(5,15), ylim=(5,15))
    ax[0].legend(frameon=False, loc="upper left", fontsize=9)
    ax[1].bar(np.arange(len(pred)), sorted(pred.error),
              color=[GOLD if x < 0 else GREEN for x in sorted(pred.error)])
    ax[1].axhline(0, color=INK, lw=.9)
    ax[1].set(title="Error by trial, lowest to highest", xticks=[],
              xlabel="Each bar represents one 2023 trial", ylabel="Prediction minus actual (t/ha)")
    for a in ax:
        a.grid(axis="y")
    save(fig, "holdout.png")


def explain(df, pipe):
    test = df[df.Year == 2023]
    bases, values = impacts(pipe, test)
    export = values.copy()
    export.insert(0, "base_t_ha", bases)
    export.insert(0, "Env", test.Env)
    export.to_csv(ROOT / "reports/shap_values.csv", index=False)
    means = values.abs().mean().sort_values()
    means.rename("mean_abs_shap_t_ha").to_csv(ROOT / "reports/importance.csv", index_label="key")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained", sharey=True)
    y = np.arange(len(means))
    axes[0].barh(y, means, color=[GOLD if k in ["n_ppm", "rain_mm"] else GREEN for k in means.index])
    axes[0].set(yticks=y, yticklabels=[LABELS[k] for k in means.index], xlabel="Mean absolute SHAP (t/ha)",
                title="Average size of each effect")
    axes[0].set_xlim(0, max(means)*1.22)
    for i, v in enumerate(means):
        axes[0].text(v+.01, i, f"{v:.3f}", va="center", fontsize=9)
    axes[1].axvline(0, color=INK, lw=1)
    for i, key in enumerate(means.index):
        vals = values[key].sort_values()
        axes[1].scatter(vals, i+np.linspace(-.23, .23, len(vals)), s=16, alpha=.78,
                        c=[GREEN if v >= 0 else GOLD for v in vals], edgecolor="none")
    axes[1].set(xlabel="Signed SHAP (t/ha)", title="Contributions in 19 test trials")
    for a in axes:
        a.grid(axis="x")
    save(fig, "shap.png")


def main():
    df = pd.read_csv(ROOT / "data/processed/training.csv")
    model, info = load()
    explore(df)
    evaluation_plot(info["selected"])
    explain(df, model)


if __name__ == "__main__":
    main()
