"""Save degradation charts for NASA C-MAPSS FD001 (training engines only)."""

import matplotlib

matplotlib.use("Agg")  # save files without opening windows
import matplotlib.pyplot as plt
import pandas as pd

from mechmind.data.cmapss import PROJECT_ROOT, load_cmapss

OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures" / "cmapss"
LINE_COLOR = "#257de0"     # blue: individual engines
MEDIAN_COLOR = "#0f4a96"   # dark blue: typical engine
MAX_CYCLES_SHOWN = 250

# The 14 sensors that change in FD001 (see the data-quality report)
CANDIDATE_SENSORS = [f"sensor_{i}" for i in
                     (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e5e5e5",
    "axes.axisbelow": True,
})


def add_cycles_to_failure(df: pd.DataFrame) -> pd.DataFrame:
    """For training engines: how many cycles were left before failure."""
    last_cycle = df.groupby("unit")["cycle"].transform("max")
    return df.assign(cycles_to_failure=last_cycle - df["cycle"])


def plot_sensor_trends(df: pd.DataFrame, out) -> None:
    """One small chart per sensor, all engines lined up at failure (0)."""
    recent = df[df["cycles_to_failure"] <= MAX_CYCLES_SHOWN]
    fig, axes = plt.subplots(2, 7, figsize=(24, 7), sharex=True)

    for ax, sensor in zip(axes.flat, CANDIDATE_SENSORS):
        for _, engine in recent.groupby("unit"):
            ax.plot(engine["cycles_to_failure"], engine[sensor],
                    color=LINE_COLOR, alpha=0.08, linewidth=0.8)
        typical = recent.groupby("cycles_to_failure")[sensor].median()
        ax.plot(typical.index, typical.values, color=MEDIAN_COLOR, linewidth=2)
        ax.set_title(sensor)
        ax.set_xlim(MAX_CYCLES_SHOWN, 0)  # time flows left to right, failure at the right

    for ax in axes[1]:
        ax.set_xlabel("Cycles before failure")
    fig.suptitle("FD001 sensors as engines approach failure "
                 "(thin lines: 100 engines, thick line: median)")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def print_trend_strength(df: pd.DataFrame) -> None:
    """Rank correlation of each sensor with cycles left before failure."""
    corr = (df[CANDIDATE_SENSORS]
            .corrwith(df["cycles_to_failure"], method="spearman")
            .sort_values(key=abs, ascending=False))
    print("Correlation with cycles before failure (-1 to +1):")
    print(corr.round(3).to_string())


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train = add_cycles_to_failure(load_cmapss("train"))

    plot_sensor_trends(train, OUTPUT_DIR / "sensor_trends.png")
    print_trend_strength(train)
    print(f"\nSaved chart to {OUTPUT_DIR}")