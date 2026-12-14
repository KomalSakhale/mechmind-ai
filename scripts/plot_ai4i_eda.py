"""Save exploratory charts for the AI4I dataset."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save files without opening windows
import matplotlib.pyplot as plt

from mechmind.data.ai4i import PROJECT_ROOT, load_ai4i

OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures" / "ai4i"
NORMAL_COLOR = "#257de0"   # blue
FAILURE_COLOR = "#f47230"  # orange

SENSORS = {
    "air_temp_k": "Air temperature (K)",
    "process_temp_k": "Process temperature (K)",
    "rotational_speed_rpm": "Rotational speed (rpm)",
    "torque_nm": "Torque (Nm)",
    "tool_wear_min": "Tool wear (min)",
}

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e5e5e5",
    "axes.axisbelow": True,
})


def plot_sensor_distributions(df, out: Path) -> None:
    """One small chart per sensor: normal vs failed machines."""
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    normal = df[df["machine_failure"] == 0]
    failed = df[df["machine_failure"] == 1]

    for ax, (column, label) in zip(axes, SENSORS.items()):
        # density=True rescales each group, so the small failure group
        # is still visible next to the large normal group
        ax.hist(normal[column], bins=40, density=True, alpha=0.6,
                color=NORMAL_COLOR, label=f"Normal (n={len(normal):,})")
        ax.hist(failed[column], bins=40, density=True, alpha=0.6,
                color=FAILURE_COLOR, label=f"Failed (n={len(failed):,})")
        ax.set_title(label)
        ax.set_yticks([])

    axes[0].legend(frameon=False)
    fig.suptitle("Sensor distributions: normal vs failed machines")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_speed_vs_torque(df, out: Path) -> None:
    """Scatter of speed against torque, failures drawn on top."""
    fig, ax = plt.subplots(figsize=(8, 6))
    normal = df[df["machine_failure"] == 0]
    failed = df[df["machine_failure"] == 1]

    ax.scatter(normal["rotational_speed_rpm"], normal["torque_nm"],
               s=6, alpha=0.3, color=NORMAL_COLOR, label="Normal")
    ax.scatter(failed["rotational_speed_rpm"], failed["torque_nm"],
               s=16, color=FAILURE_COLOR, edgecolor="white", linewidth=0.5,
               label="Failed")
    ax.set_xlabel("Rotational speed (rpm)")
    ax.set_ylabel("Torque (Nm)")
    ax.set_title("Rotational speed vs torque")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_failure_rate_by_type(df, out: Path) -> None:
    """Failure rate for each product type (L, M, H)."""
    rates = df.groupby("type")["machine_failure"].mean().reindex(["L", "M", "H"])
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(rates.index, rates.values * 100, color=NORMAL_COLOR, width=0.5)
    ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.set_ylabel("Failure rate (%)")
    ax.set_title("Failure rate by product type")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_ai4i()

    plot_sensor_distributions(data, OUTPUT_DIR / "sensor_distributions.png")
    plot_speed_vs_torque(data, OUTPUT_DIR / "speed_vs_torque.png")
    plot_failure_rate_by_type(data, OUTPUT_DIR / "failure_rate_by_type.png")

    print(f"Saved 3 charts to {OUTPUT_DIR}")