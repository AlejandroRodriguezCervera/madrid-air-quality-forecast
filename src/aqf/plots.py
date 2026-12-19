"""Static figures for the README and the training report (light theme, PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.dates

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "font.size": 10,
    }
)


def mae_by_horizon(by_h: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.4))
    series = [
        ("model_mae", "LightGBM", BLUE),
        ("persistence_24h_mae", "Persistence (same hour today)", ORANGE),
        ("mean_same_hour_7d_mae", "7-day mean of same hour", AQUA),
    ]
    for col, label, color in series:
        ax.plot(by_h["horizon"], by_h[col], color=color, lw=2, marker="o", ms=4, label=label)
    ax.set_xlabel("Forecast horizon (hours after the 23:00 issue time)")
    ax.set_ylabel("MAE (µg/m³)")
    ax.set_title("Holdout error by forecast horizon (NO₂, all stations)")
    ax.set_xlim(0.5, 24.5)
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax.set_ylim(0, None)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def importance(imp: pd.DataFrame, path: Path, top: int = 15) -> None:
    d = imp.head(top).iloc[::-1]
    share = d["gain"] / imp["gain"].sum() * 100
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(d["feature"], share, color=BLUE, height=0.6)
    for y, v in enumerate(share):
        ax.text(v + 0.3, y, f"{v:.1f}%", va="center", color=INK, fontsize=8)
    ax.set_xlabel("Share of total split gain (%)")
    ax.set_title(f"Top {top} features (point model)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def example_week(scored: pd.DataFrame, path: Path, station: int = 8) -> None:
    d = scored[scored["station"] == station].sort_values("target_time")
    if d.empty:
        return
    # pick the week with the highest observed peak in the holdout: the hardest case
    peak_day = d.loc[d["target"].idxmax(), "target_time"].normalize()
    start = peak_day - pd.Timedelta(days=3)
    w = d[(d["target_time"] >= start) & (d["target_time"] < start + pd.Timedelta(days=7))]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.fill_between(
        w["target_time"], w["q10"], w["q90"], color=BLUE, alpha=0.18, lw=0, label="80% interval"
    )
    ax.plot(w["target_time"], w["target"], color=INK, lw=1.6, label="Observed")
    ax.plot(w["target_time"], w["pred"], color=BLUE, lw=2, label="Forecast (issued day before)")
    ax.set_ylabel("NO₂ (µg/m³)")
    ax.set_title(f"Day-ahead forecasts around the holdout's worst episode: station {station}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3)
    ax.set_ylim(0, None)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%a %d %b"))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def training_figures(scored, by_h, by_s, imp, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    mae_by_horizon(by_h, out / "mae_by_horizon.png")
    importance(imp, out / "feature_importance.png")
    example_week(scored, out / "example_week.png")
