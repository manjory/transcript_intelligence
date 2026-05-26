"""
visualize.py
------------
Produces the chart set for the deck and notebook. Every chart here carries
a specific finding — no decorative visuals.

Charts produced (in outputs/charts/):
    01_sentiment_by_call_type.png
    02_sentiment_by_category.png
    03_sentiment_over_time.png
    04_category_x_product_heatmap.png
    05_customer_health_scorecard.png
    06_feature_gaps_pain_weighted.png
    07_detect_incident_timeline.png

Style choices:
- matplotlib only (no plotly, no seaborn) — no extra deps, easy to demo,
  easy to embed.
- Consistent palette across charts: a calibrated diverging scale where red
  = negative outcomes, green = positive. Categorical charts use a muted
  qualitative palette.
- Each chart has a one-line title and a one-line subtitle that states the
  finding. The chart should be deck-ready as-is.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

# --- Visual style constants ---
# A coherent palette. Diverging red→amber→green for sentiment, muted
# qualitative for categories. Slightly off-pure colors so the chart looks
# considered, not default-matplotlib.
RED = "#c0392b"
AMBER = "#e67e22"
GREEN = "#27ae60"
BLUE = "#2980b9"
GREY = "#7f8c8d"
LIGHT_GREY = "#bdc3c7"

CALL_TYPE_COLORS = {
    "support":  RED,
    "internal": AMBER,
    "external": GREEN,
}

STATUS_COLORS = {
    "At Risk":  RED,
    "Watch":    AMBER,
    "Healthy":  BLUE,
    "Thriving": GREEN,
}


def _setup_axes(ax, title: str, subtitle: str | None = None) -> None:
    """Common styling for every chart — title + subtitle + clean spines."""
    if subtitle:
        ax.set_title(subtitle, fontsize=10, color=GREY, loc="left", pad=2)
        ax.text(0.0, 1.07, title, transform=ax.transAxes,
                fontsize=14, fontweight="bold")
    else:
        ax.set_title(title, fontsize=14, fontweight="bold", loc="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="both", length=0)
    ax.grid(axis="y", linestyle="--", alpha=0.3)


def _save(fig, output_dir: Path, filename: str) -> Path:
    """Save figure to disk with consistent settings and return the path."""
    path = output_dir / filename
    fig.savefig(path, dpi=150, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Chart 1: Sentiment by call type (boxplot)
# ---------------------------------------------------------------------------

def chart_sentiment_by_call_type(df: pd.DataFrame, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))

    # Order by ascending mean sentiment so the worst is leftmost — easier to read
    order = (
        df.groupby("call_type")["sentiment_score"].mean()
          .sort_values().index.tolist()
    )
    data = [df[df["call_type"] == ct]["sentiment_score"].dropna() for ct in order]

    bp = ax.boxplot(
        data, labels=order, patch_artist=True, widths=0.5,
        medianprops=dict(color="black", linewidth=1.5),
        flierprops=dict(marker="o", markerfacecolor=GREY,
                        markeredgecolor="none", markersize=5, alpha=0.6),
    )
    for patch, ct in zip(bp["boxes"], order):
        patch.set_facecolor(CALL_TYPE_COLORS.get(ct, GREY))
        patch.set_alpha(0.7)
        patch.set_edgecolor("none")

    # Add mean markers and labels
    for i, (ct, vals) in enumerate(zip(order, data)):
        m = vals.mean()
        ax.plot(i + 1, m, marker="D", color="black", markersize=6, zorder=3)
        ax.annotate(f"μ={m:.2f}", (i + 1, m), textcoords="offset points",
                    xytext=(10, 0), va="center", fontsize=9, color="black")

    ax.set_ylim(0.5, 5.5)
    ax.set_ylabel("Sentiment score (1-5)")
    ax.axhline(3.0, color=GREY, linestyle=":", linewidth=1, alpha=0.5)
    _setup_axes(
        ax,
        title="Sentiment by call type",
        subtitle="Support calls run nearly a full point below external — "
                 "but call type is only the second-strongest predictor.",
    )
    return _save(fig, output_dir, "01_sentiment_by_call_type.png")


# ---------------------------------------------------------------------------
# Chart 2: Sentiment by trigger category (horizontal bar)
# ---------------------------------------------------------------------------

def chart_sentiment_by_category(df: pd.DataFrame, output_dir: Path) -> Path:
    g = (df.groupby("trigger_category")
            .agg(mean=("sentiment_score", "mean"),
                 count=("sentiment_score", "count"))
            .sort_values("mean"))
    # Drop categories with N<3 from the chart (too noisy)
    g = g[g["count"] >= 3]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    # Color by where the mean sits relative to 3.0
    colors = [RED if m < 2.5 else AMBER if m < 3.5 else GREEN for m in g["mean"]]
    bars = ax.barh(g.index, g["mean"], color=colors, alpha=0.8, edgecolor="none")

    for bar, mean, count in zip(bars, g["mean"], g["count"]):
        ax.text(mean + 0.05, bar.get_y() + bar.get_height() / 2,
                f"{mean:.2f}  (n={count})",
                va="center", fontsize=9, color="black")

    ax.axvline(3.0, color=GREY, linestyle=":", linewidth=1, alpha=0.5)
    ax.set_xlim(0, 5.5)
    ax.set_xlabel("Mean sentiment score")
    _setup_axes(
        ax,
        title="Sentiment by trigger category",
        subtitle="Category explains 2x more sentiment variance than call type. "
                 "Outage/Bug/Performance dominate the pain.",
    )
    return _save(fig, output_dir, "02_sentiment_by_category.png")


# ---------------------------------------------------------------------------
# Chart 3: Sentiment over time (line, annotated with incident)
# ---------------------------------------------------------------------------

def chart_sentiment_over_time(df: pd.DataFrame, output_dir: Path) -> Path:
    timed = df.dropna(subset=["start_time"]).copy()
    timed["start_time"] = pd.to_datetime(timed["start_time"])
    weekly = (timed.set_index("start_time")["sentiment_score"]
                   .resample("W").agg(["mean", "count"]))
    weekly = weekly[weekly["count"] > 0]

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.1}
    )

    # Top: mean sentiment over time
    ax.plot(weekly.index, weekly["mean"], color=BLUE, linewidth=2,
            marker="o", markersize=5, zorder=3)
    ax.fill_between(weekly.index, weekly["mean"], 3.0,
                    where=(weekly["mean"] < 3.0),
                    color=RED, alpha=0.15, interpolate=True)
    ax.fill_between(weekly.index, weekly["mean"], 3.0,
                    where=(weekly["mean"] >= 3.0),
                    color=GREEN, alpha=0.10, interpolate=True)
    ax.axhline(3.0, color=GREY, linestyle=":", linewidth=1, alpha=0.5)

    # Annotate the dip — find the worst week
    min_week = weekly["mean"].idxmin()
    min_val = weekly["mean"].min()
    ax.annotate(
        f"  March 10 Detect incident\n  week mean: {min_val:.2f}",
        xy=(min_week, min_val),
        xytext=(min_week, min_val - 1.0),
        fontsize=9, color=RED,
        arrowprops=dict(arrowstyle="->", color=RED, alpha=0.7, lw=1),
    )

    ax.set_ylim(1, 5.5)
    ax.set_ylabel("Mean sentiment (weekly)")
    _setup_axes(
        ax,
        title="Sentiment over time",
        subtitle="A single incident dropped corpus-wide sentiment by ~1.9 points "
                 "and degraded it for ~3 weeks.",
    )

    # Bottom: call volume bars
    ax2.bar(weekly.index, weekly["count"], color=GREY, alpha=0.6, width=5,
            edgecolor="none")
    ax2.set_ylabel("Calls/wk", fontsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax2.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=0, fontsize=8)

    return _save(fig, output_dir, "03_sentiment_over_time.png")


# ---------------------------------------------------------------------------
# Chart 4: Category × Product heatmap
# ---------------------------------------------------------------------------

def chart_category_x_product(df: pd.DataFrame, output_dir: Path) -> Path:
    pivot = pd.crosstab(df["trigger_category"], df["affected_product"])
    pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).index]
    pivot = pivot[pivot.sum(axis=0).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.imshow(pivot.values, cmap="Reds", aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)

    # Annotate cells
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if val > 0:
                text_color = "white" if val > pivot.values.max() * 0.5 else "black"
                ax.text(j, i, int(val), ha="center", va="center",
                        color=text_color, fontsize=9)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="both", which="both", length=0)

    ax.set_title("Outages concentrate in Detect; Billing concentrates in Platform",
                 fontsize=10, color=GREY, loc="left", pad=2)
    ax.text(0.0, 1.10, "Category × Product call counts",
            transform=ax.transAxes, fontsize=14, fontweight="bold")
    return _save(fig, output_dir, "04_category_x_product_heatmap.png")


# ---------------------------------------------------------------------------
# Chart 5: Customer health scorecard
# ---------------------------------------------------------------------------

def chart_customer_health(scorecard: pd.DataFrame, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 6))

    # Scatter: x = mean sentiment, y = number of calls, colored by status,
    # sized by issue density (outages + billing per call).
    issue_density = (
        (scorecard["outage_call_count"] + scorecard["billing_call_count"])
        / scorecard["n_calls"].clip(lower=1)
    )
    sizes = 40 + issue_density * 400

    for status, color in STATUS_COLORS.items():
        mask = scorecard["status"] == status
        ax.scatter(
            scorecard.loc[mask, "mean_sentiment"],
            scorecard.loc[mask, "n_calls"],
            s=sizes[mask], c=color, alpha=0.7, edgecolors="white",
            linewidth=1, label=status, zorder=3,
        )

    # Label the at-risk customers (with manual jitter to avoid overlap when
    # many at-risk accounts cluster at n_calls=1 or 2)
    at_risk = scorecard[scorecard["status"] == "At Risk"].copy()
    at_risk = at_risk.sort_values(["n_calls", "mean_sentiment"])
    # Group at-risk by n_calls and stagger labels vertically within each group
    label_yoffsets = {}
    for n in at_risk["n_calls"].unique():
        group = at_risk[at_risk["n_calls"] == n]
        # Stagger: alternate up/down, increasing magnitude
        for i, idx in enumerate(group.index):
            sign = 1 if i % 2 == 0 else -1
            magnitude = ((i // 2) + 1) * 18
            label_yoffsets[idx] = sign * magnitude

    for idx, r in at_risk.iterrows():
        yoff = label_yoffsets.get(idx, 0)
        ax.annotate(
            r["external_account"],
            (r["mean_sentiment"], r["n_calls"]),
            textcoords="offset points",
            xytext=(12, yoff),
            fontsize=8, color=RED, va="center",
            arrowprops=dict(arrowstyle="-", color=RED, alpha=0.4, lw=0.5)
                if yoff != 0 else None,
        )

    ax.set_xlim(1, 5.2)
    ax.set_ylim(0, scorecard["n_calls"].max() + 1)
    ax.axvline(3.0, color=GREY, linestyle=":", linewidth=1, alpha=0.5)
    ax.set_xlabel("Mean sentiment across all calls")
    ax.set_ylabel("Number of calls in 3-month window")
    ax.legend(loc="upper left", frameon=False, fontsize=9, title="Status",
              title_fontsize=9)
    _setup_axes(
        ax,
        title="Customer Health Scorecard",
        subtitle="6 of 32 customers are At Risk — most have outage exposure. "
                 "Bubble size = issue density per call.",
    )
    return _save(fig, output_dir, "05_customer_health_scorecard.png")


# ---------------------------------------------------------------------------
# Chart 6: Pain-weighted feature gaps
# ---------------------------------------------------------------------------

def chart_feature_gaps(pain_weighted: pd.DataFrame, output_dir: Path) -> Path:
    top = pain_weighted.head(8).copy()
    if top.empty:
        return None

    top["label"] = top["affected_product"] + "  ·  " + top["trigger_category"]
    top = top.sort_values("weighted_score")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(top["label"], top["weighted_score"],
                   color=AMBER, alpha=0.85, edgecolor="none")
    for bar, count, cust in zip(bars, top["gap_count"], top["customers"]):
        ax.text(
            bar.get_width() + 0.2,
            bar.get_y() + bar.get_height() / 2,
            f"{int(count)} gaps  /  {int(cust)} customers",
            va="center", fontsize=9, color=GREY,
        )

    ax.set_xlabel("Pain-weighted score (frequency × call-sentiment penalty)")
    _setup_axes(
        ax,
        title="Top 8 Feature Gap Contexts",
        subtitle="Product × Context bucket — weighted so gaps raised in angry "
                 "calls count more than gaps raised in QBRs.",
    )
    return _save(fig, output_dir, "06_feature_gaps_pain_weighted.png")


# ---------------------------------------------------------------------------
# Chart 7: Detect incident timeline (Gantt-style)
# ---------------------------------------------------------------------------

def chart_detect_timeline(timeline: pd.DataFrame, output_dir: Path) -> Path:
    if timeline.empty:
        return None

    tl = timeline.copy()
    tl["start_time"] = pd.to_datetime(tl["start_time"])
    tl = tl.sort_values("start_time").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(11, 7))

    # Color by archetype
    archetypes = tl["archetype"].unique().tolist()
    cmap = plt.colormaps.get_cmap("tab10")
    arch_colors = {a: cmap(i % 10) for i, a in enumerate(archetypes)}

    for i, row in tl.iterrows():
        color = arch_colors[row["archetype"]]
        ax.scatter(row["start_time"], i,
                   s=150 + row["impact_score"] * 600,
                   c=[color], alpha=0.75, edgecolors="white", linewidth=1,
                   zorder=3)
        label = row["title"]
        if len(label) > 65:
            label = label[:62] + "…"
        ax.text(
            row["start_time"], i,
            f"  {label}",
            va="center", fontsize=8, color="black",
        )

    ax.set_yticks([])
    ax.set_ylim(-1, len(tl))
    ax.invert_yaxis()
    # Extend x-axis right edge so labels don't get clipped
    x_min = tl["start_time"].min()
    x_max = tl["start_time"].max()
    x_range = (x_max - x_min)
    ax.set_xlim(x_min - x_range * 0.02, x_max + x_range * 0.55)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=0, fontsize=9)

    # Legend — placed outside the plot at the top to avoid colliding with data
    from matplotlib.patches import Patch
    handles = [Patch(color=arch_colors[a], label=a) for a in archetypes]
    ax.legend(handles=handles, loc="upper left",
              bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.tick_params(axis="y", which="both", length=0)

    ax.set_title("Bubble size = impact score. The cluster compresses one incident "
                 "into 6+ weeks of recovery work.",
                 fontsize=10, color=GREY, loc="left", pad=2)
    ax.text(0.0, 1.04, "Detect incident timeline — 16 calls across 7 customers",
            transform=ax.transAxes, fontsize=14, fontweight="bold")

    return _save(fig, output_dir, "07_detect_incident_timeline.png")


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------

def build_all(refined_df: pd.DataFrame,
              customer_health_scorecard: pd.DataFrame,
              feature_gaps_pain: pd.DataFrame,
              detect_timeline: pd.DataFrame,
              output_dir: str | Path = "outputs/charts") -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    paths.append(chart_sentiment_by_call_type(refined_df, output_dir))
    paths.append(chart_sentiment_by_category(refined_df, output_dir))
    paths.append(chart_sentiment_over_time(refined_df, output_dir))
    paths.append(chart_category_x_product(refined_df, output_dir))
    paths.append(chart_customer_health(customer_health_scorecard, output_dir))
    p = chart_feature_gaps(feature_gaps_pain, output_dir)
    if p: paths.append(p)
    p = chart_detect_timeline(detect_timeline, output_dir)
    if p: paths.append(p)

    return paths


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from pipeline import run

    results = run("full_data", "outputs", use_llm=False)
    paths = build_all(
        results["refined_df"],
        results["customer_health"]["scorecard"],
        results["feature_gaps"]["pain_weighted"],
        results["detect_crisis"]["timeline"],
    )
    print("\nCharts written:")
    for p in paths:
        print(f"  {p}")
