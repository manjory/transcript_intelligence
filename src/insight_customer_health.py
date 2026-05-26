"""
insight_customer_health.py
--------------------------
Bonus Insight #1 — Customer Health Scorecard

Stakeholder: CSMs, Sales Leadership

The problem
-----------
CSMs hear "how is account X doing?" all day and answer from memory + their
last 1-2 touchpoints. The corpus contains 3 months of calls across ~30
customers — that's a much richer evidence base than any one CSM holds in
their head. We aggregate per-account and produce a ranked health score so
CSMs know where to focus.

What we compute per customer (external_account)
-----------------------------------------------
  n_calls                 — volume of touchpoints (engagement signal)
  mean_sentiment          — average sentiment across all calls
  min_sentiment           — worst call (often more diagnostic than mean)
  trend_sentiment         — slope of sentiment over time (linear regression
                            on time-ordered sentiment scores)
  outage_call_count       — number of outage/incident calls (frustration driver)
  billing_call_count      — number of billing calls (often coincide with churn)
  concern_moment_count    — total concern key-moments across all calls
  feature_gap_count       — total feature gaps raised (engagement vs gap)
  last_call_date          — recency
  composite health_score  — 0 (worst) to 100 (best), see _compute_health_score
  status                  — categorical: At Risk / Watch / Healthy / Thriving

Status thresholds intentionally tuned to give a balanced split on THIS corpus,
not picked arbitrarily. Production version would calibrate against churn data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _slope(values: list[float]) -> float:
    """Linear-regression slope. Returns 0 if <2 points."""
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values), dtype=float)
    y = np.asarray(values, dtype=float)
    # Cheap closed-form slope
    x_mean = x.mean()
    y_mean = y.mean()
    denom = np.sum((x - x_mean) ** 2)
    if denom == 0:
        return 0.0
    return float(np.sum((x - x_mean) * (y - y_mean)) / denom)


def _compute_health_score(row: pd.Series) -> float:
    """Composite 0-100 health score. Higher = healthier.

    Weights chosen to balance:
      - Sentiment level (50%)   — the most direct happiness signal
      - Sentiment trend (15%)   — direction matters
      - Issue density (25%)     — outage + billing calls per total touchpoints
      - Engagement (10%)        — too few calls is also a risk signal

    Each component is normalized to 0-1 before weighting.
    """
    # Component 1: sentiment level (clamp 1-5 → 0-1)
    sent_level = max(0.0, min(1.0, (row["mean_sentiment"] - 1.0) / 4.0))

    # Component 2: sentiment trend (-0.5..+0.5 typical → 0..1 with 0 neutral)
    trend_norm = 0.5 + max(-0.5, min(0.5, row["trend_sentiment"])) / 1.0
    trend_norm = max(0.0, min(1.0, trend_norm))

    # Component 3: issue density. Higher density = worse health.
    issue_calls = row["outage_call_count"] + row["billing_call_count"]
    density = issue_calls / max(1, row["n_calls"])
    issue_health = 1.0 - min(1.0, density)  # invert so high = good

    # Component 4: engagement. 1 call = under-engaged; 3+ = engaged.
    # Mild penalty for very low engagement.
    engagement = min(1.0, row["n_calls"] / 3.0)

    score = (
        0.50 * sent_level
        + 0.15 * trend_norm
        + 0.25 * issue_health
        + 0.10 * engagement
    )
    return round(score * 100, 1)


def _bucket_status(score: float) -> str:
    if score < 40:
        return "At Risk"
    if score < 55:
        return "Watch"
    if score < 75:
        return "Healthy"
    return "Thriving"


def build(df: pd.DataFrame) -> dict:
    """Compute the per-customer scorecard. Returns a dict with:
        scorecard     — full per-customer table sorted by health_score asc
        at_risk       — accounts with status="At Risk"
        case_studies  — top-3 most at-risk with their underlying calls
    """
    # Customer = external_account. Internal calls don't have one.
    cust = df[df["external_account"].notna()].copy()
    if cust.empty:
        return {"scorecard": pd.DataFrame(), "at_risk": pd.DataFrame(),
                "case_studies": {}}

    # Sort by call time per customer for trend computation
    cust = cust.sort_values(["external_account", "start_time"])

    rows: list[dict] = []
    for account, group in cust.groupby("external_account"):
        sentiments = group["sentiment_score"].dropna().tolist()
        rows.append({
            "external_account": account,
            "n_calls": len(group),
            "mean_sentiment": round(group["sentiment_score"].mean(), 2),
            "min_sentiment": round(group["sentiment_score"].min(), 2),
            "max_sentiment": round(group["sentiment_score"].max(), 2),
            "trend_sentiment": round(_slope(sentiments), 3),
            "outage_call_count": int(
                (group["trigger_category"] == "Service outage / incident").sum()
            ),
            "billing_call_count": int(
                (group["trigger_category"] == "Billing & contract").sum()
            ),
            "security_call_count": int(
                (group["trigger_category"] == "Security & compliance").sum()
            ),
            "concern_moment_count": int(group["concern_count"].sum()),
            "feature_gap_count": int(group["feature_gap_count"].sum()),
            "last_call_date": group["start_time"].max(),
            "first_call_date": group["start_time"].min(),
            "primary_call_type": group["call_type"].mode().iloc[0]
                if not group["call_type"].mode().empty else None,
        })

    scorecard = pd.DataFrame(rows)
    scorecard["health_score"] = scorecard.apply(_compute_health_score, axis=1)
    scorecard["status"] = scorecard["health_score"].apply(_bucket_status)
    scorecard = scorecard.sort_values("health_score").reset_index(drop=True)

    at_risk = scorecard[scorecard["status"] == "At Risk"].copy()

    # Case studies: top 3 most at-risk, with their underlying call detail
    case_studies: dict[str, pd.DataFrame] = {}
    for account in at_risk["external_account"].head(3):
        detail = cust[cust["external_account"] == account][[
            "start_time", "title", "trigger_category", "affected_product",
            "sentiment_score", "concern_count", "feature_gap_count",
            "impact_score", "summary_text",
        ]].sort_values("start_time")
        case_studies[account] = detail

    return {
        "scorecard": scorecard,
        "at_risk": at_risk,
        "case_studies": case_studies,
    }


def summarize(result: dict) -> str:
    """Human-readable summary for the demo / notebook output."""
    sc = result["scorecard"]
    if sc.empty:
        return "No customers found (no external accounts in corpus)."

    lines = [
        f"Total customers: {len(sc)}",
        "",
        "Status distribution:",
        *(f"  {status:10s}  {count}"
          for status, count in sc["status"].value_counts().items()),
        "",
        "=" * 80,
        "AT-RISK ACCOUNTS",
        "=" * 80,
    ]

    at_risk = result["at_risk"]
    if at_risk.empty:
        lines.append("(none)")
    else:
        cols = ["external_account", "health_score", "n_calls",
                "mean_sentiment", "trend_sentiment", "outage_call_count",
                "billing_call_count", "concern_moment_count"]
        lines.append(at_risk[cols].to_string(index=False))

    lines.extend(["", "=" * 80,
                  "CASE STUDIES — top 3 at-risk accounts",
                  "=" * 80])
    for account, calls in result["case_studies"].items():
        lines.append(f"\n--- {account} ({len(calls)} calls) ---")
        for _, c in calls.iterrows():
            date_str = c["start_time"].strftime("%Y-%m-%d") \
                if pd.notna(c["start_time"]) else "?"
            lines.append(
                f"  [{date_str}] {c['title']}"
            )
            lines.append(
                f"    sent={c['sentiment_score']:.1f}  "
                f"impact={c['impact_score']:.2f}  "
                f"category={c['trigger_category']}  "
                f"product={c['affected_product']}"
            )
            summary = (c["summary_text"] or "")[:160]
            lines.append(f"    → {summary}...")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from loader import load_dataset
    from enrich import enrich
    from llm_enrich import refine_triggers

    df, _ = load_dataset(sys.argv[1] if len(sys.argv) > 1 else "data")
    e = enrich(df)
    r = refine_triggers(e)
    result = build(r)

    # Persist
    from pathlib import Path
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    result["scorecard"].to_csv(out / "insight_customer_health.csv", index=False)

    print(summarize(result))
