"""
insight_feature_gaps.py
-----------------------
Bonus Insight #2 — Product Feature Gap Backlog

Stakeholder: Product Managers, Engineering Leadership

The problem
-----------
49% of calls in our corpus contain at least one key-moment of type
`feature_gap` — moments where a customer explicitly asks for something
the product doesn't do. Today these are buried in individual summaries.
A PM has to read 100 call summaries to find them all and would still have
no way to rank by frequency or impact.

What we compute
---------------
For each feature gap occurrence, we extract:
  - product affected
  - trigger context (was the gap raised during an outage? a QBR? a billing
    call?) — this tells us how customers got there
  - customer (external_account) — multi-customer asks > single-customer
  - sentiment of the call — gaps raised in low-sentiment calls = pain
  - the gap text itself

Aggregations produced:
  1. Top gaps by *product × call context*  (clusters similar asks)
  2. Per-customer feature-gap leaderboard  (which customers are most vocal?)
  3. Pain-weighted ranking                  (gaps from frustrated customers
                                              get higher weight)
  4. The raw feature-gap table              (one row per gap, for drill-down)

NB on clustering: with N≈70 gap-moments, clustering is noisy and would
require sentence embeddings + manual cluster naming. We instead group by
(affected_product, trigger_category) which gives 90% of the value with
zero dependencies and complete defensibility. A production version would
add semantic clustering on the gap text itself.
"""

from __future__ import annotations

import pandas as pd


def _extract_gap_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Explode key_moments → one row per feature_gap occurrence."""
    rows: list[dict] = []
    for _, call in df.iterrows():
        moments = call.get("key_moments") or []
        for m in moments:
            if (m.get("type") or "").lower() != "feature_gap":
                continue
            rows.append({
                "meeting_id": call["meeting_id"],
                "title": call["title"],
                "external_account": call.get("external_account"),
                "call_type": call["call_type"],
                "trigger_category": call["trigger_category"],
                "affected_product": call["affected_product"],
                "sentiment_score": call.get("sentiment_score"),
                "impact_score": call.get("impact_score"),
                "gap_text": (m.get("text") or "").strip(),
                "gap_speaker": m.get("speaker"),
                "gap_time": m.get("time"),
            })
    return pd.DataFrame(rows)


def _pain_weight(sentiment: float) -> float:
    """A gap raised in an angry call is worth more than one raised in a
    cheerful QBR. Scale: sentiment 5 → weight 1.0, sentiment 1 → weight 3.0.
    Linear interpolation; clamped."""
    if pd.isna(sentiment):
        return 1.5  # neutral default
    s = max(1.0, min(5.0, sentiment))
    return 3.0 - (s - 1.0) * 0.5  # 5→1.0, 3→2.0, 1→3.0


def build(df: pd.DataFrame) -> dict:
    """Return the full set of feature-gap aggregations."""
    gaps = _extract_gap_rows(df)

    if gaps.empty:
        return {
            "raw_gaps": gaps,
            "by_product_context": pd.DataFrame(),
            "by_customer": pd.DataFrame(),
            "pain_weighted": pd.DataFrame(),
        }

    gaps["pain_weight"] = gaps["sentiment_score"].apply(_pain_weight)

    # ---- Aggregation 1: by product × trigger context ----
    # This answers "where are customers most often asking for things we
    # don't have?" — and tells you the context the ask came up in.
    by_product_context = (
        gaps.groupby(["affected_product", "trigger_category"], dropna=False)
            .agg(gap_count=("meeting_id", "size"),
                 customers=("external_account", lambda s: s.dropna().nunique()),
                 mean_sentiment=("sentiment_score", "mean"))
            .reset_index()
            .sort_values("gap_count", ascending=False)
    )
    by_product_context["mean_sentiment"] = by_product_context["mean_sentiment"].round(2)

    # ---- Aggregation 2: per-customer leaderboard ----
    # Customers who raise multiple gaps are signal — they're engaged enough
    # to articulate what's missing. CSMs should follow up.
    by_customer = (
        gaps[gaps["external_account"].notna()]
            .groupby("external_account")
            .agg(gap_count=("meeting_id", "size"),
                 distinct_calls=("meeting_id", "nunique"),
                 mean_sentiment=("sentiment_score", "mean"),
                 products=("affected_product",
                           lambda s: ", ".join(sorted(set(s.dropna())))))
            .reset_index()
            .sort_values("gap_count", ascending=False)
    )
    by_customer["mean_sentiment"] = by_customer["mean_sentiment"].round(2)

    # ---- Aggregation 3: pain-weighted ranking ----
    # Same as #1 but weighted by call sentiment. A gap raised in a 1.5-sentiment
    # outage call counts ~3x more than one raised in a happy QBR.
    pain_weighted = (
        gaps.groupby(["affected_product", "trigger_category"], dropna=False)
            .agg(gap_count=("meeting_id", "size"),
                 weighted_score=("pain_weight", "sum"),
                 customers=("external_account",
                            lambda s: s.dropna().nunique()))
            .reset_index()
            .sort_values("weighted_score", ascending=False)
    )
    pain_weighted["weighted_score"] = pain_weighted["weighted_score"].round(2)

    return {
        "raw_gaps": gaps,
        "by_product_context": by_product_context,
        "by_customer": by_customer,
        "pain_weighted": pain_weighted,
    }


def summarize(result: dict, n_examples: int = 5) -> str:
    gaps = result["raw_gaps"]
    if gaps.empty:
        return "No feature gaps found in corpus."

    lines: list[str] = [
        f"Total feature-gap moments: {len(gaps)}",
        f"Calls containing ≥1 gap: {gaps['meeting_id'].nunique()}",
        f"Distinct customers raising gaps: "
        f"{gaps['external_account'].dropna().nunique()}",
        "",
        "=" * 80,
        "TOP GAP CONTEXTS (Product × Trigger)",
        "=" * 80,
        result["by_product_context"].head(10).to_string(index=False),
        "",
        "=" * 80,
        "PAIN-WEIGHTED RANKING",
        "=" * 80,
        result["pain_weighted"].head(10).to_string(index=False),
        "",
        "=" * 80,
        "CUSTOMER LEADERBOARD (who raises most gaps)",
        "=" * 80,
        result["by_customer"].head(10).to_string(index=False),
        "",
        "=" * 80,
        f"EXAMPLE GAPS (top {n_examples} from highest-impact calls)",
        "=" * 80,
    ]

    top_calls = gaps.sort_values("impact_score", ascending=False).head(n_examples)
    for _, g in top_calls.iterrows():
        lines.append(
            f"\n  [{g['affected_product']:<8s} | "
            f"{g['trigger_category']:<28s}] "
            f"{g['external_account'] or '(internal)'}"
        )
        lines.append(f"    → {g['gap_text'][:180]}")
        lines.append(
            f"    (in call: {g['title'][:60]}, "
            f"sent={g['sentiment_score']:.1f}, "
            f"impact={g['impact_score']:.2f})"
        )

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

    from pathlib import Path
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    result["raw_gaps"].to_csv(out / "insight_feature_gaps_raw.csv", index=False)
    result["by_product_context"].to_csv(
        out / "insight_feature_gaps_by_context.csv", index=False)
    result["pain_weighted"].to_csv(
        out / "insight_feature_gaps_pain_weighted.csv", index=False)
    result["by_customer"].to_csv(
        out / "insight_feature_gaps_by_customer.csv", index=False)

    print(summarize(result))
