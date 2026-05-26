"""
insight_detect_crisis.py
------------------------
Bonus Insight #3 — Detect Crisis Deep-Dive

Stakeholder: Engineering Leadership, Product Leadership, CTO/CPO

The problem
-----------
Across the 100-call corpus, the data reveals a concentrated incident pattern:
of the 24 calls in the "Service outage / incident" category, 16 are about
the Detect product (67%). Detect is also the #1 product by pain-weighted
feature gaps. Engineering and Product leadership don't get this view today —
each individual outage is handled by a different person, and the cross-incident
pattern only emerges when you aggregate.

This module assembles a corpus-wide incident dossier.

What we produce
---------------
  1. Detect-incident timeline       — every Detect outage call, chronological
  2. Affected accounts list         — which customers, how many times each
  3. Incident archetypes            — group by title pattern (dashboard /
                                      alerts not firing / data gaps / etc.)
  4. Cumulative customer impact     — sentiment, action items, handoffs
  5. Action items extracted         — what remediations are in flight
  6. Sentiment recovery analysis    — did customers stay angry or recover?

We deliberately scope this to the Detect product because the data shows a
concentrated story there. The same pipeline would run on any product.
"""

from __future__ import annotations

import re

import pandas as pd


# Incident archetype patterns — match on title to group similar incident types.
# Order matters; first match wins.
ARCHETYPE_RULES = [
    (re.compile(r"\bdashboard\b", re.IGNORECASE),       "Dashboard outage"),
    (re.compile(r"\balerts?\s*not\s*firing\b|missing\s*alerts?",
                re.IGNORECASE),                          "Alerts not firing"),
    (re.compile(r"\bdata\s*gap", re.IGNORECASE),        "Data gaps"),
    (re.compile(r"\bcompliance\b", re.IGNORECASE),      "Compliance impact"),
    (re.compile(r"\bvisibility\b|\bthreat\s*visibility\b", re.IGNORECASE),
                                                         "Threat visibility loss"),
    (re.compile(r"\bpipeline\s*(failure|down)\b", re.IGNORECASE),
                                                         "Pipeline failure"),
    (re.compile(r"\bpost[- ]?incident|RCA|post[- ]?mortem", re.IGNORECASE),
                                                         "Post-incident review"),
    (re.compile(r"\bescalat", re.IGNORECASE),           "Escalation bridge"),
    (re.compile(r"\boutage\b|\bdown\b", re.IGNORECASE), "Generic outage"),
]


def _classify_archetype(title: str) -> str:
    for pat, name in ARCHETYPE_RULES:
        if pat.search(title or ""):
            return name
    return "Other"


def build(df: pd.DataFrame, product: str = "Detect") -> dict:
    """Assemble a deep-dive on a specific product's incident history.

    Default product is "Detect" since that's where the corpus signal lives,
    but the same function would work on Protect, Identity, etc.
    """
    # Scope to incident calls touching this product
    mask = (
        (df["trigger_category"] == "Service outage / incident") &
        ((df["affected_product"] == product) |
         df["title"].fillna("").str.contains(product, case=False, na=False))
    )
    incidents = df[mask].copy()

    if incidents.empty:
        return {"product": product, "incidents": incidents}

    incidents = incidents.sort_values("start_time")
    incidents["archetype"] = incidents["title"].apply(_classify_archetype)

    # Timeline table — chronological list, deck-ready
    timeline_cols = [
        "start_time", "title", "archetype", "call_type",
        "external_account", "sentiment_score", "impact_score",
        "feature_gap_count", "action_item_count",
    ]
    timeline = incidents[timeline_cols].copy()
    timeline["start_time"] = pd.to_datetime(timeline["start_time"]).dt.strftime("%Y-%m-%d")

    # Archetype rollup
    by_archetype = (
        incidents.groupby("archetype")
            .agg(count=("meeting_id", "size"),
                 customers=("external_account",
                            lambda s: s.dropna().nunique()),
                 mean_sentiment=("sentiment_score", "mean"),
                 mean_impact=("impact_score", "mean"),
                 total_feature_gaps=("feature_gap_count", "sum"))
            .reset_index()
            .sort_values("count", ascending=False)
    )
    by_archetype["mean_sentiment"] = by_archetype["mean_sentiment"].round(2)
    by_archetype["mean_impact"] = by_archetype["mean_impact"].round(2)

    # Affected accounts
    affected_accounts = (
        incidents[incidents["external_account"].notna()]
            .groupby("external_account")
            .agg(incident_count=("meeting_id", "size"),
                 min_sentiment=("sentiment_score", "min"),
                 latest_incident=("start_time", "max"),
                 archetypes=("archetype",
                             lambda s: ", ".join(sorted(set(s)))))
            .reset_index()
            .sort_values("incident_count", ascending=False)
    )

    # Action items pulled from these incidents
    action_rows: list[dict] = []
    for _, call in incidents.iterrows():
        for item in (call.get("action_items") or []):
            action_rows.append({
                "meeting_id": call["meeting_id"],
                "date": pd.to_datetime(call["start_time"]).strftime("%Y-%m-%d") \
                    if pd.notna(call["start_time"]) else None,
                "archetype": call["archetype"],
                "external_account": call.get("external_account"),
                "action_item": item,
            })
    action_items = pd.DataFrame(action_rows)

    # Sentiment recovery: for customers with multiple incident calls, did
    # the second/third call's sentiment improve?
    recovery_rows: list[dict] = []
    for acct, group in incidents[incidents["external_account"].notna()] \
            .groupby("external_account"):
        if len(group) < 2:
            continue
        ordered = group.sort_values("start_time")
        first_sent = ordered["sentiment_score"].iloc[0]
        last_sent = ordered["sentiment_score"].iloc[-1]
        recovery_rows.append({
            "external_account": acct,
            "incidents": len(group),
            "first_sentiment": first_sent,
            "last_sentiment": last_sent,
            "delta": round(last_sent - first_sent, 2),
            "recovered": last_sent > first_sent,
        })
    recovery = pd.DataFrame(recovery_rows).sort_values("delta") \
        if recovery_rows else pd.DataFrame()

    # Aggregate stats for headline numbers
    headline = {
        "product": product,
        "incident_count": int(len(incidents)),
        "pct_of_all_incidents": round(
            len(incidents) / max(1,
                (df["trigger_category"] == "Service outage / incident").sum()
            ) * 100, 1),
        "unique_customers_affected": int(
            incidents["external_account"].dropna().nunique()),
        "mean_sentiment": round(incidents["sentiment_score"].mean(), 2),
        "mean_impact": round(incidents["impact_score"].mean(), 2),
        "total_feature_gaps_raised": int(incidents["feature_gap_count"].sum()),
        "total_action_items_generated": int(incidents["action_item_count"].sum()),
        "date_range": (
            pd.to_datetime(incidents["start_time"]).min().strftime("%Y-%m-%d"),
            pd.to_datetime(incidents["start_time"]).max().strftime("%Y-%m-%d"),
        ),
    }

    return {
        "product": product,
        "headline": headline,
        "incidents": incidents,
        "timeline": timeline,
        "by_archetype": by_archetype,
        "affected_accounts": affected_accounts,
        "action_items": action_items,
        "recovery": recovery,
    }


def summarize(result: dict) -> str:
    if result.get("incidents") is None or result["incidents"].empty:
        return f"No incidents found for product: {result.get('product')}"

    h = result["headline"]
    lines = [
        f"PRODUCT: {h['product']}",
        f"Date range: {h['date_range'][0]} → {h['date_range'][1]}",
        "",
        f"Incidents:                {h['incident_count']} "
        f"({h['pct_of_all_incidents']}% of all outage calls in corpus)",
        f"Unique customers hit:     {h['unique_customers_affected']}",
        f"Mean call sentiment:      {h['mean_sentiment']} / 5",
        f"Mean impact score:        {h['mean_impact']}",
        f"Feature gaps raised:      {h['total_feature_gaps_raised']}",
        f"Action items generated:   {h['total_action_items_generated']}",
        "",
        "=" * 80,
        "INCIDENT TIMELINE",
        "=" * 80,
        result["timeline"].to_string(index=False),
        "",
        "=" * 80,
        "ARCHETYPE BREAKDOWN",
        "=" * 80,
        result["by_archetype"].to_string(index=False),
        "",
        "=" * 80,
        "AFFECTED CUSTOMERS",
        "=" * 80,
        result["affected_accounts"].to_string(index=False),
    ]

    if not result["recovery"].empty:
        lines.extend([
            "",
            "=" * 80,
            "CUSTOMER SENTIMENT RECOVERY (multi-incident accounts)",
            "=" * 80,
            result["recovery"].to_string(index=False),
        ])

    if not result["action_items"].empty:
        lines.extend([
            "",
            "=" * 80,
            f"ACTION ITEMS IN FLIGHT ({len(result['action_items'])} total)",
            "=" * 80,
            "(showing first 10)",
            result["action_items"].head(10).to_string(index=False),
        ])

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

    result = build(r, product="Detect")

    from pathlib import Path
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    result["timeline"].to_csv(out / "insight_detect_timeline.csv", index=False)
    result["by_archetype"].to_csv(
        out / "insight_detect_by_archetype.csv", index=False)
    result["affected_accounts"].to_csv(
        out / "insight_detect_affected_accounts.csv", index=False)
    if not result["recovery"].empty:
        result["recovery"].to_csv(
            out / "insight_detect_recovery.csv", index=False)
    if not result["action_items"].empty:
        result["action_items"].to_csv(
            out / "insight_detect_action_items.csv", index=False)

    print(summarize(result))
