"""
categorize.py
-------------
Task 1: Build a pipeline that processes the transcripts and categorizes them
by topic or theme.

What this module does
---------------------
- Consumes the enriched DataFrame (with trigger_category, affected_product,
  call_type, owning_team already derived).
- Produces the *deliverables* for Task 1:
    1. Category counts table
    2. 2-3 example calls per category (with titles, sentiment, key moments)
    3. A category × call_type crosstab (who originates each category)
    4. A category × affected_product crosstab (the "Detect is in trouble" view)
    5. A methodology rationale (written explanation of approach choice)

This module does no new classification — that work is split across:
  - enrich.py (rule-based: call_type, owning_team, simple trigger)
  - llm_enrich.py (LLM/mock refinement: trigger_category, affected_product)

Keeping classification separate from reporting means we can swap the
classification implementation later without touching the deliverable shape.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


# ---------------------------------------------------------------------------
# Methodology writeup — used by the notebook + deck
# ---------------------------------------------------------------------------
# We keep this as a constant string so we (a) version-control the rationale
# alongside the code and (b) reference identical text from notebook, deck, and
# README without copy-paste drift.

METHODOLOGY = """\
CATEGORIZATION METHODOLOGY
==========================

Approach: Hybrid (rule-based foundation + LLM refinement)

WHY HYBRID (and not LLM-only or clustering-only):

1. The dataset already contains rich pre-processed signals.
   Every call has a summary.json with topic tags, action items, sentiment,
   and labeled key-moments (concern / technical_issue / feature_gap /
   positive_pivot). Re-deriving these from raw transcripts would be wasted
   effort. Our job is to ADD CROSS-CORPUS STRUCTURE, not redo per-call NLP.

2. Pure unsupervised clustering would underperform here.
   - N=100 is small for clustering — clusters are unstable.
   - The natural categories (billing vs outage vs onboarding) are operational
     business categories, not latent topics that emerge from text. Forcing
     them out via k-means + embeddings would produce harder-to-defend buckets
     and rediscover what we can extract directly from titles + summaries.
   - Cluster names would need post-hoc labeling anyway — usually by an LLM.

3. Pure LLM-only labeling has two problems.
   - Without a canonical taxonomy, the LLM invents inconsistent labels across
     calls ("billing issue" vs "invoice dispute" vs "overage").
   - Every per-call classification is opaque to the panel — "why is this call
     labeled X?" requires reading a prompt and a response.

4. Hybrid is defensible and matches the data shape.
   - We define a fixed taxonomy of 10 categories chosen by inspecting the
     corpus, so charts have stable groupings.
   - A title-pattern rule layer handles the ~70% of calls whose titles follow
     strong conventions ("URGENT:", "Support Case #N - X", "Weekly X Sync").
   - An LLM pass refines the ambiguous 30% AND extracts secondary fields
     (trigger_specific, affected_product) where free-text understanding helps.
   - Every classification has a confidence level we can filter on.

TAXONOMY
========
Ten categories chosen to map cleanly to stakeholder workflows:

  Service outage / incident     — Something is broken. Owner: Support/Eng.
  Bug / defect                  — Specific defect, not a full outage. Owner: Eng.
  Performance & scaling         — Degraded but up. Owner: Eng.
  Billing & contract            — Invoices, overages, renewals. Owner: Finance/CSM.
  Onboarding & implementation   — New customer setup, migration. Owner: Eng/CSM.
  Security & compliance         — Audits, breaches, attestations. Owner: Security/CSM.
  Feature request & roadmap     — Explicit asks, roadmap reviews. Owner: Product.
  Account health & adoption     — QBRs, check-ins, expansion talks. Owner: CSM.
  Internal planning             — Eng syncs, retros, design reviews. Owner: Eng/Leadership.
  Other                         — Explicit escape hatch (kept small).

SECONDARY DIMENSIONS
====================
Each call is also tagged with:
  - affected_product   ∈ {Detect, Protect, Identity, Comply, Platform, N/A}
  - call_type          ∈ {support, external, internal}
  - owning_team        ∈ {Support, CSM, Engineering, Product, Security, Sales}
  - confidence         ∈ {low, medium, high}

These let stakeholders slice the corpus along orthogonal axes:
  "Show me all Account health calls about Detect with low sentiment"
  → groupby(['trigger_category','affected_product']).filter(sentiment_score<3)

KNOWN LIMITATIONS
=================
- Sub-categories within "Service outage" are not separated (e.g., dashboard
  outage vs alerts-not-firing vs data gaps). This would be a clustering pass
  on the summary text, out of scope for v1.
- Confidence scores from the mock classifier are heuristic, not calibrated.
- The mock classifier can mislabel calls whose titles don't match our rules.
  The LLM pass is the recommended production path.
"""


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def category_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Counts and shares per category, sorted by count."""
    out = (
        df["trigger_category"]
        .value_counts()
        .rename_axis("trigger_category")
        .reset_index(name="count")
    )
    out["share_pct"] = (out["count"] / out["count"].sum() * 100).round(1)
    return out


def category_x_call_type(df: pd.DataFrame) -> pd.DataFrame:
    """Crosstab: which call types contribute to which categories."""
    ct = pd.crosstab(df["trigger_category"], df["call_type"], margins=True,
                     margins_name="Total")
    return ct.sort_values("Total", ascending=False)


def category_x_product(df: pd.DataFrame) -> pd.DataFrame:
    """Crosstab: which products dominate each category. This is the 'Detect
    is in trouble' view — outage calls broken out by product surface a
    concentrated risk."""
    ct = pd.crosstab(df["trigger_category"], df["affected_product"],
                     margins=True, margins_name="Total")
    return ct.sort_values("Total", ascending=False)


def examples_per_category(
    df: pd.DataFrame, n_per_category: int = 3
) -> dict[str, list[dict[str, Any]]]:
    """For each category, return up to N example calls with the most useful
    fields for hand-inspection and deck callouts.

    Selection rule per category:
      - For categories with sentiment variance, return one high-sentiment, one
        low-sentiment, one median (gives the panel a sense of the range).
      - For small categories (<3 calls), return whatever exists.
    """
    cols = [
        "meeting_id", "title", "call_type", "owning_team",
        "external_account", "affected_product", "trigger_specific",
        "sentiment_score", "impact_score",
        "feature_gap_count", "concern_count",
        "summary_text",
    ]
    examples: dict[str, list[dict[str, Any]]] = {}

    for cat in sorted(df["trigger_category"].unique()):
        sub = df[df["trigger_category"] == cat][cols].copy()
        if len(sub) <= n_per_category:
            picks = sub
        else:
            # Stratified pick: highest sentiment, lowest sentiment, median
            sorted_by_sent = sub.sort_values("sentiment_score")
            low = sorted_by_sent.iloc[[0]]
            high = sorted_by_sent.iloc[[-1]]
            mid_idx = len(sorted_by_sent) // 2
            mid = sorted_by_sent.iloc[[mid_idx]]
            picks = pd.concat([low, mid, high]).drop_duplicates("meeting_id")

        # Truncate summaries for readability
        rows = picks.to_dict(orient="records")
        for r in rows:
            s = r.get("summary_text") or ""
            r["summary_text"] = (s[:200] + "…") if len(s) > 200 else s
        examples[cat] = rows

    return examples


def format_examples_text(examples: dict[str, list[dict[str, Any]]]) -> str:
    """Render the example dict as a human-readable text block — used for
    the demo and the deck appendix."""
    lines: list[str] = []
    for cat, rows in examples.items():
        lines.append(f"\n=== {cat} ({len(rows)} examples) ===")
        for r in rows:
            lines.append(
                f"  • [{r['call_type']:8s}] {r['title']}"
            )
            lines.append(
                f"      product={r['affected_product']:<8s} "
                f"sentiment={r['sentiment_score']:.1f}  "
                f"impact={r['impact_score']:.2f}  "
                f"feat_gaps={r['feature_gap_count']}  "
                f"concerns={r['concern_count']}"
            )
            lines.append(f"      → {r['summary_text']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Final deliverable: one consolidated report
# ---------------------------------------------------------------------------

def build_report(df: pd.DataFrame, output_dir: str | Path = "outputs") -> dict:
    """Produce the full Task 1 deliverable as files + return a summary dict.

    Writes:
      outputs/task1_methodology.txt    — written explanation
      outputs/task1_category_counts.csv
      outputs/task1_category_x_call_type.csv
      outputs/task1_category_x_product.csv
      outputs/task1_examples.txt       — formatted example block
      outputs/enriched_corpus.csv      — full enriched table (without big
                                          nested cols, for Excel pivoting)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    counts = category_counts(df)
    ct_call = category_x_call_type(df)
    ct_prod = category_x_product(df)
    ex = examples_per_category(df)

    (output_dir / "task1_methodology.txt").write_text(METHODOLOGY)
    counts.to_csv(output_dir / "task1_category_counts.csv", index=False)
    ct_call.to_csv(output_dir / "task1_category_x_call_type.csv")
    ct_prod.to_csv(output_dir / "task1_category_x_product.csv")
    (output_dir / "task1_examples.txt").write_text(format_examples_text(ex))

    # Export flat columns to CSV for downstream Excel work. We drop the nested
    # columns (lists/dicts) since they don't round-trip cleanly to CSV.
    nested_cols = [
        "all_emails", "invitees", "action_items", "summary_topics",
        "key_moments", "transcript_sentences", "speaker_turns",
        "speaker_meta", "events",
    ]
    flat = df.drop(columns=[c for c in nested_cols if c in df.columns])
    flat.to_csv(output_dir / "enriched_corpus.csv", index=False)

    return {
        "category_counts": counts,
        "category_x_call_type": ct_call,
        "category_x_product": ct_prod,
        "examples": ex,
        "output_dir": str(output_dir),
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from loader import load_dataset
    from enrich import enrich
    from llm_enrich import refine_triggers

    dataset_root = sys.argv[1] if len(sys.argv) > 1 else "data"
    df, _ = load_dataset(dataset_root)
    e = enrich(df)
    r = refine_triggers(e)
    report = build_report(r)

    print(METHODOLOGY)
    print()
    print("=" * 60)
    print("CATEGORY COUNTS")
    print("=" * 60)
    print(report["category_counts"].to_string(index=False))
    print()
    print("=" * 60)
    print("CATEGORY × CALL TYPE")
    print("=" * 60)
    print(report["category_x_call_type"].to_string())
    print()
    print("=" * 60)
    print("CATEGORY × AFFECTED PRODUCT")
    print("=" * 60)
    print(report["category_x_product"].to_string())
    print()
    print("=" * 60)
    print("EXAMPLES (truncated)")
    print("=" * 60)
    # Show first 3 categories in detail
    truncated_ex = dict(list(report["examples"].items())[:3])
    print(format_examples_text(truncated_ex))
    print()
    print(f"Outputs written to: {report['output_dir']}")
