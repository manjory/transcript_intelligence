"""
pipeline.py
-----------
End-to-end orchestrator. Runs the full Transcript Intelligence pipeline:

    raw folders → load → enrich → refine triggers → Task 1 categorize
                                                  → Task 2 sentiment
                                                  → Bonus 1 customer health
                                                  → Bonus 2 feature gaps
                                                  → Bonus 3 Detect crisis

Run from the project root:
    python src/pipeline.py [dataset_path] [output_dir]

Defaults:
    dataset_path = ./full_data
    output_dir   = ./outputs

The pipeline is stage-based — each stage logs what it produced. Total runtime
on 100 calls with the mock classifier is well under 5 seconds. With the real
LLM classifier and 100 calls it's ~1 minute (and free re-runs from the cache).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# Make sibling modules importable when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parent))

from loader import load_dataset
from enrich import enrich
from llm_enrich import refine_triggers
import categorize
import sentiment
import insight_customer_health
import insight_feature_gaps
import insight_detect_crisis

logger = logging.getLogger("pipeline")


def _stage_banner(name: str) -> None:
    print(f"\n{'─' * 78}\n▶ {name}\n{'─' * 78}")


def run(dataset_path: str = "full_data",
        output_dir: str = "outputs",
        use_llm: bool | None = None) -> dict:
    """Run the full pipeline. Returns a dict of all intermediate results
    so a notebook or test can introspect any stage."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    results: dict = {}

    # --- Stage 1: Load ---
    _stage_banner("Stage 1 — Load")
    df, load_report = load_dataset(dataset_path)
    print(load_report.summary())
    results["raw_df"] = df

    if df.empty:
        print("\nNo data loaded. Aborting.")
        return results

    # --- Stage 2: Enrich (rule-based derived columns) ---
    _stage_banner("Stage 2 — Enrich")
    enriched = enrich(df)
    print(f"Added {len(enriched.columns) - len(df.columns)} derived columns")
    results["enriched_df"] = enriched

    # --- Stage 3: Refine triggers (LLM or mock) ---
    _stage_banner("Stage 3 — Refine triggers")
    refined = refine_triggers(
        enriched,
        cache_path=output_dir / "trigger_cache.json",
        use_llm=use_llm,
    )
    results["refined_df"] = refined

    # --- Stage 4: Task 1 — Categorize ---
    _stage_banner("Stage 4 — Task 1: Categorize")
    cat_report = categorize.build_report(refined, output_dir=output_dir)
    print("Category counts:")
    print(cat_report["category_counts"].to_string(index=False))
    results["categorize"] = cat_report

    # --- Stage 5: Task 2 — Sentiment ---
    _stage_banner("Stage 5 — Task 2: Sentiment")
    sent_result = sentiment.build(refined)
    # Persist core sentiment tables
    sent_result["by_call_type"].to_csv(output_dir / "task2_sentiment_by_call_type.csv")
    sent_result["by_trigger_category"].to_csv(
        output_dir / "task2_sentiment_by_category.csv")
    sent_result["by_product"].to_csv(output_dir / "task2_sentiment_by_product.csv")
    sent_result["over_time_weekly"].to_csv(
        output_dir / "task2_sentiment_over_time.csv")
    sent_result["sentiment_vs_impact"].to_csv(
        output_dir / "task2_sentiment_vs_impact.csv")
    sent_result["call_type_x_category_mean"].to_csv(
        output_dir / "task2_sentiment_call_type_x_category.csv")
    (output_dir / "task2_findings.txt").write_text(
        "TASK 2 — FINDINGS\n" + "=" * 80 + "\n\n" +
        "\n\n".join(sent_result["findings"])
    )
    print("Findings:")
    for f in sent_result["findings"]:
        print(f"  • {f[:120]}...")
    results["sentiment"] = sent_result

    # --- Stage 6: Bonus #1 — Customer Health ---
    _stage_banner("Stage 6 — Bonus 1: Customer Health Scorecard")
    ch = insight_customer_health.build(refined)
    ch["scorecard"].to_csv(output_dir / "insight_customer_health.csv", index=False)
    print(f"Customers: {len(ch['scorecard'])}, At Risk: {len(ch['at_risk'])}")
    results["customer_health"] = ch

    # --- Stage 7: Bonus #2 — Feature Gaps ---
    _stage_banner("Stage 7 — Bonus 2: Feature Gap Backlog")
    fg = insight_feature_gaps.build(refined)
    fg["raw_gaps"].to_csv(output_dir / "insight_feature_gaps_raw.csv", index=False)
    fg["by_product_context"].to_csv(
        output_dir / "insight_feature_gaps_by_context.csv", index=False)
    fg["pain_weighted"].to_csv(
        output_dir / "insight_feature_gaps_pain_weighted.csv", index=False)
    fg["by_customer"].to_csv(
        output_dir / "insight_feature_gaps_by_customer.csv", index=False)
    print(f"Total gaps: {len(fg['raw_gaps'])}, "
          f"Customers raising gaps: {fg['raw_gaps']['external_account'].dropna().nunique()}")
    results["feature_gaps"] = fg

    # --- Stage 8: Bonus #3 — Detect Crisis ---
    _stage_banner("Stage 8 — Bonus 3: Detect Crisis Deep-Dive")
    dc = insight_detect_crisis.build(refined, product="Detect")
    if not dc["incidents"].empty:
        dc["timeline"].to_csv(output_dir / "insight_detect_timeline.csv", index=False)
        dc["by_archetype"].to_csv(
            output_dir / "insight_detect_by_archetype.csv", index=False)
        dc["affected_accounts"].to_csv(
            output_dir / "insight_detect_affected_accounts.csv", index=False)
        if not dc["recovery"].empty:
            dc["recovery"].to_csv(
                output_dir / "insight_detect_recovery.csv", index=False)
        if not dc["action_items"].empty:
            dc["action_items"].to_csv(
                output_dir / "insight_detect_action_items.csv", index=False)
        h = dc["headline"]
        print(f"Detect incidents: {h['incident_count']} "
              f"({h['pct_of_all_incidents']}% of all outages), "
              f"customers hit: {h['unique_customers_affected']}, "
              f"mean sentiment: {h['mean_sentiment']}")
    else:
        print("No Detect incidents found.")
    results["detect_crisis"] = dc

    # --- Done ---
    t1 = time.perf_counter()
    _stage_banner(f"Done in {t1 - t0:.1f}s — outputs in {output_dir}/")
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Transcript Intelligence pipeline")
    parser.add_argument("dataset", nargs="?", default="full_data",
                        help="Path to dataset root (folder of meeting folders)")
    parser.add_argument("output", nargs="?", default="outputs",
                        help="Output directory")
    parser.add_argument("--llm", action="store_true",
                        help="Force LLM classifier (requires ANTHROPIC_API_KEY)")
    parser.add_argument("--mock", action="store_true",
                        help="Force mock classifier (no API calls)")
    args = parser.parse_args()

    use_llm = None
    if args.llm:
        use_llm = True
    elif args.mock:
        use_llm = False

    run(args.dataset, args.output, use_llm=use_llm)
