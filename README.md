# Transcript Intelligence

A pipeline that turns a corpus of call transcripts (support, sales, internal)
into ranked insights for product, engineering, and customer-success leaders.

Built as a take-home for Rubrik. The dataset is ~100 call recordings from a
fictional B2B SaaS company ("Aegis Cloud Security"); each call comes as a
folder of six JSON files (transcript, summary, speakers, etc.). The challenge
is not per-call NLP — that's already pre-computed in the `summary.json` —
but the **cross-corpus layer**: patterns, trends, and stakeholder-specific
findings that only emerge when you aggregate across all calls.

---

## The findings, in one screen

A 3-month corpus, 100 calls, ~30 customer accounts. The pipeline surfaces:

1. **Trigger category is a 2x stronger predictor of sentiment than call type.**
   Call type (support / external / internal) explains a ~1.0-point sentiment
   gap. Trigger category (outage / billing / compliance / etc.) explains ~1.9.
   *Implication: sentiment alerting should fire on `(category, sentiment)`
   pairs, not on call type.*

2. **One product is responsible for ~67% of all outage calls.**
   16 of 24 outage calls are about the *Detect* product, which also has the
   lowest sentiment of any product (2.68/5 vs corpus mean 3.42). A single
   incident on March 10 spawned 6+ weeks of recovery work across 7 customers.

3. **6 of 32 customers are at risk of churn.** The health scorecard combines
   sentiment level, sentiment trend over time, outage exposure, and billing
   issues into a single 0–100 score. Five of the six at-risk accounts had a
   Detect-outage call. Two are within 60 days of renewal.

4. **There is a 51-item ranked feature-gap backlog.** Across 49 calls,
   customers raised 51 distinct feature gaps — already tagged in the data as
   `key_moments` of type `feature_gap`. After pain-weighting (gaps raised in
   angry calls count more), the top context is *Platform × Billing*: 8 gaps
   from 6 customers asking for usage-alerting and threshold controls.

> *Headline:* **The March 10 Detect incident drove a 19% at-risk concentration
> across the customer book, a 51-item product backlog, and a 1.9-point
> corpus-wide sentiment dip.** Transcript Intelligence makes patterns like
> this visible in minutes instead of months.

---

## Architecture

![Architecture](docs/architecture.png)

Six stages, end-to-end runtime ~0.4s for 100 calls (mock classifier) or
~60s (real LLM). Cached, deterministic, reproducible.

| Stage | Module | What it does |
|-------|--------|--------------|
| 1. Load | `loader.py` | Walk the dataset folder, parse the six JSON files in each meeting subfolder, normalize into one row per meeting. |
| 2. Enrich | `enrich.py` | Add 19 rule-based derived columns: `call_type`, `owning_team`, `trigger`, sentiment trajectory, talk-time balance, composite `impact_score`, etc. |
| 3. Classify | `llm_enrich.py` | LLM-based refinement of trigger category and product attribution. Falls back to a deterministic title-pattern mock when no API key is set. Disk-cached. |
| 4. Analyze | `categorize.py`, `sentiment.py`, `insight_*.py` | Task 1 categories, Task 2 sentiment trends + interpretations, three bonus insights (customer health, feature gaps, Detect deep-dive). |
| 5. Visualize | `visualize.py` | 7 matplotlib charts, deck-ready, each carrying one finding. |
| 6. Orchestrate | `pipeline.py` | Runs all stages end-to-end. Single command. |

---

## Running it

```bash
# 1. Get the dataset into ./full_data (folder of meeting folders).
#    Each meeting folder must contain meeting-info.json, summary.json,
#    transcript.json, speakers.json, speaker-meta.json, events.json.

# 2. Install dependencies.
pip install -r requirements.txt

# 3. Run the whole pipeline. Outputs go to ./outputs/
python src/pipeline.py

# Optional flags:
python src/pipeline.py --mock                 # force mock classifier (default if no API key)
python src/pipeline.py --llm                  # force LLM classifier (requires ANTHROPIC_API_KEY)
python src/pipeline.py path/to/data outputs/  # custom paths
```

Each module also runs standalone for debugging — e.g.
`python src/sentiment.py full_data` prints the Task 2 tables and findings
without running the upstream stages from scratch.

---

## What's in the repo

```
.
├── README.md                  ← you are here
├── WALKTHROUGH.md             ← section-by-section walkthrough with
│                                bash commands to validate each finding
├── requirements.txt           ← pandas, numpy, matplotlib (anthropic optional)
├── docs/
│   ├── architecture.svg       ← editable source diagram
│   └── architecture.png       ← rendered for the README
├── src/
│   ├── loader.py              ← Stage 1: ingest 100 folders → DataFrame
│   ├── enrich.py              ← Stage 2: rule-based derived columns
│   ├── llm_enrich.py          ← Stage 3: LLM / mock trigger refinement
│   ├── categorize.py          ← Task 1 deliverable
│   ├── sentiment.py           ← Task 2 deliverable
│   ├── insight_customer_health.py  ← Bonus #1
│   ├── insight_feature_gaps.py     ← Bonus #2
│   ├── insight_detect_crisis.py    ← Bonus #3
│   ├── visualize.py           ← Stage 5: all 7 charts
│   └── pipeline.py            ← Stage 6: end-to-end orchestrator
├── full_data/                 ← (gitignored) the 100 meeting folders
└── outputs/                   ← (gitignored) generated artifacts:
                                  17 CSVs, 7 PNGs, 2 reports
```

---

## Design decisions worth knowing about

### Why hybrid classification (rules + LLM) instead of just LLM or just clustering?

Three things made hybrid the right shape for this dataset:

1. **The summary.json already has rich pre-processed signals** — topics,
   action items, key-moments with types. Re-deriving these from raw
   transcripts would waste compute and produce worse output.
2. **Pure unsupervised clustering** would be unstable at N=100 and would
   force operational categories (billing vs outage) out of latent topic
   space, which is the wrong tool. Cluster names would need LLM labeling
   anyway.
3. **Pure LLM labeling** without a canonical taxonomy produces inconsistent
   labels across calls and is opaque to inspection.

So: rule-based foundation (deterministic, fast, defensible) + LLM refinement
on the ambiguous 30% + a fixed canonical taxonomy. Every classification
carries a confidence level. See `src/llm_enrich.py` for the full taxonomy
and prompt.

### Why the mock classifier?

So the pipeline runs end-to-end **without** an Anthropic API key. The mock
isn't a toy — it's a title-pattern classifier that exploits the strong
naming conventions in this corpus (`URGENT: ...`, `Support Case #N - X`,
`Aegis / Customer - Topic`, `Weekly X Sync`) and gets close to LLM accuracy
on the obvious cases. Real LLM is strictly an improvement; the mock makes
the pipeline reproducible and demo-able offline.

### Why is `impact_score` a composite of three sub-scores?

Because "impact" means different things to different stakeholders:

- **Customer impact** — how angry was the customer? (sentiment × concern flags)
- **Product impact** — how many feature gaps were raised? (`feature_gap_count`)
- **Operational impact** — how much work did this call generate? (action items × cross-team handoffs)

Each sub-score is exposed as its own column so you can filter the corpus
on whichever lens matters: *"show me high product-impact calls"* (PM view)
vs *"show me high customer-impact calls"* (CSM view). The composite
`impact_score` is a weighted blend for ranked triage. Weights are explicit
and easy to tune; see `enrich.py`.

### Why DataFrame-of-meetings instead of a database?

100 rows × 43 columns is small. Pandas + a directory of CSVs is enough.
A production version would use Postgres (1 row per meeting, JSON columns
for the nested arrays) and serve the analyses behind an API. The shape of
this prototype maps cleanly to that: every derived column becomes a
materialized field; every insight module becomes an API endpoint.

---

## Known limitations

- **N=100 is small** for trend confidence. Most accounts have 1–4 calls;
  longitudinal scoring (sentiment trend per account) gets sharper with
  more data.
- **Per-sentence sentiment labels are weak** — ~19% of calls have mostly
  "neutral" labels, making within-call trajectory unreliable for those
  calls. A v2 enhancement would rescore sentences with a stronger model.
- **`owning_team` is inferred**, not ground truth. The data has no team
  field; we derive it from organizer email + title patterns. Production
  would join with HR data.
- **The mock classifier is deterministic but heuristic.** It mislabels
  edge cases the LLM would catch (renewal calls following an outage
  often need both labels).

---

## Submission deliverables

For Rubrik:

- **Slide deck** — `docs/transcript_intelligence.pptx` (also in this repo)
- **Code repository** — this repo
- **Demo video** — recorded walkthrough showing the pipeline running and
  the visualizations

This README is for the panel + portfolio readers. `WALKTHROUGH.md` is the
companion document for stepping through the code section-by-section with
runnable bash commands — useful both as a learning aid and as Q&A prep.
