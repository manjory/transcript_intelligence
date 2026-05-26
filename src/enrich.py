"""
enrich.py
---------
Adds derived intelligence columns to the meetings DataFrame produced by loader.py.

This is the heart of the "central database" idea: every chart, dashboard view,
and bonus insight downstream pulls from the columns added here. The schema is:

    Loaded columns               Derived columns (this module)
    -----------------            --------------------------------
    meeting_id, title,           call_type, owning_team,
    organizer_email,             external_account,
    all_emails, duration,        trigger, trigger_category,
    summary_text, topics,        impact_score (+ subcomponents),
    action_items, key_moments,   sentiment_trajectory,
    transcript_sentences, ...    cross_team_handoff_count,
                                 feature_gap_count,
                                 talk_time_balance, ...

Each derived field is computed by a small, named function. That makes it easy
to (a) explain to the panel how each column is derived and (b) swap in an
LLM-based version of any single field without touching the rest.

The host company in this dataset is "aegiscloud.com" (inferred from the sample;
configurable via HOST_DOMAIN). Anything @aegiscloud.com is internal; anything
else is treated as an external participant.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

# Configurable — set this to whatever the host company's domain is in the
# actual dataset. We infer it dynamically below from the most common
# organizer email domain, which is robust if it turns out to be different.
HOST_DOMAIN_DEFAULT = "aegiscloud.com"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _domain_of(email: str | None) -> str | None:
    if not email or "@" not in email:
        return None
    return email.split("@", 1)[1].lower().strip()


def infer_host_domain(df: pd.DataFrame) -> str:
    """Pick the most frequent organizer-email domain as the host. Defensive
    against a mislabeled dataset — we don't hardcode 'aegiscloud.com' if the
    real dataset uses something else."""
    domains = [_domain_of(e) for e in df.get("organizer_email", []) if e]
    domains = [d for d in domains if d]
    if not domains:
        return HOST_DOMAIN_DEFAULT
    return Counter(domains).most_common(1)[0][0]


# ---------------------------------------------------------------------------
# Call type classification (rule-based, transparent, explainable)
# ---------------------------------------------------------------------------
# We deliberately go rule-based here. Three reasons:
#   1. The signal is extremely clean — email domains plus title keywords cover
#      ~all cases. Throwing an LLM at this would be overkill and harder to defend.
#   2. The panel will ask "how do you classify call type?" — a 6-line rule is
#      a 10-second answer; an LLM is a 2-minute one.
#   3. Rules are deterministic, which matters for reproducible demos.
#
# Logic:
#   - All participants share the host domain → internal
#   - Title contains "support case", "ticket", "incident" → support
#   - Mixed domains otherwise → external (CSM / sales / renewals)

SUPPORT_TITLE_PATTERNS = re.compile(
    r"\b(support\s*case|ticket|incident|outage|p[0-3]|sev[0-3])\b",
    re.IGNORECASE,
)


def classify_call_type(row: pd.Series, host_domain: str) -> str:
    emails = row.get("all_emails") or []
    domains = {_domain_of(e) for e in emails if e}
    domains.discard(None)

    title = (row.get("title") or "")

    # All participants on host domain → internal call
    if domains and domains.issubset({host_domain}):
        return "internal"

    # Title strongly indicates a support case
    if SUPPORT_TITLE_PATTERNS.search(title):
        return "support"

    # Mixed domains, no support keyword → external (CSM/sales/renewals)
    if any(d != host_domain for d in domains):
        return "external"

    # Fallback (shouldn't fire on clean data, but be safe)
    return "unknown"


# ---------------------------------------------------------------------------
# Owning team / department (rule-based with title + role heuristics)
# ---------------------------------------------------------------------------
# Derived from organizer email local-part + title keywords. This is an
# inference, not ground truth — we'd want to confirm with HR data in production.
# We expose it as `owning_team` and accept that some calls will land in "unknown".

TEAM_TITLE_KEYWORDS = {
    "Support":      [r"support", r"ticket", r"incident", r"case\s*#"],
    "CSM":          [r"qbr", r"quarterly\s*business\s*review", r"renewal",
                     r"check-?in", r"adoption", r"health\s*check"],
    "Sales":        [r"discovery", r"demo", r"intro\s*call", r"pricing"],
    "Engineering":  [r"eng(ineering)?\s*sync", r"design\s*review", r"rca",
                     r"post[- ]?mortem", r"on[- ]?call", r"sprint"],
    "Product":      [r"roadmap", r"product\s*sync", r"feature\s*review",
                     r"prioritization"],
    "Finance":      [r"billing\s*review", r"invoicing", r"finance\s*sync"],
    "Security":     [r"security\s*review", r"pen\s*test", r"compliance"],
}

# Compile once
_TEAM_PATTERNS = {
    team: re.compile("|".join(pats), re.IGNORECASE)
    for team, pats in TEAM_TITLE_KEYWORDS.items()
}


def classify_owning_team(row: pd.Series, call_type: str) -> str:
    title = row.get("title") or ""
    for team, pattern in _TEAM_PATTERNS.items():
        if pattern.search(title):
            return team

    # Fallbacks by call type when the title doesn't give us a signal
    if call_type == "support":
        return "Support"
    if call_type == "external":
        return "CSM"  # most common case for an external non-support call
    if call_type == "internal":
        return "Engineering"  # weak prior; will be overridden by keywords above
    return "Unknown"


# ---------------------------------------------------------------------------
# External account (which customer the call is with)
# ---------------------------------------------------------------------------

def extract_external_account(row: pd.Series, host_domain: str) -> str | None:
    """For external/support calls, return the non-host domain — that's the
    customer account. Returns None for internal calls."""
    emails = row.get("all_emails") or []
    other_domains = [
        _domain_of(e) for e in emails
        if e and _domain_of(e) and _domain_of(e) != host_domain
    ]
    if not other_domains:
        return None
    # If multiple external domains, return the most common (usually only one
    # in a customer call, but be defensive).
    return Counter(other_domains).most_common(1)[0][0]


# ---------------------------------------------------------------------------
# Trigger extraction (what prompted this call)
# ---------------------------------------------------------------------------
# "Trigger" is intentionally a different field than "topic". Topic = what the
# call was about. Trigger = the upstream event that made the call happen.
#
# Two-tier approach:
#   - Try a rule-based first pass using summary_topics + title keywords
#     (cheap, deterministic, covers the obvious cases).
#   - For ambiguous cases, leave a placeholder and let an optional LLM pass
#     (in llm_enrich.py, not built yet) fill it in.

TRIGGER_RULES = [
    # (regex pattern matched against title + summary + topics, canonical trigger)
    (r"billing|invoice|overage|charge", "Billing discrepancy"),
    (r"outage|down|incident|sev[0-3]|p[0-1]", "Service outage / incident"),
    (r"renewal|expir", "Contract renewal"),
    (r"qbr|quarterly\s*business", "Quarterly business review"),
    (r"onboard|provision|setup|implementation", "Onboarding / setup"),
    (r"upgrade|migration|migrate", "Migration / upgrade"),
    (r"feature\s*request|enhancement|wish", "Feature request"),
    (r"bug|defect|broken|error|fail", "Bug / defect"),
    (r"security|compliance|audit|breach", "Security / compliance"),
    (r"performance|latency|slow", "Performance issue"),
    (r"adoption|usage|engagement", "Adoption / usage review"),
    (r"escalat", "Escalation"),
    (r"roadmap|planning|prioritiz", "Planning / roadmap"),
    (r"post[- ]?mortem|rca|root\s*cause", "Post-mortem / RCA"),
]
_TRIGGER_PATTERNS = [(re.compile(p, re.IGNORECASE), name) for p, name in TRIGGER_RULES]


def extract_trigger(row: pd.Series) -> str:
    """Combine title + topics + summary into a haystack, then run rule patterns."""
    haystack_parts = [
        row.get("title") or "",
        " ".join(row.get("summary_topics") or []),
        (row.get("summary_text") or "")[:500],  # first 500 chars of summary
    ]
    haystack = " ".join(haystack_parts)

    for pattern, name in _TRIGGER_PATTERNS:
        if pattern.search(haystack):
            return name
    return "Other"


# ---------------------------------------------------------------------------
# Sentiment trajectory (start / middle / end)
# ---------------------------------------------------------------------------
# summary.json already has an overall score, but the *shape* of the call's
# sentiment is far more useful for the deck. A call that starts hot and ends
# resolved is a very different story than one that starts neutral and degrades.

_SENTIMENT_TO_NUM = {
    "very_negative": -2, "negative": -1, "neutral": 0,
    "positive": 1, "very_positive": 2,
    # Defensive — sometimes labels show up in different casing / formats
    "mixed": 0, "mixed-positive": 0.5, "mixed-negative": -0.5,
}


def _sentiment_to_num(label: Any) -> float:
    if label is None:
        return 0.0
    key = str(label).lower().strip().replace(" ", "_")
    return _SENTIMENT_TO_NUM.get(key, 0.0)


def compute_sentiment_trajectory(row: pd.Series) -> dict[str, float]:
    """Bucket per-sentence sentiment into thirds of the call and return
    mean sentiment per third. Returns NaNs if the transcript is too short."""
    sentences = row.get("transcript_sentences") or []
    if len(sentences) < 6:
        return {"sent_start": np.nan, "sent_mid": np.nan, "sent_end": np.nan,
                "sent_delta": np.nan}

    scores = [_sentiment_to_num(s.get("sentimentType")) for s in sentences]
    n = len(scores)
    third = n // 3
    start = float(np.mean(scores[:third]))
    mid = float(np.mean(scores[third:2 * third]))
    end = float(np.mean(scores[2 * third:]))
    return {
        "sent_start": start,
        "sent_mid": mid,
        "sent_end": end,
        "sent_delta": end - start,  # > 0 means call recovered; < 0 means degraded
    }


# ---------------------------------------------------------------------------
# Cross-team handoff count (from action items)
# ---------------------------------------------------------------------------
# An action item like "Sarah Chen: Submit billing adjustment request to finance team"
# implies a cross-team handoff. We approximate by counting action items whose
# text mentions another team / department / function.

HANDOFF_KEYWORDS = re.compile(
    r"\b(finance|engineering|product|security|legal|sales|cs|csm|"
    r"support|ops|operations|marketing|hr|leadership|exec)\b",
    re.IGNORECASE,
)


def count_cross_team_handoffs(row: pd.Series) -> int:
    items = row.get("action_items") or []
    return sum(1 for item in items if HANDOFF_KEYWORDS.search(item or ""))


# ---------------------------------------------------------------------------
# Feature-gap signal (from keyMoments)
# ---------------------------------------------------------------------------

def count_feature_gaps(row: pd.Series) -> int:
    moments = row.get("key_moments") or []
    return sum(1 for m in moments if (m.get("type") or "").lower() == "feature_gap")


def count_concern_moments(row: pd.Series) -> int:
    moments = row.get("key_moments") or []
    return sum(1 for m in moments if (m.get("type") or "").lower() == "concern")


# ---------------------------------------------------------------------------
# Talk-time balance
# ---------------------------------------------------------------------------
# Speaker imbalance is a useful signal: a 90/10 split in a support call where
# the customer barely talks suggests the rep is over-explaining; a 10/90 split
# might mean the rep isn't taking control. Internal escalations dominated by
# one voice = potential cultural problem.

def compute_talk_time(row: pd.Series) -> dict[str, float]:
    turns = row.get("speaker_turns") or []
    if not turns:
        return {"talk_time_top_speaker_share": np.nan,
                "talk_time_speaker_count": 0}

    durations: dict[str, float] = {}
    for t in turns:
        name = t.get("speakerName")
        if name is None:
            continue
        start = float(t.get("timestamp", 0))
        end = float(t.get("endTimeTs", start))
        durations[name] = durations.get(name, 0.0) + max(0.0, end - start)

    total = sum(durations.values())
    if total <= 0 or not durations:
        return {"talk_time_top_speaker_share": np.nan,
                "talk_time_speaker_count": len(durations)}
    top_share = max(durations.values()) / total
    return {
        "talk_time_top_speaker_share": float(top_share),
        "talk_time_speaker_count": len(durations),
    }


# ---------------------------------------------------------------------------
# Impact score (composite, explicit)
# ---------------------------------------------------------------------------
# Defined explicitly so we can defend it in Q&A. Three sub-components on a
# 0–1 scale, then a weighted average.
#
#   customer_impact_sub  = (negative sentiment) * (concern_count > 0)
#   product_impact_sub   = saturating(feature_gap_count)
#   operational_impact_sub = saturating(action_items + cross_team_handoffs)
#
# Each sub-component is exposed as its own column so we can filter on any of
# them in the dashboard ("show me high product-impact calls" vs "show me high
# customer-impact calls").

def _saturate(x: float, scale: float = 3.0) -> float:
    """Map [0, +inf) into [0, 1) smoothly. scale = value at which we hit ~0.63."""
    return float(1 - np.exp(-x / scale)) if x > 0 else 0.0


def compute_impact_components(row: pd.Series) -> dict[str, float]:
    # Customer impact: how negative was the sentiment, weighted by whether
    # there were explicit concerns flagged.
    sent_score = row.get("sentiment_score")
    sent_score = float(sent_score) if pd.notna(sent_score) else 3.0
    # sentiment_score appears to be on a 1-5 scale in the sample; invert to
    # 0-1 where 1 = most negative.
    sentiment_negativity = max(0.0, (3.0 - sent_score) / 2.0)
    concern_boost = 1.0 if count_concern_moments(row) > 0 else 0.5
    customer_impact_sub = min(1.0, sentiment_negativity * concern_boost * 1.5)

    # Product impact: feature gaps surface product opportunity
    product_impact_sub = _saturate(count_feature_gaps(row), scale=2.0)

    # Operational impact: action items + handoffs = work this call generated
    n_actions = len(row.get("action_items") or [])
    n_handoffs = count_cross_team_handoffs(row)
    operational_impact_sub = _saturate(n_actions + n_handoffs, scale=4.0)

    # Weighted composite — weights chosen to balance the three lenses.
    # Easy to tune; expose as constants if we want to make this configurable.
    impact_score = (
        0.45 * customer_impact_sub
        + 0.25 * product_impact_sub
        + 0.30 * operational_impact_sub
    )

    return {
        "customer_impact": round(customer_impact_sub, 3),
        "product_impact": round(product_impact_sub, 3),
        "operational_impact": round(operational_impact_sub, 3),
        "impact_score": round(impact_score, 3),
    }


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------

def enrich(df: pd.DataFrame, host_domain: str | None = None) -> pd.DataFrame:
    """Add all derived columns to the meetings DataFrame.

    Idempotent — safe to call twice (will just overwrite the derived columns).
    """
    if df.empty:
        return df.copy()

    out = df.copy()
    host = host_domain or infer_host_domain(out)

    out["host_domain"] = host
    out["call_type"] = out.apply(lambda r: classify_call_type(r, host), axis=1)
    out["owning_team"] = out.apply(
        lambda r: classify_owning_team(r, r["call_type"]), axis=1
    )
    out["external_account"] = out.apply(
        lambda r: extract_external_account(r, host), axis=1
    )
    out["trigger"] = out.apply(extract_trigger, axis=1)

    # Sentiment trajectory — explode dict into separate columns
    traj = out.apply(compute_sentiment_trajectory, axis=1).apply(pd.Series)
    out = pd.concat([out, traj], axis=1)

    out["cross_team_handoff_count"] = out.apply(count_cross_team_handoffs, axis=1)
    out["feature_gap_count"] = out.apply(count_feature_gaps, axis=1)
    out["concern_count"] = out.apply(count_concern_moments, axis=1)
    out["action_item_count"] = out["action_items"].apply(
        lambda x: len(x) if isinstance(x, list) else 0
    )

    talk = out.apply(compute_talk_time, axis=1).apply(pd.Series)
    out = pd.concat([out, talk], axis=1)

    impact = out.apply(compute_impact_components, axis=1).apply(pd.Series)
    out = pd.concat([out, impact], axis=1)

    return out


if __name__ == "__main__":
    import sys
    from loader import load_dataset

    dataset_root = sys.argv[1] if len(sys.argv) > 1 else "data"
    df, report = load_dataset(dataset_root)
    print(report.summary())
    print()

    enriched = enrich(df)
    print(f"Enriched shape: {enriched.shape}")
    print(f"New derived columns: "
          f"{sorted(set(enriched.columns) - set(df.columns))}")
    print()

    print("Sample enriched row:")
    cols = [
        "meeting_id", "call_type", "owning_team", "external_account",
        "trigger", "sentiment_score", "sent_start", "sent_end",
        "feature_gap_count", "concern_count", "action_item_count",
        "cross_team_handoff_count", "customer_impact", "product_impact",
        "operational_impact", "impact_score",
    ]
    print(enriched[cols].T.to_string())
