"""
loader.py
---------
Loads the raw transcript dataset (one folder per meeting) into a single
pandas DataFrame, one row per meeting, with the nested JSON kept as Python
objects in dedicated columns for downstream processing.

Design choices:
- One row per meeting is the right grain. Everything downstream (categorization,
  sentiment trends, bonus insights) operates at the meeting level or aggregates
  across meetings. Sentence-level data is kept as a nested list inside each row
  so we can drill into it when needed (e.g., sentiment trajectory) without
  exploding the table 50x.
- We treat each folder as a self-contained bundle. If a file is missing we
  log a warning and continue — graceful degradation is more useful than a
  hard failure on a 96-folder ingest.
- All ID fields and timestamps are normalized at load time so downstream
  code never has to second-guess types.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


# Files we expect inside each meeting folder. Order is intentional: the
# meeting-info file is the anchor — if it's missing, we skip the folder
# entirely because we have no reliable identifier.
EXPECTED_FILES = {
    "meeting_info": "meeting-info.json",
    "summary": "summary.json",
    "transcript": "transcript.json",
    "speakers": "speakers.json",
    "speaker_meta": "speaker-meta.json",
    "events": "events.json",
}


@dataclass
class LoadReport:
    """Lightweight summary of an ingestion run — useful for the demo and
    for explaining data hygiene decisions to the panel."""

    folders_seen: int = 0
    meetings_loaded: int = 0
    folders_skipped: int = 0
    missing_files: dict[str, int] = None

    def __post_init__(self):
        if self.missing_files is None:
            self.missing_files = {}

    def summary(self) -> str:
        lines = [
            f"Folders scanned: {self.folders_seen}",
            f"Meetings loaded: {self.meetings_loaded}",
            f"Folders skipped: {self.folders_skipped}",
        ]
        if self.missing_files:
            lines.append("Missing-file counts:")
            for fname, count in sorted(self.missing_files.items()):
                lines.append(f"  {fname}: {count}")
        return "\n".join(lines)


def _read_json(path: Path) -> Any | None:
    """Read a JSON file, returning None on failure. We catch broadly here
    because we'd rather lose one folder than abort the whole ingest."""
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as e:
        logger.warning("Bad JSON in %s: %s", path, e)
        return None


def _load_one_meeting(folder: Path, report: LoadReport) -> dict | None:
    """Load all JSON files in a single meeting folder into a flat dict.

    Returns None if the meeting-info file is missing (no usable ID) so the
    caller can skip cleanly.
    """
    bundle: dict[str, Any] = {"folder_name": folder.name}

    for key, fname in EXPECTED_FILES.items():
        data = _read_json(folder / fname)
        if data is None:
            report.missing_files[fname] = report.missing_files.get(fname, 0) + 1
        bundle[key] = data

    # Anchor: without meeting-info we don't have an ID, so this row is unsafe
    # to keep — every downstream join would be ambiguous.
    if bundle["meeting_info"] is None:
        return None

    return bundle


def _flatten_meeting_info(bundle: dict) -> dict:
    """Promote a few top-level meeting-info fields to columns so they're
    queryable without diving into the nested dict every time."""
    mi = bundle["meeting_info"] or {}
    return {
        "meeting_id": mi.get("meetingId"),
        "title": mi.get("title"),
        "organizer_email": mi.get("organizerEmail"),
        "host_email": mi.get("host"),
        "all_emails": mi.get("allEmails", []) or [],
        "invitees": mi.get("invitees", []) or [],
        "start_time": mi.get("startTime"),
        "end_time": mi.get("endTime"),
        "duration_minutes": mi.get("duration"),
    }


def _flatten_summary(bundle: dict) -> dict:
    """Promote summary fields the same way. summary.json is a goldmine —
    Rubrik has already done per-call NLP, so we surface those fields directly."""
    s = bundle["summary"] or {}
    return {
        "summary_text": s.get("summary"),
        "action_items": s.get("actionItems", []) or [],
        "summary_topics": s.get("topics", []) or [],
        "overall_sentiment_label": s.get("overallSentiment"),
        "sentiment_score": s.get("sentimentScore"),
        "key_moments": s.get("keyMoments", []) or [],
    }


def load_dataset(root: str | Path) -> tuple[pd.DataFrame, LoadReport]:
    """Walk the dataset root and return one DataFrame with one row per meeting.

    Parameters
    ----------
    root : str | Path
        Path to the dataset root. Expects one subfolder per meeting, each
        containing the six expected JSON files.

    Returns
    -------
    (df, report) : tuple[pd.DataFrame, LoadReport]
        df is one row per successfully-loaded meeting with both flat columns
        (meeting_id, title, sentiment_score, ...) and nested columns
        (transcript, speakers, key_moments, action_items, ...).
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    report = LoadReport()
    rows: list[dict] = []

    # Sort for deterministic order — makes outputs reproducible across runs,
    # which matters when we screenshot the notebook for the demo video.
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        report.folders_seen += 1
        bundle = _load_one_meeting(folder, report)
        if bundle is None:
            report.folders_skipped += 1
            continue

        row = {
            **_flatten_meeting_info(bundle),
            **_flatten_summary(bundle),
            # Keep the raw nested payloads available for drill-down. These are
            # lists/dicts in the DataFrame — fine for ~100 rows, not fine at
            # scale, but we'll cross that bridge if/when it matters.
            "transcript_sentences": (bundle["transcript"] or {}).get("data", []),
            "speaker_turns": bundle["speakers"] or [],
            "speaker_meta": bundle["speaker_meta"] or {},
            "events": bundle["events"] or [],
            "folder_name": bundle["folder_name"],
        }
        rows.append(row)
        report.meetings_loaded += 1

    df = pd.DataFrame(rows)

    # Normalize a few types — pandas will guess wrong on mixed-content columns
    # often enough that it's worth being explicit on the ones we'll query.
    if not df.empty:
        df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce", utc=True)
        df["end_time"] = pd.to_datetime(df["end_time"], errors="coerce", utc=True)
        df["duration_minutes"] = pd.to_numeric(df["duration_minutes"], errors="coerce")
        df["sentiment_score"] = pd.to_numeric(df["sentiment_score"], errors="coerce")

    return df, report


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    dataset_root = sys.argv[1] if len(sys.argv) > 1 else "data"
    df, report = load_dataset(dataset_root)

    print(report.summary())
    print()
    print(f"DataFrame shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    if not df.empty:
        print()
        print("Sample row (flat fields only):")
        flat_cols = [
            "meeting_id", "title", "organizer_email", "duration_minutes",
            "overall_sentiment_label", "sentiment_score",
        ]
        print(df[flat_cols].to_string(index=False))
