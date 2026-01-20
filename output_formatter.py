"""
Output formatting for contextomy analysis results.
Generates readable TSV and Excel files.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional

import pandas as pd


def _clean_text(s: Any, max_len: int = 600) -> str:
    """Clean and truncate text for output."""
    txt = "" if s is None or (isinstance(s, float) and math.isnan(s)) else str(s)
    txt = re.sub(r"[\r\n\t]+", " ", txt).strip()
    if max_len and len(txt) > max_len:
        return txt[: max_len - 3] + "..."
    return txt


def _safe_json_loads(val: Any) -> Optional[Dict[str, Any]]:
    """Safely parse JSON string."""
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    if isinstance(val, dict):
        return val
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        return None


def format_results(
    results: List[Dict[str, Any]],
    output_prefix: str,
    max_excerpt_len: int = 700,
) -> None:
    """
    Format analysis results into readable TSV and Excel files.

    Args:
        results: List of result dicts from the analysis pipeline
        output_prefix: Prefix for output files (e.g., "my_analysis")
        max_excerpt_len: Max length for excerpt columns
    """
    notes_rows: List[Dict[str, Any]] = []
    ctx_rows: List[Dict[str, Any]] = []

    for r in results:
        note_id = r.get("note_id", "")
        source = r.get("source", "")
        url = r.get("url", "")
        tweet_text = r.get("tweet_text", "")
        note_text = r.get("note_text", "")
        headline = r.get("extracted_headline", "")

        ctx = _safe_json_loads(r.get("extracted_contextomies")) or r.get("extracted_contextomies", {})
        match = _safe_json_loads(r.get("match_result")) or r.get("match_result", {})

        ctx_list = ctx.get("contextomies", []) if isinstance(ctx, dict) else []

        # Build contextomy ranks string
        all_ranks = []
        if isinstance(ctx_list, list):
            for c in ctx_list:
                if isinstance(c, dict) and c.get("rank") is not None:
                    all_ranks.append(str(c.get("rank")))
        contextomy_ranks_str = ",".join(all_ranks) if all_ranks else ""

        # Get top contextomy
        top_ctx = None
        if isinstance(ctx_list, list) and ctx_list:
            try:
                top_ctx = sorted(
                    [c for c in ctx_list if isinstance(c, dict)],
                    key=lambda x: x.get("rank") if x.get("rank") is not None else 10**9,
                )[0]
            except Exception:
                top_ctx = ctx_list[0] if isinstance(ctx_list[0], dict) else None

        # Notes row
        notes_rows.append({
            "note_id": note_id,
            "source": source,
            "url": url,
            "tweet_text": _clean_text(tweet_text, 500),
            "extracted_headline": _clean_text(headline, 220),
            "note_text": _clean_text(note_text, 420),
            "num_contextomies": len(ctx_list) if isinstance(ctx_list, list) else 0,
            "contextomy_ranks": contextomy_ranks_str,
            # Top contextomy preview
            "top_contextomy_rank": (top_ctx or {}).get("rank") if isinstance(top_ctx, dict) else None,
            "top_contextomy_subject": _clean_text(
                (top_ctx or {}).get("subject_or_target") if isinstance(top_ctx, dict) else "", 220
            ),
            "top_contextomy_line_range": (
                f"{(top_ctx or {}).get('start_line')}-{(top_ctx or {}).get('end_line')}"
                if isinstance(top_ctx, dict) and (top_ctx.get("start_line") or top_ctx.get("end_line"))
                else ""
            ),
            "top_contextomy_severity": (top_ctx or {}).get("severity_1to5") if isinstance(top_ctx, dict) else None,
            "top_contextomy_confidence": (top_ctx or {}).get("confidence") if isinstance(top_ctx, dict) else None,
            "top_contextomy_why_misleading": _clean_text(
                (top_ctx or {}).get("why_misleading") if isinstance(top_ctx, dict) else "", 600
            ),
            "top_contextomy_context_before": _clean_text(
                (top_ctx or {}).get("context_before") if isinstance(top_ctx, dict) else "", 400
            ),
            "top_contextomy_cropped_excerpt": _clean_text(
                (top_ctx or {}).get("cropped_misleading_excerpt") if isinstance(top_ctx, dict) else "", max_excerpt_len
            ),
            "top_contextomy_context_after": _clean_text(
                (top_ctx or {}).get("context_after") if isinstance(top_ctx, dict) else "", 400
            ),
            "top_contextomy_full_context": _clean_text(
                (top_ctx or {}).get("full_context_excerpt") if isinstance(top_ctx, dict) else "", max_excerpt_len
            ),
            # Match results
            "note_claims_contextomy": (match or {}).get("note_claims_contextomy") if isinstance(match, dict) else None,
            "match": (match or {}).get("match") if isinstance(match, dict) else None,
            "similarity": (match or {}).get("similarity_0to1") if isinstance(match, dict) else None,
            "best_match_rank": (match or {}).get("best_match_rank") if isinstance(match, dict) else None,
            "note_focus": (match or {}).get("note_focus") if isinstance(match, dict) else None,
            "what_note_says_out_of_context": _clean_text(
                (match or {}).get("what_note_says_is_out_of_context") if isinstance(match, dict) else "", 400
            ),
            "what_full_context_shows": _clean_text(
                (match or {}).get("what_full_context_shows") if isinstance(match, dict) else "", 400
            ),
            "match_rationale": _clean_text(
                (match or {}).get("rationale") if isinstance(match, dict) else "", 500
            ),
            "extract_error": r.get("extract_error", ""),
            "match_error": r.get("match_error", ""),
        })

        # Contextomies rows (exploded)
        if isinstance(ctx_list, list):
            for c in ctx_list:
                if not isinstance(c, dict):
                    continue
                rank_val = c.get("rank")
                contextomy_id = f"{note_id}_rank{rank_val}" if rank_val is not None else f"{note_id}_rank?"
                ctx_rows.append({
                    "contextomy_id": contextomy_id,
                    "note_id": note_id,
                    "source": source,
                    "url": url,
                    "rank": rank_val,
                    "start_line": c.get("start_line"),
                    "end_line": c.get("end_line"),
                    "speakers": (
                        ", ".join([str(x) for x in (c.get("speakers") or [])])
                        if isinstance(c.get("speakers"), list)
                        else _clean_text(c.get("speakers"), 120)
                    ),
                    "subject_or_target": _clean_text(c.get("subject_or_target"), 200),
                    "why_misleading": _clean_text(c.get("why_misleading"), 500),
                    "severity_1to5": c.get("severity_1to5"),
                    "confidence": c.get("confidence"),
                    "context_before": _clean_text(c.get("context_before"), max_excerpt_len),
                    "cropped_misleading_excerpt": _clean_text(c.get("cropped_misleading_excerpt"), max_excerpt_len),
                    "context_after": _clean_text(c.get("context_after"), max_excerpt_len),
                    "full_context_excerpt": _clean_text(c.get("full_context_excerpt"), max_excerpt_len),
                })

    notes_df = pd.DataFrame(notes_rows)
    ctx_df = pd.DataFrame(ctx_rows)

    # Save outputs
    notes_tsv = f"{output_prefix}_notes.tsv"
    ctx_tsv = f"{output_prefix}_contextomies.tsv"
    xlsx = f"{output_prefix}.xlsx"

    notes_df.to_csv(notes_tsv, sep="\t", index=False)
    ctx_df.to_csv(ctx_tsv, sep="\t", index=False)

    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        notes_df.to_excel(w, sheet_name="Notes", index=False)
        ctx_df.to_excel(w, sheet_name="Contextomies", index=False)

    print(f"Wrote:")
    print(f"  - {notes_tsv}  ({len(notes_df)} rows)")
    print(f"  - {ctx_tsv}  ({len(ctx_df)} rows)")
    print(f"  - {xlsx}")
