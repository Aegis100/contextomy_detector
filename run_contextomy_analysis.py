#!/usr/bin/env python3
"""
Contextomy Detector - Main CLI Script

Analyzes Community Notes to detect and match contextomies (quotes/clips taken out of context).

Usage:
    python run_contextomy_analysis.py \
        --notes path/to/notes.tsv \
        --ratings path/to/ratings.tsv \
        --sources youtube,guardian \
        --limit 10 \
        --output my_analysis
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Any, Dict, List, Optional, Set

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from extractors import EXTRACTORS, extract_urls_from_text, get_extractor_for_url
from labeler import ContextomyLabeler
from output_formatter import format_results

# Default contextomy-related regex patterns for filtering
CONTEXTOMY_PATTERNS = [
    r"(?i)taken\s+out\s+of\s+context",
    r"(?i)missing\s+context",
    r"(?i)lack(s)?\s+context",
    r"(?i)out\s+of\s+context",
    r"(?i)deceptive(ly)?\s+edit",
    r"(?i)misleading(ly)?\s+(clip|edit)",
    r"(?i)selective(ly)?\s+edit",
    r"(?i)partial\s+quote",
    r"(?i)full\s+(interview|video|speech|quote|context|clip)",
    r"(?i)original\s+source",
    r"(?i)this\s+clip\s+does\s+not\s+show",
    r"(?i)this\s+omit(s)?",
    r"(?i)cropped\s+(clip|video)",
    r"(?i)edited\s+clip",
]


def matches_contextomy_pattern(text: str) -> bool:
    """Check if text matches any contextomy-related patterns."""
    for pattern in CONTEXTOMY_PATTERNS:
        if re.search(pattern, str(text)):
            return True
    return False


def filter_notes(
    notes_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    enabled_sources: List[str],
    require_contextomy_pattern: bool = True,
) -> pd.DataFrame:
    """
    Filter notes to those likely about contextomy with URLs to enabled sources.

    Args:
        notes_df: DataFrame with Community Notes
        ratings_df: DataFrame with ratings
        enabled_sources: List of enabled source names (e.g., ["youtube", "guardian"])
        require_contextomy_pattern: Whether to require contextomy-related text patterns
    """
    # Get notes with helpful ratings (good sources + important context)
    helpful_note_ids = set(
        ratings_df[
            (ratings_df.get("helpfulGoodSources") == 1) &
            (ratings_df.get("helpfulImportantContext") == 1)
        ]["noteId"].unique()
    )

    # Filter notes
    filtered = notes_df[notes_df["noteId"].isin(helpful_note_ids)].copy()
    print(f"Notes with helpful ratings: {len(filtered):,}")

    # Filter by contextomy patterns
    if require_contextomy_pattern:
        pattern_mask = filtered["summary"].apply(matches_contextomy_pattern)
        filtered = filtered[pattern_mask].copy()
        print(f"Notes matching contextomy patterns: {len(filtered):,}")

    # Build URL extractors and filter by source availability
    def get_matching_url(summary: str) -> Optional[str]:
        """Get first URL that matches an enabled source."""
        urls = extract_urls_from_text(summary)
        for url in urls:
            extractor = get_extractor_for_url(url, enabled_sources)
            if extractor:
                return url
        return None

    filtered["matched_url"] = filtered["summary"].apply(get_matching_url)
    filtered = filtered[filtered["matched_url"].notna()].copy()
    print(f"Notes with URLs matching enabled sources: {len(filtered):,}")

    return filtered


def run_analysis(
    notes_path: str,
    ratings_path: str,
    enabled_sources: List[str],
    output_prefix: str,
    model: str = "gpt-4.1-nano",
    limit: int = 0,
    cache_dir: str = "cache",
    verbose: bool = False,
    save_every: int = 10,
) -> List[Dict[str, Any]]:
    """
    Run the full contextomy analysis pipeline.

    Args:
        notes_path: Path to Community Notes TSV
        ratings_path: Path to ratings TSV
        enabled_sources: List of source names to process
        output_prefix: Prefix for output files
        model: OpenAI model to use
        limit: Max notes to process (0 = no limit)
        cache_dir: Directory for caching API responses
        verbose: Print detailed progress
        save_every: Save partial results every N rows

    Returns:
        List of result dicts
    """
    print("=" * 60)
    print("Contextomy Detector")
    print("=" * 60)

    # Load data
    print(f"\nLoading data...")
    notes_df = pd.read_csv(notes_path, sep="\t", low_memory=False)
    ratings_df = pd.read_csv(ratings_path, sep="\t", low_memory=False)
    print(f"Loaded {len(notes_df):,} notes and {len(ratings_df):,} ratings")

    # Check enabled sources
    print(f"\nEnabled sources: {', '.join(enabled_sources)}")
    available_sources = []
    for src in enabled_sources:
        if src in EXTRACTORS:
            extractor = EXTRACTORS[src](cache_dir=cache_dir)
            if extractor.is_available():
                available_sources.append(src)
                print(f"  ✓ {src}: available")
            else:
                print(f"  ⚠ {src}: API key not set ({extractor.api_key_env_var})")
        else:
            print(f"  ✗ {src}: unknown source")

    if not available_sources:
        print("\n❌ No sources available. Check your API keys in .env")
        return []

    # Filter notes
    print(f"\nFiltering notes...")
    filtered_df = filter_notes(notes_df, ratings_df, available_sources)

    if len(filtered_df) == 0:
        print("\n❌ No matching notes found.")
        return []

    # Apply limit
    if limit > 0:
        filtered_df = filtered_df.head(limit)
        print(f"Limited to first {limit} notes")

    print(f"\nProcessing {len(filtered_df):,} notes...")

    # Initialize labeler
    labeler = ContextomyLabeler(model=model, cache_dir=cache_dir)

    # Process notes
    results: List[Dict[str, Any]] = []
    pbar = tqdm(filtered_df.iterrows(), total=len(filtered_df), desc="Processing")

    for idx, (_, row) in enumerate(pbar, 1):
        note_id = str(row.get("noteId", ""))
        summary = str(row.get("summary", ""))
        tweet_id = str(row.get("tweetId", ""))
        url = str(row.get("matched_url", ""))

        # Get extractor for URL
        extractor = get_extractor_for_url(url, available_sources, cache_dir=cache_dir)
        if not extractor:
            continue

        source = extractor.name

        if verbose:
            tqdm.write(f"\n[{idx}/{len(filtered_df)}] note={note_id} source={source}")

        # Extract content
        if verbose:
            tqdm.write(f"  - Extracting content...")
        extracted = extractor.extract(url)

        title = extracted.get("title", "")
        text = extracted.get("text", "")
        extract_content_error = extracted.get("error", "")

        if not text:
            if verbose:
                tqdm.write(f"  - ⚠ No content extracted: {extract_content_error}")
            results.append({
                "note_id": note_id,
                "tweet_id": tweet_id,
                "source": source,
                "url": url,
                "note_text": summary,
                "tweet_text": "",
                "extracted_headline": title,
                "extracted_text": "",
                "extracted_contextomies": {"contextomies": []},
                "match_result": {},
                "extract_error": extract_content_error or "No content",
                "match_error": "",
            })
            continue

        # Label contextomies
        if verbose:
            tqdm.write(f"  - Labeling contextomies...")
        ctx_result, ctx_raw, ctx_err = labeler.extract_contextomies(text, source, url)

        # Match note to contextomies
        if verbose:
            tqdm.write(f"  - Matching note...")
        match_result, match_raw, match_err = labeler.match_note_to_contextomies(
            note_text=summary,
            tweet_text="",  # Tweet text not in notes TSV
            transcript=text,
            extracted_contextomies=ctx_result,
            source=source,
            url=url,
        )

        results.append({
            "note_id": note_id,
            "tweet_id": tweet_id,
            "source": source,
            "url": url,
            "note_text": summary,
            "tweet_text": "",
            "extracted_headline": title,
            "extracted_text": text[:5000],  # Truncate for storage
            "extracted_contextomies": ctx_result,
            "match_result": match_result,
            "extract_error": ctx_err or "",
            "match_error": match_err or "",
        })

        # Save partial results
        if idx % save_every == 0:
            format_results(results, output_prefix)
            if verbose:
                tqdm.write(f"  - Saved partial: {len(results)} rows")

    # Final save
    print(f"\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    format_results(results, output_prefix)

    # Summary stats
    n_contextomies = sum(
        len(r.get("extracted_contextomies", {}).get("contextomies", []))
        for r in results
    )
    n_matches = sum(
        1 for r in results
        if r.get("match_result", {}).get("match") is True
    )

    print(f"\nSummary:")
    print(f"  - Notes processed: {len(results)}")
    print(f"  - Contextomies extracted: {n_contextomies}")
    print(f"  - Notes matched to contextomies: {n_matches}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Detect contextomies in Community Notes datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python run_contextomy_analysis.py --notes notes.tsv --ratings ratings.tsv

  # With specific sources
  python run_contextomy_analysis.py --notes notes.tsv --ratings ratings.tsv --sources youtube,guardian

  # Test run with limit
  python run_contextomy_analysis.py --notes notes.tsv --ratings ratings.tsv --limit 10 --verbose
        """,
    )
    parser.add_argument(
        "--notes",
        required=True,
        help="Path to Community Notes TSV file",
    )
    parser.add_argument(
        "--ratings",
        required=True,
        help="Path to ratings TSV file",
    )
    parser.add_argument(
        "--sources",
        default="youtube,guardian,nyt,factcheck",
        help="Comma-separated list of sources to process (default: youtube,guardian,nyt,factcheck)",
    )
    parser.add_argument(
        "--output",
        default="contextomy_analysis",
        help="Output file prefix (default: contextomy_analysis)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", "gpt-4.1-nano"),
        help="OpenAI model to use (default: gpt-4.1-nano)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max notes to process (default: 0 = no limit)",
    )
    parser.add_argument(
        "--cache-dir",
        default="cache",
        help="Directory for caching API responses (default: cache)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed progress",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=10,
        help="Save partial results every N rows (default: 10)",
    )

    args = parser.parse_args()

    # Load environment variables
    load_dotenv()

    # Check OpenAI API key
    if not os.environ.get("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not set. Please configure your .env file.")
        sys.exit(1)

    # Parse sources
    enabled_sources = [s.strip().lower() for s in args.sources.split(",") if s.strip()]

    # Run analysis
    run_analysis(
        notes_path=args.notes,
        ratings_path=args.ratings,
        enabled_sources=enabled_sources,
        output_prefix=args.output,
        model=args.model,
        limit=args.limit,
        cache_dir=args.cache_dir,
        verbose=args.verbose,
        save_every=args.save_every,
    )


if __name__ == "__main__":
    main()
