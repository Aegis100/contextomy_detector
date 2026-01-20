"""
GPT-based contextomy labeling and note matching.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any, Dict, Optional, Tuple

from openai import OpenAI

PROMPT_VERSION = "v5"
MAX_TRANSCRIPT_CHARS = 45_000
MAX_NOTE_CHARS = 2_500


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def transcript_to_numbered_lines(text: str, max_chars: int = MAX_TRANSCRIPT_CHARS) -> str:
    """Convert transcript text into numbered lines for GPT processing."""
    cleaned = normalize_whitespace(text)
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars] + " ...[TRUNCATED]"

    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    parts = [p.strip() for p in parts if p and p.strip()]
    if not parts:
        return ""

    parts = parts[:1200]
    return "\n".join(f"{idx:04d}: {p}" for idx, p in enumerate(parts, 1))


class ContextomyLabeler:
    """GPT-based contextomy detection and note matching."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4.1-nano",
        cache_dir: str = "cache",
    ):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not set")

        self.client = OpenAI(api_key=self.api_key)
        self.model = model
        self.cache_dir = cache_dir

        self.extract_cache: Dict[str, Any] = {}
        self.match_cache: Dict[str, Any] = {}
        self._load_caches()

    def _cache_path(self, name: str) -> str:
        return os.path.join(self.cache_dir, f"labeler_{name}_cache.json")

    def _load_caches(self) -> None:
        os.makedirs(self.cache_dir, exist_ok=True)
        for name, cache in [("extract", self.extract_cache), ("match", self.match_cache)]:
            path = self._cache_path(name)
            if os.path.exists(path):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        cache.update(json.load(f))
                except (json.JSONDecodeError, IOError):
                    pass

    def _save_cache(self, name: str, cache: Dict[str, Any]) -> None:
        path = self._cache_path(name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2, ensure_ascii=False)

    def _call_openai_json(
        self,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float = 0.1,
        retries: int = 3,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str]]:
        """Call OpenAI API and return parsed JSON."""
        last_err = None
        last_raw = None

        def _try_parse(raw: str) -> Dict[str, Any]:
            try:
                return json.loads(raw)
            except Exception:
                pass
            m = re.search(r"\{[\s\S]*\}\s*$", raw)
            if m:
                return json.loads(m.group(0))
            raise ValueError("Could not parse JSON")

        def _create(response_format):
            # Handle model-specific parameter differences
            is_nano_5 = "nano" in self.model.lower() and "gpt-5" in self.model.lower()
            token_param = (
                {"max_completion_tokens": max_tokens}
                if "gpt-5" in self.model or "gpt-6" in self.model
                else {"max_tokens": max_tokens}
            )
            temp_param = {} if is_nano_5 else {"temperature": temperature}

            return self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format=response_format,
                **token_param,
                **temp_param,
            )

        for attempt in range(retries):
            try:
                try:
                    resp = _create(response_format={"type": "json_object"})
                except Exception as e:
                    msg = str(e).lower()
                    if "response_format" in msg or "json_object" in msg or "unsupported" in msg:
                        resp = _create(response_format=None)
                    else:
                        raise

                raw = (resp.choices[0].message.content or "").strip()
                last_raw = raw
                parsed = _try_parse(raw)
                return parsed, raw, None
            except Exception as e:
                last_err = str(e)
                time.sleep(min(8, 2**attempt))

        return None, last_raw, last_err

    def extract_contextomies(
        self,
        transcript: str,
        source: str,
        url: str,
    ) -> Tuple[Dict[str, Any], Optional[str], Optional[str]]:
        """
        Extract potential contextomies from transcript.
        Returns: (result_json, raw_output, error)
        """
        numbered = transcript_to_numbered_lines(transcript)
        transcript_hash = _sha256(numbered)
        cache_key = f"{PROMPT_VERSION}|extract|{self.model}|{source}|{transcript_hash}"

        if cache_key in self.extract_cache:
            cached = self.extract_cache[cache_key]
            return cached, None, None

        if not numbered:
            result = {"source": source, "url": url, "contextomies": [], "notes": "Empty transcript"}
            return result, None, "Empty transcript"

        system = (
            "You are an expert at identifying contextomy (misleading cropping/editing) in transcripts. "
            "You must output ONLY valid JSON with the specified schema."
        )
        user = f"""
You're trying to identify the most salient and severe contextomies in the following conversation transcript.

Constraints:
- Give speaker names if present; if not present, label speakers as Speaker A/B/etc (best-effort).
- Use line numbers from the transcript below (start_line/end_line).
- For EACH contextomy, provide:
  (a) cropped_misleading_excerpt: A short excerpt (2-4 sentences) that could be clipped to mislead viewers.
  (b) full_context_excerpt: A LONGER excerpt (4-10 sentences) that includes the surrounding context BEFORE and AFTER the cropped part, showing why the cropped version is misleading.
  (c) context_before: 1-2 sentences of what was said BEFORE the cropped excerpt.
  (d) context_after: 1-2 sentences of what was said AFTER the cropped excerpt.
- Extract the 10 most clear, salient contextomies.

People consider an excerpt a contextomy when it has the following 4 attributes:
1: Misrepresentation of speaker (p=0.89)
2: Cropped quote leads to unsupported conclusions (p=0.82)
3: Change in speaker intent/purpose (p=0.81)
4: Shift from negative/hostile to neutral/positive intent (p=0.81)

Return ONLY this JSON schema:
{{
  "source": "{source}",
  "url": "{url}",
  "contextomies": [
    {{
      "rank": 1,
      "start_line": 123,
      "end_line": 140,
      "speakers": ["Speaker A"],
      "subject_or_target": "short phrase describing topic",
      "context_before": "1-2 sentences before the cropped part",
      "cropped_misleading_excerpt": "2-4 sentences that could be clipped out of context",
      "context_after": "1-2 sentences after the cropped part",
      "full_context_excerpt": "4-10 sentences including before + cropped + after",
      "why_misleading": "1-3 sentences explaining how cropping changes meaning",
      "attributes": {{
        "misrep_speaker": true/false,
        "unsupported_conclusions": true/false,
        "intent_changed": true/false,
        "hostile_shift": true/false
      }},
      "severity_1to5": 1,
      "confidence": "high|medium|low"
    }}
  ],
  "notes": "optional short notes"
}}

Transcript (numbered lines):
{numbered}
""".strip()

        result, raw, err = self._call_openai_json(system, user, max_tokens=1600)

        if result is None:
            result = {"source": source, "url": url, "contextomies": [], "notes": f"GPT error: {err}"}

        self.extract_cache[cache_key] = result
        self._save_cache("extract", self.extract_cache)
        return result, raw, err

    def match_note_to_contextomies(
        self,
        note_text: str,
        tweet_text: str,
        transcript: str,
        extracted_contextomies: Dict[str, Any],
        source: str,
        url: str,
    ) -> Tuple[Dict[str, Any], Optional[str], Optional[str]]:
        """
        Match a Community Note to extracted contextomies.
        Returns: (result_json, raw_output, error)
        """
        numbered = transcript_to_numbered_lines(transcript)
        transcript_hash = _sha256(numbered)
        note_hash = _sha256(note_text)
        cache_key = f"{PROMPT_VERSION}|match|{self.model}|{source}|{transcript_hash}|{note_hash}"

        if cache_key in self.match_cache:
            cached = self.match_cache[cache_key]
            return cached, None, None

        note_trim = normalize_whitespace(note_text)[:MAX_NOTE_CHARS]
        tweet_trim = normalize_whitespace(tweet_text)[:2000]
        transcript_trim = numbered[:35000] if len(numbered) > 35000 else numbered

        system = (
            "You determine whether a Community Note is identifying a contextomy (quote/clip taken out of context). "
            "You must output ONLY valid JSON with the specified schema."
        )
        user = f"""
CONTEXT:
- A user shared a tweet/post that contains or references a video clip.
- The TWEET/POST below is what the user shared (this may BE the contextomy - a cropped/misleading excerpt).
- The TRANSCRIPT is the full source material (the complete video/interview the clip came from).
- The COMMUNITY NOTE is written by fact-checkers responding to the tweet.
- We also provide EXTRACTED CONTEXTOMIES: potential misleading excerpts identified from the transcript.

YOUR TASK:
1. Read the Community Note carefully. What is it claiming?
2. Does the Community Note say the tweet/clip takes something OUT OF CONTEXT from the source material?
3. If yes:
   - Which extracted contextomy (if any) matches what the note is describing?
   - How similar is the note's claim to that contextomy? (0.0 = no match, 1.0 = exact match)
4. If no:
   - The note might be about something else (headline, image, factual error, etc.)

Return ONLY this JSON schema:
{{
  "source": "{source}",
  "url": "{url}",
  "note_claims_contextomy": true/false,
  "best_match_rank": 1 or null,
  "similarity_0to1": 0.0-1.0,
  "match": true/false,
  "what_note_says_is_out_of_context": "brief summary of what the note claims is taken out of context",
  "what_full_context_shows": "brief summary of what the full transcript/source shows",
  "rationale": "1-4 sentences explaining your match decision",
  "note_focus": "quote/clip|headline|image|fact_check|other",
  "missing_or_mismatch_details": "optional - if note describes a contextomy not in our list, explain"
}}

If the note is NOT about contextomy (e.g., it's about a factual error, image, headline), set:
- "note_claims_contextomy": false
- "match": false
- "best_match_rank": null
- "similarity_0to1": 0.0

---

TWEET/POST (this is what was shared - may contain the cropped/misleading clip):
{tweet_trim if tweet_trim else "[EMPTY - no tweet text available]"}

COMMUNITY NOTE (fact-checker response):
{note_trim}

FULL TRANSCRIPT (source material, numbered lines):
{transcript_trim if transcript_trim else "[EMPTY]"}

EXTRACTED CONTEXTOMIES (potential misleading excerpts from transcript):
{json.dumps(extracted_contextomies, ensure_ascii=False)[:30000]}
""".strip()

        result, raw, err = self._call_openai_json(system, user, max_tokens=800)

        if result is None:
            result = {
                "source": source,
                "url": url,
                "note_claims_contextomy": None,
                "match": False,
                "best_match_rank": None,
                "similarity_0to1": 0.0,
                "rationale": f"GPT error: {err}",
                "note_focus": "other",
            }

        self.match_cache[cache_key] = result
        self._save_cache("match", self.match_cache)
        return result, raw, err
