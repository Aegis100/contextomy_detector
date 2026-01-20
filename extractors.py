"""
Source content extractors for different platforms.
Each extractor fetches content (transcripts, articles, etc.) from URLs.
"""

from __future__ import annotations

import json
import os
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import requests

# Optional import for YouTube transcripts
try:
    from youtube_transcript_api import YouTubeTranscriptApi
    from youtube_transcript_api._errors import (
        NoTranscriptFound,
        TranscriptsDisabled,
        VideoUnavailable,
    )
    YOUTUBE_TRANSCRIPT_AVAILABLE = True
except ImportError:
    YOUTUBE_TRANSCRIPT_AVAILABLE = False


class BaseExtractor(ABC):
    """Base class for content extractors."""

    name: str = "base"
    requires_api_key: bool = True
    api_key_env_var: str = ""

    def __init__(self, api_key: Optional[str] = None, cache_dir: str = "cache"):
        self.api_key = api_key or os.environ.get(self.api_key_env_var)
        self.cache_dir = cache_dir
        self.cache: Dict[str, Any] = {}
        self._load_cache()

    def _cache_path(self) -> str:
        return os.path.join(self.cache_dir, f"{self.name}_cache.json")

    def _load_cache(self) -> None:
        path = self._cache_path()
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    self.cache = json.load(f)
            except (json.JSONDecodeError, IOError):
                self.cache = {}

    def _save_cache(self) -> None:
        os.makedirs(self.cache_dir, exist_ok=True)
        path = self._cache_path()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, indent=2, ensure_ascii=False)

    def is_available(self) -> bool:
        """Check if this extractor can be used (API key present if required)."""
        if not self.requires_api_key:
            return True
        return bool(self.api_key)

    @abstractmethod
    def matches_url(self, url: str) -> bool:
        """Check if this extractor handles the given URL."""
        pass

    @abstractmethod
    def extract(self, url: str) -> Dict[str, Any]:
        """
        Extract content from URL.
        Returns dict with keys: title, text, error, metadata
        """
        pass


class YouTubeExtractor(BaseExtractor):
    """Extract YouTube video transcripts."""

    name = "youtube"
    requires_api_key = True
    api_key_env_var = "YOUTUBE_API_KEY"

    def __init__(self, api_key: Optional[str] = None, cache_dir: str = "cache"):
        super().__init__(api_key, cache_dir)
        if YOUTUBE_TRANSCRIPT_AVAILABLE:
            self.transcript_api = YouTubeTranscriptApi()
        else:
            self.transcript_api = None

    def matches_url(self, url: str) -> bool:
        return "youtube.com" in url.lower() or "youtu.be" in url.lower()

    def _extract_video_id(self, url: str) -> Optional[str]:
        try:
            parsed = urlparse(url)
            if "youtu.be" in parsed.netloc:
                return parsed.path.lstrip("/").split("?")[0]
            if "youtube.com" in parsed.netloc:
                if parsed.path == "/watch":
                    qs = parse_qs(parsed.query)
                    if "v" in qs:
                        return qs["v"][0]
                if parsed.path.startswith(("/shorts/", "/embed/", "/v/")):
                    return parsed.path.split("/")[2].split("?")[0]
            return None
        except Exception:
            return None

    def _get_video_metadata(self, video_id: str) -> Dict[str, Any]:
        """Fetch video metadata via YouTube Data API."""
        cache_key = f"meta:{video_id}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        if not self.api_key:
            return {"error": "YOUTUBE_API_KEY not set", "title": None, "description": None}

        api_url = "https://www.googleapis.com/youtube/v3/videos"
        params = {
            "key": self.api_key,
            "id": video_id,
            "part": "snippet,contentDetails",
        }

        try:
            resp = requests.get(api_url, params=params, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                if data.get("items"):
                    item = data["items"][0]
                    snippet = item.get("snippet", {})
                    result = {
                        "error": None,
                        "title": snippet.get("title"),
                        "description": snippet.get("description"),
                        "channel": snippet.get("channelTitle"),
                    }
                else:
                    result = {"error": "Video not found", "title": None, "description": None}
            else:
                result = {"error": f"API error: {resp.status_code}", "title": None, "description": None}
        except Exception as e:
            result = {"error": str(e), "title": None, "description": None}

        self.cache[cache_key] = result
        self._save_cache()
        return result

    def _get_transcript(self, video_id: str) -> Dict[str, Any]:
        """Fetch video transcript."""
        cache_key = f"transcript:{video_id}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        if not self.transcript_api:
            return {"error": "youtube-transcript-api not installed", "transcript": None}

        try:
            transcript_data = self.transcript_api.fetch(video_id, languages=["en", "en-US", "en-GB"])
            full_text = " ".join([entry.text for entry in transcript_data])
            result = {"error": None, "transcript": full_text}
        except TranscriptsDisabled:
            result = {"error": "Transcripts disabled", "transcript": None}
        except VideoUnavailable:
            result = {"error": "Video unavailable", "transcript": None}
        except NoTranscriptFound:
            result = {"error": "No transcript found", "transcript": None}
        except Exception as e:
            result = {"error": str(e)[:100], "transcript": None}

        self.cache[cache_key] = result
        self._save_cache()
        return result

    def extract(self, url: str) -> Dict[str, Any]:
        video_id = self._extract_video_id(url)
        if not video_id:
            return {"title": None, "text": None, "error": "Could not extract video ID", "metadata": {}}

        meta = self._get_video_metadata(video_id)
        transcript = self._get_transcript(video_id)

        # Prefer transcript; fall back to description
        text = transcript.get("transcript") or meta.get("description") or ""
        if len(text) > 50000:
            text = text[:50000] + "...[TRUNCATED]"

        return {
            "title": meta.get("title"),
            "text": text,
            "error": transcript.get("error") or meta.get("error"),
            "metadata": {
                "video_id": video_id,
                "channel": meta.get("channel"),
                "has_transcript": bool(transcript.get("transcript")),
            },
        }


class GuardianExtractor(BaseExtractor):
    """Extract Guardian article content."""

    name = "guardian"
    requires_api_key = True
    api_key_env_var = "GUARDIAN_API_KEY"

    def matches_url(self, url: str) -> bool:
        return "theguardian.com" in url.lower()

    def extract(self, url: str) -> Dict[str, Any]:
        cache_key = url
        if cache_key in self.cache:
            return self.cache[cache_key]

        if not self.api_key:
            return {"title": None, "text": None, "error": "GUARDIAN_API_KEY not set", "metadata": {}}

        api_url = "https://content.guardianapis.com/search"
        # Extract article path for search
        parsed = urlparse(url)
        path = parsed.path.strip("/")

        params = {
            "api-key": self.api_key,
            "show-fields": "headline,bodyText,trailText",
            "page-size": 1,
        }

        # Try direct path lookup first
        try:
            direct_url = f"https://content.guardianapis.com/{path}"
            params_direct = {"api-key": self.api_key, "show-fields": "headline,bodyText,trailText"}
            resp = requests.get(direct_url, params=params_direct, timeout=30)

            if resp.status_code == 200:
                data = resp.json()
                content = data.get("response", {}).get("content", {})
                if content:
                    fields = content.get("fields", {})
                    result = {
                        "title": fields.get("headline"),
                        "text": fields.get("bodyText", ""),
                        "error": None,
                        "metadata": {"web_url": content.get("webUrl")},
                    }
                    self.cache[cache_key] = result
                    self._save_cache()
                    return result
        except Exception:
            pass

        # Fallback: search by keywords from path
        keywords = " ".join(path.split("/")[-1].split("-")[:5])
        params["q"] = keywords

        try:
            resp = requests.get(api_url, params=params, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                results = data.get("response", {}).get("results", [])
                if results:
                    item = results[0]
                    fields = item.get("fields", {})
                    result = {
                        "title": fields.get("headline"),
                        "text": fields.get("bodyText", ""),
                        "error": None,
                        "metadata": {"web_url": item.get("webUrl")},
                    }
                else:
                    result = {"title": None, "text": None, "error": "Article not found", "metadata": {}}
            else:
                result = {"title": None, "text": None, "error": f"API error: {resp.status_code}", "metadata": {}}
        except Exception as e:
            result = {"title": None, "text": None, "error": str(e), "metadata": {}}

        self.cache[cache_key] = result
        self._save_cache()
        return result


class NYTExtractor(BaseExtractor):
    """Extract NYT article content."""

    name = "nyt"
    requires_api_key = True
    api_key_env_var = "NYT_API_KEY"

    def matches_url(self, url: str) -> bool:
        return "nytimes.com" in url.lower()

    def extract(self, url: str) -> Dict[str, Any]:
        cache_key = url
        if cache_key in self.cache:
            return self.cache[cache_key]

        if not self.api_key:
            return {"title": None, "text": None, "error": "NYT_API_KEY not set", "metadata": {}}

        # Extract keywords from URL path for search
        parsed = urlparse(url)
        path_parts = [p for p in parsed.path.split("/") if p and not p.isdigit() and len(p) > 3]
        keywords = " ".join(path_parts[-3:]).replace("-", " ").replace(".html", "")

        api_url = "https://api.nytimes.com/svc/search/v2/articlesearch.json"
        params = {
            "api-key": self.api_key,
            "q": keywords,
            "sort": "relevance",
        }

        try:
            resp = requests.get(api_url, params=params, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                docs = data.get("response", {}).get("docs", [])
                if docs:
                    doc = docs[0]
                    result = {
                        "title": doc.get("headline", {}).get("main"),
                        "text": doc.get("lead_paragraph") or doc.get("abstract") or "",
                        "error": None,
                        "metadata": {
                            "web_url": doc.get("web_url"),
                            "pub_date": doc.get("pub_date"),
                        },
                    }
                else:
                    result = {"title": None, "text": None, "error": "Article not found", "metadata": {}}
            elif resp.status_code == 429:
                result = {"title": None, "text": None, "error": "Rate limited", "metadata": {}}
            else:
                result = {"title": None, "text": None, "error": f"API error: {resp.status_code}", "metadata": {}}
        except Exception as e:
            result = {"title": None, "text": None, "error": str(e), "metadata": {}}

        self.cache[cache_key] = result
        self._save_cache()
        time.sleep(0.2)  # Rate limiting
        return result


class FactCheckExtractor(BaseExtractor):
    """Extract fact-check claims via Google Fact Check Tools API."""

    name = "factcheck"
    requires_api_key = True
    api_key_env_var = "GOOGLE_FACTCHECK_API_KEY"

    FACTCHECK_DOMAINS = [
        "snopes.com",
        "politifact.com",
        "factcheck.org",
        "fullfact.org",
        "checkyourfact.com",
        "leadstories.com",
    ]

    def matches_url(self, url: str) -> bool:
        url_lower = url.lower()
        return any(domain in url_lower for domain in self.FACTCHECK_DOMAINS)

    def extract(self, url: str) -> Dict[str, Any]:
        cache_key = url
        if cache_key in self.cache:
            return self.cache[cache_key]

        if not self.api_key:
            return {"title": None, "text": None, "error": "GOOGLE_FACTCHECK_API_KEY not set", "metadata": {}}

        # Extract search terms from URL
        parsed = urlparse(url)
        path_parts = parsed.path.strip("/").split("/")
        search_terms = " ".join(p.replace("-", " ") for p in path_parts if len(p) > 3)[:100]

        api_url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
        params = {
            "key": self.api_key,
            "query": search_terms,
            "pageSize": 5,
        }

        try:
            resp = requests.get(api_url, params=params, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                claims = data.get("claims", [])
                if claims:
                    claim = claims[0]
                    review = claim.get("claimReview", [{}])[0]
                    result = {
                        "title": review.get("title"),
                        "text": f"Claim: {claim.get('text', '')} | Rating: {review.get('textualRating', '')}",
                        "error": None,
                        "metadata": {
                            "claim": claim.get("text"),
                            "rating": review.get("textualRating"),
                            "publisher": review.get("publisher", {}).get("name"),
                        },
                    }
                else:
                    result = {"title": None, "text": None, "error": "No fact-check found", "metadata": {}}
            else:
                result = {"title": None, "text": None, "error": f"API error: {resp.status_code}", "metadata": {}}
        except Exception as e:
            result = {"title": None, "text": None, "error": str(e), "metadata": {}}

        self.cache[cache_key] = result
        self._save_cache()
        return result


# Registry of all extractors
EXTRACTORS = {
    "youtube": YouTubeExtractor,
    "guardian": GuardianExtractor,
    "nyt": NYTExtractor,
    "factcheck": FactCheckExtractor,
}


def get_extractor_for_url(url: str, enabled_sources: List[str], cache_dir: str = "cache") -> Optional[BaseExtractor]:
    """Get the appropriate extractor for a URL, if available."""
    for name, cls in EXTRACTORS.items():
        if name not in enabled_sources:
            continue
        extractor = cls(cache_dir=cache_dir)
        if extractor.matches_url(url) and extractor.is_available():
            return extractor
    return None


def extract_urls_from_text(text: str) -> List[str]:
    """Extract all URLs from text."""
    url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]+'
    return re.findall(url_pattern, str(text))
