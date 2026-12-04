"""RSS/Atom feed fetching and HTML sanitization service."""

from __future__ import annotations

import html
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from typing import Any

import feedparser

logger = logging.getLogger(__name__)

FEED_FETCH_TIMEOUT_SECONDS = 5.0
MAX_FEED_BYTES = 5 * 1024 * 1024
DEFAULT_USER_AGENT = "SubstackAIWriter/1.0 (+https://github.com/Chaitanyasarkate/substack-writer)"

_BLOCK_TAGS = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "td",
        "th",
        "tr",
        "ul",
    }
)
_IGNORED_TAGS = frozenset({"script", "style", "noscript"})
_WHITESPACE_RE = re.compile(r"\s+")


class _HTMLTextExtractor(HTMLParser):
    """Lightweight stdlib HTML-to-text sanitizer."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._ignore_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_lower = tag.lower()
        if tag_lower in _IGNORED_TAGS:
            self._ignore_depth += 1
            return
        if self._ignore_depth == 0 and tag_lower in _BLOCK_TAGS:
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if tag_lower in _IGNORED_TAGS:
            if self._ignore_depth > 0:
                self._ignore_depth -= 1
            return
        if self._ignore_depth == 0 and tag_lower in _BLOCK_TAGS:
            self._parts.append(" ")

    def handle_data(self, data: str) -> None:
        if self._ignore_depth == 0 and data:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        unescaped = html.unescape(raw)
        return _WHITESPACE_RE.sub(" ", unescaped).strip()


def sanitize_html(raw_html: str | None, max_chars: int | None = None) -> str:
    """Strip HTML tags and normalize whitespace into a clean plain-text snippet."""
    if not raw_html:
        return ""

    extractor = _HTMLTextExtractor()
    extractor.feed(raw_html)
    extractor.close()
    cleaned = extractor.get_text()

    if max_chars is not None and max_chars > 0 and len(cleaned) > max_chars:
        truncated = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")
        if not truncated:
            truncated = cleaned[:max_chars].rstrip()
        return f"{truncated}..."

    return cleaned


def _extract_raw_summary(entry: Any) -> str:
    """Extract the best available summary/content field from a feedparser entry."""
    summary = entry.get("summary") or entry.get("description")
    if isinstance(summary, str) and summary.strip():
        return summary

    contents = entry.get("content")
    if isinstance(contents, list):
        for content_item in contents:
            if isinstance(content_item, dict):
                value = content_item.get("value")
                if isinstance(value, str) and value.strip():
                    return value

    return ""


def _fetch_feed_bytes(url: str, timeout_seconds: float = FEED_FETCH_TIMEOUT_SECONDS) -> bytes:
    """Fetch raw feed bytes with an explicit socket/HTTP timeout."""
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        return response.read(MAX_FEED_BYTES)


def _fetch_single_feed(
    url: str,
    limit_per_feed: int,
    max_snippet_chars: int,
    timeout_seconds: float,
) -> list[dict]:
    """Fetch and sanitize entries from a single RSS/Atom URL."""
    scheme = urllib.parse.urlparse(url).scheme.lower()
    try:
        if scheme in {"http", "https"}:
            raw_payload = _fetch_feed_bytes(url, timeout_seconds=timeout_seconds)
            parsed = feedparser.parse(raw_payload)
        else:
            parsed = feedparser.parse(url)
    except (TimeoutError, urllib.error.URLError, OSError, Exception) as exc:
        logger.warning(
            "Failed to fetch feed %s (timeout=%ss): %s",
            url,
            timeout_seconds,
            exc,
        )
        return []

    entries = parsed.get("entries") or []
    if getattr(parsed, "bozo", False):
        bozo_exc = getattr(parsed, "bozo_exception", None)
        if not entries:
            logger.warning("Skipping invalid/unreachable feed %s: %s", url, bozo_exc)
            return []
        logger.debug("Feed %s parsed with minor XML warning: %s", url, bozo_exc)

    feed_items: list[dict] = []
    for entry in entries[:limit_per_feed]:
        title = sanitize_html(entry.get("title")) or "Untitled"
        link = (entry.get("link") or "").strip()
        raw_summary = _extract_raw_summary(entry)
        snippet = sanitize_html(raw_summary, max_chars=max_snippet_chars)
        feed_items.append(
            {
                "title": title,
                "link": link,
                "snippet": snippet,
            }
        )
    return feed_items


def fetch_feed_items(
    feed_urls: list[str],
    limit_per_feed: int = 5,
    max_snippet_chars: int = 500,
    timeout_seconds: float = FEED_FETCH_TIMEOUT_SECONDS,
) -> list[dict]:
    """Fetch and sanitize recent entries from a list of RSS/Atom feed URLs concurrently.

    Args:
        feed_urls: RSS or Atom feed URLs (e.g., TechCrunch, Hacker News, Substack).
        limit_per_feed: Maximum number of items to keep per feed.
        max_snippet_chars: Maximum character length for each sanitized snippet.
        timeout_seconds: Maximum time in seconds to wait for each external feed.

    Returns:
        A list of dictionaries containing `title`, `link`, and `snippet`.
    """
    if not feed_urls or limit_per_feed <= 0:
        return []

    urls = [raw_url.strip() for raw_url in feed_urls if raw_url and raw_url.strip()]
    if not urls:
        return []

    if len(urls) == 1:
        return _fetch_single_feed(urls[0], limit_per_feed, max_snippet_chars, timeout_seconds)

    items: list[dict] = []
    with ThreadPoolExecutor(max_workers=min(4, len(urls))) as executor:
        futures = [
            executor.submit(
                _fetch_single_feed,
                url,
                limit_per_feed,
                max_snippet_chars,
                timeout_seconds,
            )
            for url in urls
        ]
        for future in futures:
            items.extend(future.result())

    return items
