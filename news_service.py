"""Live International and Indian news retrieval via RSS/Atom feeds."""

from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse, urlunparse
from zoneinfo import ZoneInfo

import requests

DEFAULT_TIMEOUT_SECONDS = 10
IST_TIMEZONE = ZoneInfo("Asia/Kolkata")
USER_AGENT = "WeatherMate-AI/1.0 (weather-news-digest)"

INTERNATIONAL_FEEDS: tuple[tuple[str, str], ...] = (
    ("BBC World", "https://feeds.bbci.co.uk/news/world/rss.xml"),
    ("NPR World", "https://feeds.npr.org/1004/rss.xml"),
    ("Al Jazeera", "https://www.aljazeera.com/xml/rss/all.xml"),
)

INDIAN_FEEDS: tuple[tuple[str, str], ...] = (
    ("The Hindu", "https://www.thehindu.com/news/national/feeder/default.rss"),
    ("NDTV India", "https://feeds.feedburner.com/ndtvnews-india-news"),
    ("Indian Express", "https://indianexpress.com/section/india/feed/"),
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


class NewsError(Exception):
    """Raised when live news fetching fails across all configured sources."""


def _clean_text(raw: str | None, *, max_length: int | None = None) -> str:
    """Strip HTML tags, unescape entities, and normalize whitespace."""
    if not raw:
        return ""
    unescaped = html.unescape(raw)
    stripped = _HTML_TAG_RE.sub(" ", unescaped)
    normalized = _WHITESPACE_RE.sub(" ", stripped).strip()
    if max_length and len(normalized) > max_length:
        cut = normalized[: max_length - 1].rsplit(" ", 1)[0].strip()
        return f"{cut}…" if cut else f"{normalized[: max_length - 1]}…"
    return normalized


def _normalize_url(raw_url: str | None) -> str:
    """Validate and normalize an article URL for deduplication."""
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""
    return urlunparse((parsed.scheme, parsed.netloc.lower(), parsed.path.rstrip("/"), "", "", ""))


def _title_fingerprint(title: str) -> str:
    """Create a normalized fingerprint for headline deduplication."""
    return _NON_ALNUM_RE.sub("", title.lower())


def _format_published_date(raw_date: str | None) -> str:
    """Parse an RSS/Atom date string and format it in Asia/Kolkata."""
    cleaned = (raw_date or "").strip()
    if not cleaned:
        return "Date unavailable"
    try:
        dt = parsedate_to_datetime(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=IST_TIMEZONE)
        return dt.astimezone(IST_TIMEZONE).strftime("%Y-%m-%d %H:%M IST")
    except (TypeError, ValueError):
        pass

    try:
        iso_dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        if iso_dt.tzinfo is None:
            iso_dt = iso_dt.replace(tzinfo=IST_TIMEZONE)
        return iso_dt.astimezone(IST_TIMEZONE).strftime("%Y-%m-%d %H:%M IST")
    except ValueError:
        return cleaned


def _local_tag(tag: str) -> str:
    """Return an XML tag name without namespace prefix."""
    return tag.rsplit("}", 1)[-1].lower() if "}" in tag else tag.lower()


def _child_text(element: ET.Element, *names: str) -> str:
    """Find the first matching child element text by local tag name."""
    target = {name.lower() for name in names}
    for child in element:
        if _local_tag(child.tag) in target and child.text:
            return child.text.strip()
    return ""


def _extract_atom_link(entry: ET.Element) -> str:
    """Extract href from an Atom <link> element."""
    for child in entry:
        if _local_tag(child.tag) == "link":
            href = (child.attrib.get("href") or "").strip()
            rel = (child.attrib.get("rel") or "alternate").lower()
            if href and rel == "alternate":
                return href
            if href:
                return href
    return ""


def parse_feed_xml(xml_bytes: bytes, source_name: str) -> list[dict[str, str]]:
    """Parse RSS 2.0 or Atom XML bytes into normalized article dictionaries."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise NewsError(f"{source_name} returned invalid XML: {exc}") from exc

    root_name = _local_tag(root.tag)
    articles: list[dict[str, str]] = []

    if root_name == "rss":
        channel = next((c for c in root if _local_tag(c.tag) == "channel"), None)
        items = (
            [c for c in channel if _local_tag(c.tag) == "item"]
            if channel is not None
            else []
        )
        for item in items:
            title = _clean_text(_child_text(item, "title"))
            url = _child_text(item, "link").strip()
            summary = _clean_text(
                _child_text(item, "description", "summary", "encoded"),
                max_length=220,
            )
            published = _format_published_date(
                _child_text(item, "pubDate", "published", "updated", "date")
            )
            if title and _normalize_url(url):
                articles.append(
                    {
                        "title": title,
                        "summary": summary or "Summary unavailable from source feed.",
                        "source": source_name,
                        "published": published,
                        "url": url,
                    }
                )
    elif root_name == "feed":
        entries = [c for c in root if _local_tag(c.tag) == "entry"]
        for entry in entries:
            title = _clean_text(_child_text(entry, "title"))
            url = _extract_atom_link(entry) or _child_text(entry, "id")
            summary = _clean_text(
                _child_text(entry, "summary", "content"), max_length=220
            )
            published = _format_published_date(
                _child_text(entry, "published", "updated")
            )
            if title and _normalize_url(url):
                articles.append(
                    {
                        "title": title,
                        "summary": summary or "Summary unavailable from source feed.",
                        "source": source_name,
                        "published": published,
                        "url": url,
                    }
                )
    else:
        raise NewsError(f"{source_name} returned unsupported feed root <{root_name}>.")

    return articles


def _fetch_single_feed(
    source_name: str,
    url: str,
    *,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> list[dict[str, str]]:
    """Download and parse one RSS/Atom feed with timeout and error handling."""
    try:
        response = requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        response.raise_for_status()
    except requests.Timeout as exc:
        raise NewsError(f"{source_name} feed timed out after {timeout}s.") from exc
    except requests.RequestException as exc:
        raise NewsError(f"{source_name} feed request failed: {exc}") from exc

    articles = parse_feed_xml(response.content, source_name)
    if not articles:
        raise NewsError(f"{source_name} feed returned no valid articles.")
    return articles


def _fetch_category_news(
    feeds: tuple[tuple[str, str], ...],
    *,
    limit: int,
    seen_urls: set[str],
    seen_titles: set[str],
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[list[dict[str, str]], list[str]]:
    """Collect up to `limit` unique articles across fallback feeds in priority order."""
    collected: list[dict[str, str]] = []
    errors: list[str] = []

    for source_name, url in feeds:
        if len(collected) >= limit:
            break
        try:
            candidates = _fetch_single_feed(source_name, url, timeout=timeout)
        except NewsError as exc:
            errors.append(str(exc))
            continue

        for article in candidates:
            norm_url = _normalize_url(article["url"])
            fp = _title_fingerprint(article["title"])
            if not norm_url or not fp:
                continue
            if norm_url in seen_urls or fp in seen_titles:
                continue
            seen_urls.add(norm_url)
            seen_titles.add(fp)
            collected.append(article)
            if len(collected) >= limit:
                break

    return collected, errors


def fetch_international_news(
    limit: int = 2,
    *,
    seen_urls: set[str] | None = None,
    seen_titles: set[str] | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[list[dict[str, str]], list[str]]:
    """Fetch the latest unique International news articles."""
    urls = seen_urls if seen_urls is not None else set()
    titles = seen_titles if seen_titles is not None else set()
    return _fetch_category_news(
        INTERNATIONAL_FEEDS,
        limit=limit,
        seen_urls=urls,
        seen_titles=titles,
        timeout=timeout,
    )


def fetch_indian_news(
    limit: int = 2,
    *,
    seen_urls: set[str] | None = None,
    seen_titles: set[str] | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[list[dict[str, str]], list[str]]:
    """Fetch the latest unique Indian news articles."""
    urls = seen_urls if seen_urls is not None else set()
    titles = seen_titles if seen_titles is not None else set()
    return _fetch_category_news(
        INDIAN_FEEDS,
        limit=limit,
        seen_urls=urls,
        seen_titles=titles,
        timeout=timeout,
    )


def fetch_all_news(
    limit_per_category: int = 2,
    *,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Fetch latest unique International and Indian news articles."""
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()

    international, intl_errors = fetch_international_news(
        limit=limit_per_category,
        seen_urls=seen_urls,
        seen_titles=seen_titles,
        timeout=timeout,
    )
    india, india_errors = fetch_indian_news(
        limit=limit_per_category,
        seen_urls=seen_urls,
        seen_titles=seen_titles,
        timeout=timeout,
    )

    errors = intl_errors + india_errors
    if not international and not india:
        detail = "; ".join(errors) if errors else "No feeds reachable."
        raise NewsError(f"Failed to retrieve any news articles: {detail}")

    return {
        "international": international,
        "india": india,
        "errors": errors,
        "fetched_at": datetime.now(IST_TIMEZONE).isoformat(),
    }
