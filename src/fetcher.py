"""Resilient async RSS news fetcher with retry, deduplication, and time filtering."""

from __future__ import annotations

import asyncio
import calendar
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import feedparser
import httpx
from bs4 import BeautifulSoup
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


@dataclass
class NewsItem:
    category: str
    source: str
    title: str
    summary: str
    link: str
    published_at: datetime | None = None

    def to_markdown(self) -> str:
        ts = (
            self.published_at.strftime("%Y-%m-%d %H:%M UTC")
            if self.published_at
            else "Recent"
        )
        return (
            f"### [{self.source}] {self.title}\n"
            f"- **Category:** {self.category} | **Published:** {ts}\n"
            f"- **Link:** {self.link}\n"
            f"- **Summary:** {self.summary}\n"
        )


def _clean_html(raw: str, max_chars: int = 500) -> str:
    if not raw:
        return ""
    soup = BeautifulSoup(raw, "html.parser")
    text = soup.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        text = text[: max_chars - 3].rsplit(" ", 1)[0] + "..."
    return text


def _parse_entry_time(entry: Any) -> datetime | None:
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed:
        try:
            return datetime.fromtimestamp(calendar.timegm(parsed), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    return None


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((httpx.HTTPError, asyncio.TimeoutError)),
)
async def _fetch_feed_xml(client: httpx.AsyncClient, url: str) -> str:
    resp = await client.get(url, follow_redirects=True)
    resp.raise_for_status()
    return resp.text


async def _fetch_single_feed(
    client: httpx.AsyncClient,
    category: str,
    feed_cfg: dict[str, Any],
    cutoff: datetime,
) -> list[NewsItem]:
    name = feed_cfg["name"]
    url = feed_cfg["url"]
    max_items = int(feed_cfg.get("max_items", 5))

    try:
        xml_text = await _fetch_feed_xml(client, url)
    except Exception as exc:
        logger.warning("Failed to fetch RSS '%s' (%s): %s", name, url, exc)
        return []

    parsed = feedparser.parse(xml_text)
    if not parsed.entries:
        logger.warning("RSS '%s' returned 0 entries.", name)
        return []

    items: list[NewsItem] = []
    fallback_items: list[NewsItem] = []

    for entry in parsed.entries:
        title = _clean_html(entry.get("title", ""), max_chars=220)
        if not title:
            continue
        link = entry.get("link", "").strip()
        raw_summary = (
            entry.get("summary")
            or entry.get("description")
            or (entry.get("content", [{}])[0].get("value", "") if entry.get("content") else "")
        )
        summary = _clean_html(raw_summary, max_chars=450)
        published_at = _parse_entry_time(entry)

        item = NewsItem(
            category=category,
            source=name,
            title=title,
            summary=summary or title,
            link=link,
            published_at=published_at,
        )

        # Keep items within cutoff window; keep a small fallback list if timestamps are missing/older
        if published_at is None or published_at >= cutoff:
            items.append(item)
            if len(items) >= max_items:
                break
        elif len(fallback_items) < max(2, max_items // 2):
            fallback_items.append(item)

    if not items and fallback_items:
        logger.info("RSS '%s' had no items within cutoff; using %d recent fallback items.", name, len(fallback_items))
        return fallback_items

    return items


async def fetch_news_for_categories(
    rss_config: dict[str, list[dict[str, Any]]],
    categories: list[str],
    max_age_hours: int = 36,
    timeout_seconds: float = 15.0,
) -> list[NewsItem]:
    """Fetch, merge, and deduplicate RSS items across the requested categories."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=max_age_hours)
    tasks = []

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_seconds),
        headers={"User-Agent": USER_AGENT},
    ) as client:
        for cat in categories:
            feeds = rss_config.get(cat, [])
            for feed_cfg in feeds:
                tasks.append(_fetch_single_feed(client, cat, feed_cfg, cutoff))

        results = await asyncio.gather(*tasks, return_exceptions=True)

    seen_titles: set[str] = set()
    all_items: list[NewsItem] = []

    for res in results:
        if isinstance(res, Exception):
            logger.warning("Unexpected error in RSS task: %s", res)
            continue
        for item in res:
            norm_title = re.sub(r"\W+", "", item.title.lower())
            if norm_title in seen_titles:
                continue
            seen_titles.add(norm_title)
            all_items.append(item)

    # Sort newest first (items without timestamp go after timestamped ones)
    all_items.sort(
        key=lambda x: x.published_at or datetime(1970, 1, 1, tzinfo=timezone.utc),
        reverse=True,
    )
    logger.info("Fetched %d unique news items across categories %s.", len(all_items), categories)
    return all_items


def format_news_digest(items: list[NewsItem], max_items_per_cat: int = 12) -> str:
    """Format fetched news items into a clean Markdown digest for LLM & NotebookLM."""
    if not items:
        return "_Không lấy được tin RSS nào trong chu kỳ này. Hãy dựa trên các chủ đề công nghệ và kỹ thuật nổi bật gần đây._"

    grouped: dict[str, list[NewsItem]] = {}
    for item in items:
        grouped.setdefault(item.category, []).append(item)

    parts: list[str] = []
    for cat, cat_items in grouped.items():
        parts.append(f"## Category: {cat}\n")
        for item in cat_items[:max_items_per_cat]:
            parts.append(item.to_markdown())
    return "\n".join(parts)


# --- Deep Content Extraction (Full Web Articles + YouTube Transcripts) ---

_YOUTUBE_ID_RE = re.compile(
    r"(?:youtube\.com/(?:watch\?.*?v=|shorts/|live/|embed/)|youtu\.be/)([A-Za-z0-9_-]{11})"
)


@dataclass
class ExtractedDocument:
    url: str
    title: str
    source_type: str  # "article" | "youtube"
    content: str


def extract_youtube_video_id(url: str) -> str | None:
    """Extract 11-char YouTube video ID from standard watch/short/live/youtu.be URLs."""
    m = _YOUTUBE_ID_RE.search(url or "")
    return m.group(1) if m else None


def _truncate_clean(text: str, max_chars: int) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rsplit(" ", 1)[0] + "..."


def _fetch_youtube_transcript_sync(video_id: str, max_chars: int = 4500) -> str:
    """Fetch YouTube transcript (prefers Vietnamese or English) via youtube-transcript-api."""
    from youtube_transcript_api import YouTubeTranscriptApi

    langs = ["vi", "en", "en-US", "en-GB"]
    snippets = None
    try:
        api = YouTubeTranscriptApi()
        if hasattr(api, "fetch"):
            fetched = api.fetch(video_id, languages=langs)
            snippets = [getattr(s, "text", "") for s in fetched]
        else:
            raw = YouTubeTranscriptApi.get_transcript(video_id, languages=langs)
            snippets = [s.get("text", "") for s in raw]
    except Exception as exc:
        logger.warning("Could not fetch YouTube transcript for %s: %s", video_id, exc)
        return ""

    joined = re.sub(r"\s+", " ", " ".join(snippets or [])).strip()
    return _truncate_clean(joined, max_chars)


def _extract_article_from_html(html: str, url: str, max_chars: int = 3500) -> tuple[str, str]:
    """Extract clean article title and body text using trafilatura (with BeautifulSoup fallback)."""
    title = ""
    text = ""
    try:
        import trafilatura

        meta = trafilatura.extract_metadata(html, default_url=url)
        if meta and getattr(meta, "title", None):
            title = str(meta.title).strip()
        extracted = trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            include_tables=True,
            favor_precision=True,
        )
        if extracted:
            text = extracted.strip()
    except Exception as exc:
        logger.debug("trafilatura failed for %s: %s", url, exc)

    if not text or not title:
        soup = BeautifulSoup(html, "html.parser")
        if not title and soup.title and soup.title.string:
            title = soup.title.string.strip()
        if not text:
            container = soup.find("article") or soup.find("main") or soup.body
            if container:
                paras = [
                    p.get_text(" ", strip=True)
                    for p in container.find_all(["p", "h2", "h3", "li"])
                    if len(p.get_text(" ", strip=True)) > 35
                ]
                text = "\n\n".join(paras)

    return title or url, _truncate_clean(text, max_chars)


async def _fetch_single_url_content(
    client: httpx.AsyncClient,
    url: str,
    max_chars: int = 3500,
) -> ExtractedDocument | None:
    clean_url = (url or "").strip()
    if not clean_url or not clean_url.startswith(("http://", "https://")):
        return None

    yt_id = extract_youtube_video_id(clean_url)
    if yt_id:
        transcript = await asyncio.to_thread(_fetch_youtube_transcript_sync, yt_id, max_chars)
        if not transcript:
            return None
        return ExtractedDocument(
            url=clean_url,
            title=f"YouTube Video ({yt_id})",
            source_type="youtube",
            content=transcript,
        )

    try:
        resp = await client.get(clean_url, follow_redirects=True)
        resp.raise_for_status()
        ctype = (resp.headers.get("content-type") or "").lower()
        if "text/html" not in ctype and "application/xhtml" not in ctype and "text/plain" not in ctype:
            return None
        html = resp.text
    except Exception as exc:
        logger.warning("Failed to fetch full article '%s': %s", clean_url, exc)
        return None

    title, body = await asyncio.to_thread(_extract_article_from_html, html, clean_url, max_chars)
    if len(body) < 180:
        return None
    return ExtractedDocument(
        url=clean_url,
        title=title,
        source_type="article",
        content=body,
    )


async def fetch_urls_content(
    urls: list[str],
    max_chars_per_url: int = 3500,
    timeout_seconds: float = 12.0,
    max_urls: int = 7,
) -> list[ExtractedDocument]:
    """Fetch full clean article text or YouTube transcripts concurrently (gracefully skips failures)."""
    unique_urls: list[str] = []
    seen: set[str] = set()
    for u in urls:
        u_clean = (u or "").strip()
        if u_clean and u_clean not in seen:
            seen.add(u_clean)
            unique_urls.append(u_clean)
        if len(unique_urls) >= max_urls:
            break

    if not unique_urls:
        return []

    browser_headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9,vi;q=0.8",
    }

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_seconds),
        headers=browser_headers,
    ) as client:
        results = await asyncio.gather(
            *[_fetch_single_url_content(client, u, max_chars=max_chars_per_url) for u in unique_urls],
            return_exceptions=True,
        )

    docs: list[ExtractedDocument] = []
    for res in results:
        if isinstance(res, ExtractedDocument):
            docs.append(res)
    logger.info("Extracted deep content from %d/%d URLs.", len(docs), len(unique_urls))
    return docs


def format_extracted_documents(docs: list[ExtractedDocument]) -> str:
    """Format extracted full articles & YouTube transcripts into Markdown grounding material."""
    if not docs:
        return ""
    parts: list[str] = []
    for i, doc in enumerate(docs, 1):
        label = "YouTube Transcript" if doc.source_type == "youtube" else "Full Article"
        parts.append(
            f"### [{label} #{i}] {doc.title}\n"
            f"- **URL:** {doc.url}\n\n"
            f"{doc.content}\n"
        )
    return "\n---\n\n".join(parts)
