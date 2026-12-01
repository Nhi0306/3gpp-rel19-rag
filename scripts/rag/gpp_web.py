"""Tim kiem va tai trang 3GPP (best-effort) de gop voi ket qua Qdrant.

Nguon web chi gom cac trang HTML tren www.3gpp.org do Joomla Finder tra ve.
Khong tai/parse ZIP, DOCX hay PDF tai query time.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from config import CFG
from rag.paths import RAG_WEB_CACHE
from rel19.common import log

SEARCH_URL = "https://www.3gpp.org/component/finder/search"
BASE_URL = "https://www.3gpp.org"
ALLOWED_HOSTS = {"www.3gpp.org", "3gpp.org"}
BLOCKED_SUFFIXES = (
    ".zip", ".doc", ".docx", ".pdf", ".xls", ".xlsx", ".ppt", ".pptx",
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".mp4", ".mp3",
)
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 3GPP-RAG/1.0"
)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean(value: object) -> str:
    return " ".join(str(value or "").split())


def _allowed(url: str) -> bool:
    try:
        p = urlparse(url)
    except ValueError:
        return False
    if p.scheme not in ("http", "https"):
        return False
    if p.netloc.lower() not in ALLOWED_HOSTS:
        return False
    if p.path.lower().endswith(BLOCKED_SUFFIXES):
        return False
    return True


def _key(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:32]


def _cache_path(kind: str, key: str) -> Path:
    folder = RAG_WEB_CACHE / kind
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{key}.json"


def _cache_get(kind: str, key: str, ttl: int) -> dict | None:
    path = _cache_path(kind, key)
    try:
        if not path.exists() or time.time() - path.stat().st_mtime > ttl:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _cache_set(kind: str, key: str, data: dict) -> None:
    path = _cache_path(kind, key)
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except Exception as exc:  # noqa: BLE001
        log.debug("không ghi được web cache: %s", exc)


def _published(value: str) -> str:
    return _clean(value)[:10]


_STOPWORDS = {
    "3gpp", "a", "about", "an", "and", "are", "as", "at", "be", "by",
    "decision", "decisions", "details", "did", "do", "does", "for", "from",
    "give", "has", "have", "highlights", "how", "in", "information", "is",
    "it", "key", "latest", "made", "me", "of", "on", "or", "overview",
    "please", "show", "summary", "tell", "that", "the", "these", "this",
    "those", "to", "was", "were", "what", "when", "where", "which", "who",
    "why", "with",
}


def _fallback_query(query: str) -> str:
    """Bo tu dem/dau cau de tang kha nang tim thay tren Finder."""
    q = re.sub(r"[#?!,;:()\[\]{}]+", " ", query)
    words = [w for w in q.split() if w.lower() not in _STOPWORDS]
    return _clean(" ".join(words))[:200]


def _query_terms(query: str) -> list[str]:
    terms = re.findall(r"[a-z0-9][a-z0-9./+-]{2,}", query.lower())
    return [t for t in terms if t not in _STOPWORDS]


def _filter_relevant(items: list[dict], query: str) -> list[dict]:
    terms = _query_terms(query)
    if not terms:
        return items
    nums = [t for t in terms if t.isdigit()]
    words = [t for t in terms if not t.isdigit()]
    kept = []
    for it in items:
        text = f"{it.get('title', '')} {it.get('snippet', '')}".lower()
        if nums and not any(n in text for n in nums):
            continue
        if words and len(words) >= 3:
            if sum(1 for t in words if t in text) < 2:
                continue
        elif words and not any(t in text for t in words):
            continue
        kept.append(it)
    return kept


def search(query: str, limit: int | None = None, meta: dict | None = None) -> list[dict]:
    """Goi Joomla Finder (HTML) va tra ve toi da `limit` ket qua."""
    query = _clean(query)[:300]
    if not query:
        return []
    limit = int(limit or CFG["RAG_WEB_TOP"])
    key = _key("html-v3:" + query.lower())
    cached = _cache_get("search", key, CFG["RAG_WEB_SEARCH_TTL"])
    if cached is not None:
        if meta is not None:
            meta["cached"] = int(meta.get("cached", 0)) + 1
        cached_items = _filter_relevant(cached.get("items") or [], query)
        return cached_items[:limit]

    params = {"q": query, "Itemid": "101"}
    headers = {
        "User-Agent": CFG["RAG_WEB_USER_AGENT"] or USER_AGENT,
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
    }
    try:
        resp = requests.get(
            SEARCH_URL, params=params, headers=headers,
            timeout=(4, CFG["RAG_WEB_SEARCH_TIMEOUT"]),
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.content, "lxml")
    except Exception as exc:  # noqa: BLE001
        log.warning("3GPP web search lỗi (%r): %s", query, exc)
        if meta is not None:
            meta["errors"] = list(meta.get("errors") or []) + [f"search: {exc}"[:180]]
        return []

    items: list[dict] = []
    seen: set[str] = set()
    for li in soup.select("li.result__item"):
        link = li.select_one("a.result__title-link") or li.select_one("a")
        if link is None:
            continue
        title = _clean(link.get_text(" ", strip=True))
        href = _clean(link.get("href"))
        if not title or not href:
            continue
        url = urljoin(BASE_URL, href)
        if not _allowed(url) or url in seen:
            continue
        seen.add(url)
        desc = li.select_one(".result__description")
        date_el = li.select_one("time.result__date")
        items.append({
            "title": title,
            "url": url,
            "snippet": _clean(desc.get_text(" ", strip=True) if desc else "")[:800],
            "published": _published(
                (date_el.get("datetime") if date_el else "") or
                (date_el.get_text(" ", strip=True) if date_el else "")
            ),
        })

    items = _filter_relevant(items, query)[:limit]
    _cache_set("search", key, {"ts": time.time(), "query": query, "items": items})
    log.info("3GPP web search: %d kết quả cho %r", len(items), query)
    if meta is not None:
        meta["results"] = int(meta.get("results", 0)) + len(items)
    return items


def _clean_page_text(text: str) -> str:
    lines: list[str] = []
    for line in str(text or "").splitlines():
        line = _clean(line)
        if not line:
            continue
        if lines and line == lines[-1]:
            continue
        # bo cac dong dieu huong lap lai
        if len(line) < 3:
            continue
        lines.append(line)
    return "\n".join(lines)


def fetch_page(url: str, meta: dict | None = None) -> dict | None:
    """Tai 1 trang HTML 3GPP, tach phan noi dung chinh. Tra None neu loi."""
    if not _allowed(url):
        return None
    key = _key(url)
    cached = _cache_get("page", key, CFG["RAG_WEB_PAGE_TTL"])
    if cached is not None:
        if meta is not None:
            meta["cached"] = int(meta.get("cached", 0)) + 1
        return cached.get("page")

    headers = {
        "User-Agent": CFG["RAG_WEB_USER_AGENT"] or USER_AGENT,
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
    }
    try:
        resp = requests.get(
            url, headers=headers, timeout=(4, CFG["RAG_WEB_FETCH_TIMEOUT"]),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")
        ctype = (resp.headers.get("content-type") or "").lower()
        if ctype and "html" not in ctype:
            raise RuntimeError(f"content-type {ctype}")
        soup = BeautifulSoup(resp.content, "lxml")
    except Exception as exc:  # noqa: BLE001
        log.warning("3GPP fetch lỗi (%s): %s", url, exc)
        if meta is not None:
            meta["errors"] = list(meta.get("errors") or []) + [f"fetch: {exc}"[:180]]
        return None

    for tag in soup([
        "script", "style", "noscript", "svg", "iframe", "form",
        "nav", "header", "footer", "aside",
    ]):
        tag.decompose()
    for tag in soup.select(
        ".breadcrumb, .moduletable, .cookie, .gdpr, .share, .social, "
        ".related, .comments, .pagination, .navbar, .menu"
    ):
        tag.decompose()

    main = (
        soup.select_one("main")
        or soup.select_one(".com-content-article")
        or soup.select_one(".item-page")
        or soup.body
    )
    title = _clean(soup.title.get_text(" ", strip=True)) if soup.title else ""
    text = _clean_page_text(main.get_text("\n", strip=True) if main else "")
    if len(text) < 200 and soup.body is not None:
        text = _clean_page_text(soup.body.get_text("\n", strip=True))
    if not text:
        return None
    text = text[:CFG["RAG_WEB_MAX_CHARS"]]

    page = {
        "url": url,
        "title": title,
        "text": text,
        "retrieved_at": _now(),
    }
    _cache_set("page", key, {"ts": time.time(), "page": page})
    log.info("3GPP fetch: %d ký tự từ %s", len(text), url)
    return page


def _chunks(text: str, size: int, per_page: int) -> list[str]:
    text = str(text or "").strip()
    if not text:
        return []
    size = max(600, int(size))
    if len(text) <= size:
        return [text]
    out: list[str] = []
    step = max(size - 250, 400)
    for start in range(0, len(text), step):
        chunk = text[start:start + size].strip()
        if len(chunk) < 80:
            break
        out.append(chunk)
        if len(out) >= per_page:
            break
    return out


def _hit(item: dict, text: str, rank: int, chunk_index: int,
         retrieved_at: str) -> dict:
    url = item["url"]
    chunk_id = f"web:{_key(url)[:12]}:{chunk_index}"
    score = max(0.30, 0.62 - 0.025 * rank - 0.01 * chunk_index)
    return {
        "id": chunk_id,
        "score": round(score, 4),
        "source": "web",
        "source_type": "web",
        "payload": {
            "id": chunk_id,
            "text": text,
            "title": item.get("title", ""),
            "url": url,
            "retrieved_at": retrieved_at,
            "published": item.get("published", ""),
            "search_rank": rank + 1,
            "chunk_index": chunk_index,
            "spec": "",
            "version": "",
            "section": "",
            "section_path": "",
            "source_type": "web",
        },
    }


def retrieve(queries: list[str] | None = None, question: str = "") -> tuple[list[dict], dict]:
    """Tim web + tai trang, tra ve (hits, meta) de dua vao graph."""
    started = time.time()
    meta: dict = {
        "queries": [], "results": 0, "fetched": 0,
        "cached": 0, "errors": [], "ms": 0,
    }
    if not CFG["RAG_WEB_ENABLED"]:
        meta["ms"] = 0
        return [], meta

    cleaned: list[str] = []
    for q in (queries or []):
        q = _clean(q)
        if q and q.lower() not in {x.lower() for x in cleaned}:
            cleaned.append(q)
    if not cleaned and question:
        cleaned = [_clean(question)]
    if not cleaned:
        meta["ms"] = int((time.time() - started) * 1000)
        return [], meta

    items: list[dict] = []
    for q in cleaned[:CFG["RAG_WEB_MAX_QUERIES"]]:
        meta["queries"].append(q)
        items = search(q, CFG["RAG_WEB_TOP"], meta)
        if not items:
            alt = _fallback_query(q)
            if alt and alt.lower() != q.lower():
                meta["queries"].append(alt)
                items = search(alt, CFG["RAG_WEB_TOP"], meta)
        if items:
            break
    meta["results"] = len(items)
    if not items:
        meta["ms"] = int((time.time() - started) * 1000)
        return [], meta

    pages: dict[str, dict] = {}
    fetch_items = items[:CFG["RAG_WEB_FETCH_TOP"]]
    if fetch_items:
        with ThreadPoolExecutor(max_workers=min(3, len(fetch_items))) as pool:
            futures = {pool.submit(fetch_page, it["url"], meta): it for it in fetch_items}
            for fut in as_completed(futures):
                it = futures[fut]
                try:
                    page = fut.result()
                except Exception as exc:  # noqa: BLE001
                    meta["errors"].append(f"fetch: {exc}"[:180])
                    page = None
                if page:
                    pages[it["url"]] = page
    meta["fetched"] = len(pages)

    hits: list[dict] = []
    for rank, item in enumerate(items):
        page = pages.get(item["url"])
        if page:
            text_chunks = _chunks(
                page.get("text", ""),
                CFG["RAG_WEB_CHUNK_CHARS"],
                CFG["RAG_WEB_CHUNKS_PER_PAGE"],
            )
            retrieved_at = page.get("retrieved_at") or _now()
            if page.get("title"):
                item = {**item, "title": page["title"]}
        else:
            snippet = _clean(item.get("snippet"))
            text_chunks = [snippet] if snippet else []
            retrieved_at = _now()
        for ci, text in enumerate(text_chunks):
            hits.append(_hit(item, text, rank, ci, retrieved_at))
            if len(hits) >= CFG["RAG_WEB_EVIDENCE"]:
                break
        if len(hits) >= CFG["RAG_WEB_EVIDENCE"]:
            break

    meta["ms"] = int((time.time() - started) * 1000)
    log.info(
        "3GPP web: %d query, %d kết quả, %d trang, %d đoạn, %dms",
        len(meta["queries"]), len(items), len(pages), len(hits), meta["ms"],
    )
    return hits, meta
