"""Step 1: pull article plaintext from the Wikipedia API onto local disk.

We ask the API for `explaintext` extracts rather than scraping rendered HTML.
That single parameter removes most of what made Chatbot_101's cleaning step
necessary: no nav bars, no infobox markup, no template directives. What comes
back is prose with section headings marked as `== Heading ==`, which is exactly
the structure the chunker wants.

Two practical constraints, both learned the hard way:

  1. Wikimedia returns 403 for a generic User-Agent. It requires a descriptive
     one identifying the client (see wiki_user_agent in app/config.py).
  2. Full extracts are capped at ONE article per request by Wikipedia's miser
     mode — passing 5 titles returns 4 empty extracts and a continuation token.
     So we fetch sequentially, cache to data/raw/, and sleep briefly between
     calls to stay a polite client.
"""

import json
import time
from pathlib import Path

import httpx

from app.config import RAW_DIR, get_settings
from app.domains import all_articles


def _cache_path(domain: str, title: str) -> Path:
    safe = title.replace("/", "__").replace(" ", "_")
    return RAW_DIR / domain / f"{safe}.json"


def _client() -> httpx.Client:
    settings = get_settings()
    return httpx.Client(
        timeout=httpx.Timeout(45.0),
        headers={"User-Agent": settings.wiki_user_agent, "Accept": "application/json"},
        follow_redirects=True,
    )


def fetch_article(client: httpx.Client, domain: str, title: str) -> dict | None:
    """Fetch one article's plaintext. Returns {title, url, text} or None."""
    cached = _cache_path(domain, title)
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))

    settings = get_settings()
    response = client.get(
        settings.wiki_api,
        params={
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "prop": "extracts",
            "explaintext": 1,
            "redirects": 1,       # follow "Pistol shrimp" -> "Alpheidae"
            "titles": title,
            "inprop": "url",
        },
    )
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing") or not pages[0].get("extract"):
        return None

    page = pages[0]
    record = {
        "title": page["title"],
        "url": "https://en.wikipedia.org/wiki/" + page["title"].replace(" ", "_"),
        "text": page["extract"],
    }
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    time.sleep(settings.wiki_delay)
    return record


def fetch_corpus(limit_per_domain: int | None = None) -> list[tuple[str, dict]]:
    """Fetch every registered article. Returns [(domain_id, record)]."""
    wanted = all_articles()
    if limit_per_domain:
        seen: dict[str, int] = {}
        trimmed = []
        for domain, title in wanted:
            if seen.get(domain, 0) >= limit_per_domain:
                continue
            seen[domain] = seen.get(domain, 0) + 1
            trimmed.append((domain, title))
        wanted = trimmed

    out: list[tuple[str, dict]] = []
    missing: list[str] = []
    with _client() as client:
        for i, (domain, title) in enumerate(wanted, 1):
            record = fetch_article(client, domain, title)
            if record is None:
                missing.append(title)
            else:
                out.append((domain, record))
            if i % 15 == 0:
                print(f"  fetched {i}/{len(wanted)} articles")

    if missing:
        print(f"  WARNING: {len(missing)} articles missing: {', '.join(missing)}")
    return out
