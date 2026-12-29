"""Step 2: split article plaintext into retrievable passages.

Wikipedia extracts mark structure with `== Section ==` / `=== Subsection ===`,
so we split on that first and fall back to token-budget splitting only when a
section is still too long. Structure first matters: a section boundary is the
author saying "a new idea starts here", while a fixed character count cuts
sentences in half.

Two details carried over from Chatbot_101 because they measurably help:

  - Overlap (50 tokens). The sentence that answers the question is sometimes the
    one straddling your cut point.
  - Every chunk is embedded with its own breadcrumb prefix, e.g.
    "[animals · Cheetah · Speed]". A passage reading "it can reach 30 m/s in
    three strides" is unfindable alone and unambiguous with the prefix. Here the
    prefix also carries the DOMAIN, which sharpens the separation between three
    corpora sharing one vector space.

Wikipedia-specific: we drop the boilerplate tail sections (References, External
links, Further reading, See also). They are link lists with no prose and they
retrieve badly — dozens of near-identical low-content chunks that crowd out real
answers.
"""

import hashlib
import re
from functools import lru_cache

import tiktoken

from app.config import get_settings
from app.schemas import Chunk

_HEADING = re.compile(r"^(?P<eq>=={1,5})\s*(?P<text>.+?)\s*=+\s*$", re.M)

# Sections that are link lists, not prose. Dropped before chunking.
_SKIP_SECTIONS = {
    "references", "external links", "further reading", "see also",
    "notes", "bibliography", "sources", "citations", "footnotes",
    "explanatory notes", "works cited", "general references",
}


@lru_cache
def _encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoder().encode(text, disallowed_special=()))


def _sections(text: str) -> list[tuple[list[str], str]]:
    """Walk the extract, returning [(heading stack, body)] in document order."""
    out: list[tuple[list[str], str]] = []
    stack: list[tuple[int, str]] = []
    current_body: list[str] = []
    current_path: list[str] = []

    def flush() -> None:
        body = "\n".join(current_body).strip()
        if body:
            out.append((list(current_path), body))

    position = 0
    for match in _HEADING.finditer(text):
        current_body.append(text[position:match.start()])
        flush()
        current_body = []

        level = len(match.group("eq"))
        heading = match.group("text").strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading))
        current_path = [h for _, h in stack]
        position = match.end()

    current_body.append(text[position:])
    flush()
    return out


def _split_by_tokens(text: str, max_tokens: int, overlap: int) -> list[str]:
    """Paragraph-aware splitter for sections that are still too long."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    buffer: list[str] = []
    buffered = 0

    for paragraph in paragraphs:
        size = count_tokens(paragraph)

        if size > max_tokens:                      # one oversized paragraph
            if buffer:
                pieces.append("\n\n".join(buffer))
                buffer, buffered = [], 0
            encoder = _encoder()
            ids = encoder.encode(paragraph, disallowed_special=())
            for start in range(0, len(ids), max_tokens - overlap):
                pieces.append(encoder.decode(ids[start : start + max_tokens]))
            continue

        if buffered + size > max_tokens and buffer:
            pieces.append("\n\n".join(buffer))
            tail, tail_tokens = [], 0
            for previous in reversed(buffer):      # carry overlap forward
                previous_size = count_tokens(previous)
                if tail_tokens + previous_size > overlap:
                    break
                tail.insert(0, previous)
                tail_tokens += previous_size
            buffer, buffered = tail, tail_tokens

        buffer.append(paragraph)
        buffered += size

    if buffer:
        pieces.append("\n\n".join(buffer))
    return pieces


def chunk_article(domain: str, record: dict) -> list[Chunk]:
    settings = get_settings()
    max_tokens = settings.chunk_max_tokens
    overlap = settings.chunk_overlap_tokens

    title = record["title"]
    chunks: list[Chunk] = []

    for path, body in _sections(record["text"]):
        if path and path[0].strip().lower() in _SKIP_SECTIONS:
            continue

        section = " > ".join(path) if path else "Overview"
        pieces = [body] if count_tokens(body) <= max_tokens else _split_by_tokens(body, max_tokens, overlap)

        for piece in pieces:
            if count_tokens(piece) < 20:           # a stub heading is not worth retrieving
                continue

            embedded = f"[{domain} · {title} · {section}]\n\n{piece.strip()}"
            anchor = path[-1].replace(" ", "_") if path else ""
            chunk_id = hashlib.sha256(
                f"{domain}:{title}:{len(chunks)}:{piece[:80]}".encode()
            ).hexdigest()[:16]

            chunks.append(
                Chunk(
                    id=chunk_id,
                    text=embedded,
                    domain=domain,
                    article=title,
                    section=section,
                    url=record["url"] + (f"#{anchor}" if anchor else ""),
                    chunk_index=len(chunks),
                    token_count=count_tokens(embedded),
                )
            )
    return chunks
