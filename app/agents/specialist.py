"""A domain expert agent: one per entry in app/domains.py.

Each specialist is the same loop with the same two tools, differing only in which
domain its tools are locked to. It cannot see the other domains' chunks at all —
the filter is applied inside the tool, not chosen by the model — so "the padel
expert answered from football articles" is structurally impossible rather than
merely discouraged.

Its tools:
  search(query, top_k)  vector search, pre-filtered to this domain
  read_article(title)   the full article, for when a snippet is truncated

Giving it `search` twice over is deliberate. The most common retrieval failure is
vocabulary mismatch — the user's words and the corpus's words don't overlap — and
the cheapest fix is simply to search again with different phrasing. An agent does
that on its own, which is most of why it beats a single fixed retrieval.
"""

from langfuse import get_client, observe, propagate_attributes

from app.agents.base import Tool, run_agent
from app.client import SPECIALIST_MODEL
from app.config import get_settings
from app.corpus import list_articles, read_article, resolve_article
from app.domains import Domain, get_domain
from app.ingest.embed import embed_query
from app.schemas import Citation, SpecialistResult
from app.store import get_store

_PROMPT = """You are the {label} expert. You answer using ONLY the {label} reference articles you
can reach through your tools. You have no other trustworthy source of facts.

Your subject area: {description}

Your library is a fixed, local collection of {article_count} encyclopedia articles: {articles}.

IMPORTANT — how `search` works. It is a semantic (vector) search over the text of those articles
only. It is NOT a web search. So:
- Write queries as plain natural language describing what you want to know, e.g.
  "cheetah acceleration and top speed". Never use web search operators such as site:, quotes,
  AND/OR, or a domain name — they are meaningless here and will make your results worse.
- `query` must never be empty. If you do not know what to search for, search the key nouns of
  the user's question.

How to work:
- Search first, in the user's own words.
- Read the results honestly. If they do not answer the question, search AGAIN with different
  wording — a different phrase, a synonym, the technical term, the everyday term. Two or three
  searches is normal and is the main advantage you have.
- If a passage is clearly relevant but cut off mid-explanation, read_article the article it came
  from to get the surrounding context.
- Stop as soon as you have the figures or facts the question asks for. One or two searches is
  usually enough, and you have only a handful of turns — spending them all on extra searches
  means you answer from a worse position, not a better one. Thoroughness here means citing the
  right passage, not reading every passage.
- If your articles genuinely do not cover the question, say so plainly and set answered=false.
  That is a correct outcome. Never fill the gap from memory — your recollection may be wrong or
  out of date, and the whole point of this system is that answers are traceable to a source.

Your answer will be read by another agent that is combining it with other experts' answers, so:
- Lead with the substance. No preamble, no restating the question.
- Include the specific numbers, names and terms your sources give.
- Quote figures exactly as the articles state them, with their units.
"""

def _make_tools(domain: Domain, sources: dict[str, Citation], searches: list[str]) -> dict[str, Tool]:
    def search(query: str = "", top_k: int = 5) -> str:
        query = (query or "").strip()
        if not query:
            return (
                "Error: `query` was empty. Supply a plain-language query describing what you "
                "want to know, e.g. \"cheetah top speed\"."
            )
        top_k = max(1, min(int(top_k or 5), 8))
        searches.append(query)
        hits = get_store().search(embed_query(query), domain=domain.id, top_k=top_k)
        if not hits:
            return f"No results in the {domain.label} articles for that query."

        # Record provenance HERE, at the moment we know it, rather than parsing
        # it back out of the rendered text later. The earlier version scraped
        # search output with a regex, which silently produced ZERO citations
        # whenever the agent read an article without searching first — the judge
        # then saw "(no sources cited)" and scored a perfectly good answer 1/5.
        for hit in hits:
            sources.setdefault(
                hit.chunk.url,
                Citation(
                    domain=domain.id,
                    article=hit.chunk.article,
                    section=hit.chunk.section,
                    url=hit.chunk.url,
                    score=round(hit.score, 4),
                ),
            )

        settings = get_settings()
        best = hits[0].score
        header = (
            f"(best score {best:.3f} — weak, consider rephrasing)\n\n"
            if best < settings.min_score
            else ""
        )
        return header + "\n\n".join(
            f"[{i}] score={hit.score:.3f} | {hit.chunk.article} — {hit.chunk.section}\n"
            f"   url: {hit.chunk.url}\n{hit.chunk.text}"
            for i, hit in enumerate(hits, 1)
        )

    def read(title: str) -> str:
        text = read_article(domain.id, title)
        if text:
            resolved = resolve_article(domain.id, title)
            if resolved:
                canonical, url = resolved
                sources.setdefault(
                    url,
                    Citation(
                        domain=domain.id, article=canonical,
                        section="full article", url=url, score=None,
                    ),
                )
            return text
        return (
            f"No article titled {title!r} among the {domain.label} articles. "
            f"Available: {', '.join(list_articles(domain.id))}"
        )

    return {
        "search": Tool(
            name="search",
            description=(
                f"Semantic search across the {domain.label} reference articles. Returns passages "
                "with similarity scores and source URLs. Call it again with different wording if "
                "the first results miss — that is the single most effective thing you can do."
            ),
            parameters={"query": "natural-language search query", "top_k": "passages to return (1-8, default 5)"},
            run=search,
        ),
        "list_articles": Tool(
            name="list_articles",
            description=(
                "List every article title in your library. Use it to orient yourself when a "
                "search comes back weak, so you can tell whether the topic exists at all."
            ),
            parameters={},
            run=lambda: ", ".join(list_articles(domain.id)),
        ),
        "read_article": Tool(
            name="read_article",
            description=(
                "Read one full article by title, for when a search snippet is relevant but "
                "truncated. Use the article name shown in a search result."
            ),
            parameters={"title": "article title from a search result, e.g. 'Cheetah'"},
            run=read,
        ),
    }


def ask_specialist(domain_id: str, question: str) -> SpecialistResult:
    """Run one expert agent to an answer. Traced as its own nested span."""
    domain = get_domain(domain_id)
    settings = get_settings()
    titles = list_articles(domain_id)

    # The tools write into these as they run, so provenance is recorded where it
    # is known rather than reconstructed from rendered output afterwards.
    sources: dict[str, Citation] = {}
    searches: list[str] = []
    tools = _make_tools(domain, sources, searches)

    @observe(name=f"expert:{domain_id}")
    def _run() -> SpecialistResult:
        client = get_client()
        with propagate_attributes(tags=[f"domain:{domain_id}"]):
            run = run_agent(
                agent_name=f"{domain_id}_expert",
                model=SPECIALIST_MODEL,
                system_prompt=_PROMPT.format(
                    label=domain.label,
                    description=domain.description,
                    article_count=len(titles),
                    articles=", ".join(titles),
                ),
                question=question,
                tools=tools,
                max_steps=settings.specialist_max_steps,
            )

        # Prefer sources the answer actually names; otherwise the strongest it
        # saw. A full-article read has no score, so it sorts first — the agent
        # chose to read it, which is a stronger signal than any cosine value.
        mentioned = [url for url in sources if url in run.answer]
        chosen = mentioned or sorted(
            sources, key=lambda u: -(sources[u].score if sources[u].score is not None else 1.1)
        )[:3]
        citations = [sources[u] for u in chosen]

        client.update_current_span(
            input=question,
            output=run.answer,
            metadata={
                "domain": domain_id,
                "answered": run.answered,
                "searches": searches,
                "search_count": len(searches),
                "model_calls": run.model_calls,
            },
        )
        return SpecialistResult(
            domain=domain_id,
            answer=run.answer,
            answered=run.answered,
            citations=citations if run.answered else [],
            steps=run.steps,
            searches=searches,
            model_calls=run.model_calls,
        )

    return _run()
