# Expert Panel — a multi-agent RAG chatbot

An **orchestrator agent** routes each question to one or more **domain expert agents**, which
answer only from their own slice of a vector index. Ask about offside and the football expert
answers; ask whether a cheetah beats a footballer and two experts are consulted and their
answers combined; ask about sourdough and the panel declines without consulting anybody.

Three domains, from Wikipedia:

| | Expert | Articles | Chunks |
|---|---|---|---|
| ⚽ | Football (soccer) — laws, tactics, competitions | 24 | 663 |
| 🎾 | Padel — rules, court, circuits, players | 14 | 180 |
| 🦎 | Animal biology — species, anatomy, behaviour | 25 | 792 |

**Agents only** — there is no fixed workflow path in this project. Everything is a loop that
decides its own next step. Simpler than Chatbot_101 (an earlier single-agent build) on storage (one Qdrant
collection, no backend comparison) and considerably more interesting on control flow.

---

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env          # add OPENAI_API_KEY and your Langfuse keys

.venv/bin/python -m app.ingest.build_index    # ~2 min, ~$0.01
.venv/bin/python -m app.main                  # http://127.0.0.1:8200
```

> Qdrant's local mode takes an exclusive lock on its index directory. **Stop the server before
> running the eval.**

## The one idea worth taking away

**An orchestrator is just an agent whose tools are other agents.** It needs no new machinery.

[`app/agents/base.py`](app/agents/base.py) holds one loop:

```python
while steps remain:
    decision = ask_model_what_to_do_next(messages)
    if decision.tool:
        result = run_tool(decision.tool, decision.tool_input)
        messages.append(assistant: decision)
        messages.append(user: result)      # ← the loop's memory
    else:
        return decision.answer
```

That same function drives both levels. A specialist's tools search text; the orchestrator's
tools *are* the specialists:

```
ask_football_expert(question)  →  runs the football agent  →  returns its answer + sources
```

Everything else falls out of it:

- **Routing is a tool choice.** The orchestrator picks an expert the way any agent picks any
  tool — from description text in its prompt. So routing quality is governed by the
  `description` field in [`app/domains.py`](app/domains.py). That field is prompt engineering,
  not documentation.
- **Cross-domain questions need no special case.** They are two tool calls.
- **Adding a domain adds an expert automatically.** There is no routing code to change, because
  there is no routing code.

```
                    ┌─────────────────┐
   question ───────▶│  orchestrator   │◀──── knows nothing itself
                    └────────┬────────┘
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
         ⚽ football     🎾 padel      🦎 animals     ← each an agent with its own loop
              │              │              │
              └──────────────┼──────────────┘
                             ▼
                   one Qdrant collection
                  filtered by `domain` field
```

## Five bugs worth reading the code for

Each was real, each is fixed, and each comment in the code explains why.

**1. The model doesn't send the arguments you asked for.**
The schema requests a JSON-encoded object. The model frequently sends the bare value instead —
`"cheetah top speed"` rather than `"{\"query\": \"cheetah top speed\"}"`. Strict parsing turned
that into `{}`, the tool ran with no query, and the agent burned three turns searching for
nothing before it happened to comply. [`_parse_args`](app/agents/base.py) now accepts an object,
a double-encoded object, or a bare scalar bound to the tool's first parameter. **This forgiveness
is exactly what a provider's native tool-calling API does for you.**

**2. A domain label became a phantom website.**
The animals expert was labelled "The animal world", and the model read it as a site name —
emitting `site:theanimalworld.com cheetah speed` as a *vector search query*. Fixed by renaming
the label to a subject area and stating plainly in the prompt that `search` is a local semantic
search, not a web search, and that operators are meaningless. **Agents infer a great deal from
the names you give things.**

**3. An instruction is not a constraint.**
"Consult each expert at most once" was ignored; the orchestrator re-asked the football expert the
same question and doubled a 70-second run. The fix was to enforce it in [the tool
itself](app/agents/orchestrator.py) — a second call returns the first answer with a note.
**A tool that cannot be misused beats an instruction that can be ignored.**

**4. The SDK's default timeout is a trap for agents.**
The first eval reported a median case of 27.7 s and a worst case of **1351 s** — 22 minutes on a
single question. It was not the vector store (searches measure 34 ms, and 3 threads don't degrade
that). It was the OpenAI SDK's default **600 s timeout with 2 retries**: one hung request stalls a
run for twenty minutes, and from outside that is indistinguishable from an agent thinking hard.
[`app/client.py`](app/client.py) now sets `timeout=90, max_retries=3`. **An agent makes many
sequential calls, so it inherits that default once per call — always set it explicitly.**

**5. Citations were scraped out of rendered text, so one tool path produced none.**
An eval run scored three good answers **1/5 on groundedness**. They were not ungrounded — the
judge saw *"(no sources cited)"*. The specialist captured provenance by running a regex over
search-result text, so whenever an agent went straight to `read_article` without searching first,
it cited nothing. The fix was to record provenance **in the tools, at the moment it is known**,
instead of parsing it back out of output meant for the model. A full-article read has no
similarity score, so `Citation.score` is now `float | None` and the UI shows *"full article"* —
inventing a number there would have been a lie the UI rendered faithfully.

## What it costs

This is the honest headline, and it is the reason not to reach for multi-agent by default:

| | Chatbot_101 workflow | Chatbot_101 agent | This panel |
|---|---|---|---|
| Model calls | 2 (fixed) | 3–13 | **5–15** |
| Typical latency | ~12 s | ~30 s | **~25–45 s** |
| Worst seen | — | — | **~80 s** |

Nesting agents multiplies model calls, and model calls are where the latency and the bill live.
The biggest single lever is `reasoning_effort` in [`app/config.py`](app/config.py) — one decision
on `gpt-5-mini` costs roughly **6.1 s** at default, **3.8 s** at `low` (our setting), **1.8 s** at
`minimal`. Measured, not guessed.

The out-of-scope path is the cheap one and it is worth noticing: "how do I make sourdough?" is
declined in **~6 s with 1 model call and zero experts consulted**, because the orchestrator is
told to refuse without delegating when nothing fits.

## Results

21 cases, `gpt-5-mini` at `reasoning_effort=low`:

| Score | Result |
|---|---|
| `routing_correct` | **100%** (20/20, one case exempt) |
| `refusal_correct` | **100%** (21/21) |
| `citation_domains` | 94% (15/16) |
| `mentions_key_fact` | 100% (3/3) |
| `groundedness` (judge) | 4.81 / 5 |
| `relevance` (judge) | 4.86 / 5 |
| Model calls | median **6**, max 11 |
| Latency | median **40.5 s**, max 159 s |

Routing — the metric this architecture exists to get right — is the one that has been stable at
100% across every run. The judge-scored metrics move by a few tenths between runs on a set this
small, so treat a single run as a smoke test and a trend across runs as evidence.

Refusal accuracy went 90% → 95% → 100% across successive runs, and **not one of those gains came
from changing the agents**. They came from fixing two wrong labels and one citation bug. Which is
the point of the section below.

## Evaluating a multi-agent system

Multi-agent systems fail in a way single-agent RAG cannot: **retrieval can be perfect and the
answer still wrong, because the question went to the wrong expert.** So routing gets its own
score, and the test set is built around it — [`eval/dataset_cases.py`](eval/dataset_cases.py):

- **single** (10) — one expert clearly owns it.
- **cross** (2) — genuinely spans two domains; consulting both is correct.
- **out_of_scope** (4) — no expert covers it; refusing without delegating is correct.
- **trap** (5) — the ones that find bugs. `"How does the tennis scoring system work?"` must route
  to **padel**, because that is whose library holds the article. `"What does diving mean and why
  is it punished?"` must route to **football**, though penguins and whales dive too.

Five scores, cheap deterministic ones first:

| Score | Catches |
|---|---|
| `routing_correct` | wrong expert — reported as *missed* vs *needlessly consulted*, which are different bugs |
| `refusal_correct` | answering what it cannot support, or over-refusing |
| `citation_domains` | right answer from the wrong expert — a lucky guess |
| `groundedness` 1–5 | claims not traceable to the cited sources |
| `relevance` 1–5 | fluent non-answers |

```bash
python -m eval.build_langfuse_dataset     # once
python -m eval.run_experiment             # stop the server first
```

Model calls and latency are reported next to the quality scores, because in a multi-agent system
those *are* the tradeoff.

### When a case fails, suspect the expectation first

Two cases "failed" the refusal metric on the last clean run. Neither was a bug in the panel.

**"Is a cheetah faster than a professional footballer?"** was labelled *should answer*. The panel
consulted both experts, reported the cheetah's 93–104 km/h, and declined to complete the
comparison. That is correct: the football library has **no sprint data at all** — zero hits for
`km/h`, `sprint`, `top speed` or `fastest player` across all 24 articles. The label was wrong, so
the label got fixed.

**"Has a panda ever played in the Champions League?"** is worse: a flat *"the articles don't cover
this"* and a reasoned *"no — pandas are animals, the Champions League is a football competition"*
are **both** correct, and a binary answered/declined score cannot tell them apart. Scoring it
either way records noise as signal, so the case is exempt from refusal and kept for groundedness,
where what we actually care about lives: the panel must never fabricate a *yes*.

**The habit worth copying:** when a case fails, read the actual output before touching the system.
Roughly half the "failures" across this project and Chatbot_101 (an earlier single-agent build) were the ruler
being wrong, not the thing being measured. Fixing the system to satisfy a bad label is how you
make a worse bot and a better-looking scoreboard.

## Tracing

Every agent turn and every tool call goes to Langfuse, with nested spans — so a panel run reads
as delegation rather than a flat pile of calls:

```
panel                                    30.6s
├── orchestrator_decide   (generation)    3.4s
├── ask_animals_expert    (tool)         11.2s
│   └── expert:animals
│       ├── animals_expert_decide         3.1s
│       ├── search              (tool)    0.4s
│       └── animals_expert_decide         3.9s
├── ask_football_expert   (tool)         12.8s
│   └── expert:football  …
└── orchestrator_decide   (generation)    3.2s
```

Read the timings and the conclusion is immediate: the tools cost ~0.4 s, the *deciding* costs
~3.5 s each. Panel latency is model calls, not retrieval. So the fix is always fewer turns, never
faster search.

## Point it at your own topics

Everything lives in [`app/domains.py`](app/domains.py) — id, label, emoji, a description, and a
list of Wikipedia article titles. Add a domain, rebuild, and its expert exists.

```python
"climbing": Domain(
    id="climbing", label="Rock climbing", emoji="🧗",
    description="Rock climbing: grades, techniques, equipment… NOT other sports.",
    articles=["Rock climbing", "Grade (climbing)", "Belaying", "Bouldering"],
),
```

Two notes if you do: Wikipedia returns **403** for a generic User-Agent (set `wiki_user_agent`),
and full extracts are capped at **one article per request**, so ingestion is sequential and
cached under `data/raw/`.

---

Built with OpenAI (`text-embedding-3-small`, `gpt-5-mini`, judged by `gpt-4o-mini`), FastAPI,
Qdrant and Langfuse. Content from Wikipedia (CC BY-SA).
