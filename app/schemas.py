"""The data model.

Chunk is the atom that flows through ingestion, retrieval and citation. Note the
`domain` field — it is what makes one vector collection behave like three
separate knowledge bases, because every specialist searches with a filter on it.
"""

from typing import Any, Optional

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """One retrievable passage from one article."""

    id: str
    text: str
    domain: str          # football | padel | animals — the routing key
    article: str         # "Offside (association football)"
    section: str         # "Offside > Interfering with an opponent"
    url: str
    chunk_index: int
    token_count: int


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float


class Citation(BaseModel):
    domain: str
    article: str
    section: str
    url: str
    # Cosine similarity when the passage came from a search. None when the agent
    # read the whole article directly — there is no query to be similar to, and
    # inventing a number there would be a lie the UI would faithfully render.
    score: float | None = None


class AgentStep(BaseModel):
    """One turn of an agent loop. `agent` names which agent took the turn, so a
    nested run (orchestrator delegating to a specialist) stays readable."""

    agent: str
    step: int
    thought: Optional[str] = None
    tool: Optional[str] = None
    tool_input: Optional[dict[str, Any]] = None
    observation: Optional[str] = None
    is_final: bool = False


class SpecialistResult(BaseModel):
    """What one expert agent hands back to the orchestrator."""

    domain: str
    answer: str
    answered: bool               # did its own corpus support an answer?
    citations: list[Citation] = []
    steps: list[AgentStep] = []
    searches: list[str] = []     # every query it actually ran, for the trace
    model_calls: int = 0


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    question: str
    answer: str
    consulted: list[str] = []        # domain ids the orchestrator delegated to
    citations: list[Citation] = []
    answered: bool                   # False when nothing in the corpus supported it
    steps: list[AgentStep] = []      # orchestrator + specialist turns, in order
    latency_ms: int = 0
    model_calls: int = 0
    trace_id: Optional[str] = None
