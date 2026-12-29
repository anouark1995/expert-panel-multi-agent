from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.agents.orchestrator import run_chat
from app.config import ROOT
from app.corpus import stats
from app.domains import DOMAINS
from app.schemas import ChatRequest, ChatResponse

router = APIRouter()


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.get("/panel")
def panel() -> dict:
    """The expert roster and what each one knows. Drives the UI header."""
    counts = stats()
    return {
        "experts": [
            {
                "id": d.id,
                "label": d.label,
                "emoji": d.emoji,
                "description": d.description,
                **counts.get(d.id, {"articles": 0, "chunks": 0, "tokens": 0}),
            }
            for d in DOMAINS.values()
        ]
    }


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        return run_chat(request.question)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "app" / "ui" / "index.html")
