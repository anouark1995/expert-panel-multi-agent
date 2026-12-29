from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI

from app.router import router
from app.tracing import init_tracing

init_tracing()

app = FastAPI(
    title="Expert Panel",
    description=(
        "A multi-agent RAG chatbot. An orchestrator agent routes each question to one or more "
        "domain expert agents, which answer only from their own slice of the vector index."
    ),
    version="0.1.0",
)

app.include_router(router)


if __name__ == "__main__":
    import uvicorn

    # reload=False: Qdrant's local mode holds an exclusive lock on its index
    # directory, and the reloader's second process would fail to acquire it.
    uvicorn.run("app.main:app", host="127.0.0.1", port=8200, reload=False)
