import asyncio
from functools import lru_cache
from fastapi import APIRouter, HTTPException

from app.api.schemas import ChatRequest, ChatResponse, HealthResponse
from app.core.config import get_settings
from app.rag.workflow import build_workflow

router = APIRouter()


@lru_cache(maxsize=1)
def get_workflow():
    """Compile and cache the LangGraph workflow instance."""
    return build_workflow()


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return basic service liveness and configuration status."""
    settings = get_settings()
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        environment=settings.app_env,
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Run the Agentic RAG workflow off the event loop and return a cited answer."""
    workflow = get_workflow()
    try:
        result = await asyncio.to_thread(
            workflow.invoke,
            {"question": request.question},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Workflow execution failed: {exc}") from exc

    documents = result.get("documents", [])
    sources = list(
        dict.fromkeys(
            doc.metadata.get("source", "unknown")
            for doc in documents
            if hasattr(doc, "metadata")
        )
    )
    web_search_needed = bool(result.get("web_search_needed", False))
    route = result.get("route") or ("web_search" if web_search_needed else "internal_kb")

    return ChatResponse(
        answer=result.get("generation", ""),
        sources=sources,
        route=route,
        web_search_needed=web_search_needed,
    )
