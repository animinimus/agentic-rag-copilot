import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import get_workflow, router
from app.core.config import get_settings
from app.rag.vectorstore import get_vectorstore
from app.rag.workflow import get_llm

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up singletons on startup before serving requests."""
    await asyncio.to_thread(get_workflow)
    await asyncio.to_thread(get_vectorstore)
    await asyncio.to_thread(get_llm)
    yield


app = FastAPI(title=settings.app_name, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
