from typing import List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="IT support question to answer.")
    user_id: Optional[str] = Field(
        default=None,
        description="Optional employee identifier for audit logging.",
    )


class ChatResponse(BaseModel):
    answer: str
    sources: List[str] = Field(default_factory=list)
    route: str
    web_search_needed: bool
