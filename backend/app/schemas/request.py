from pydantic import BaseModel, Field
from typing import Optional


class FeedbackRequest(BaseModel):
    rating: str = Field(..., pattern="^(up|down)$", description="'up' or 'down'")
    note: Optional[str] = Field(None, max_length=1000)
