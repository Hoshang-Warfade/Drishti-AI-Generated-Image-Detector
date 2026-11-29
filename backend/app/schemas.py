from typing import Literal

from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    label: Literal["Real", "AI-generated"]
    ai_score: float = Field(ge=0.0, le=1.0)