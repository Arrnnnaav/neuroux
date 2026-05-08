from __future__ import annotations
from datetime import datetime
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class MediaType(str, Enum):
    video = "video"
    audio = "audio"
    text = "text"


class BrainRegion(BaseModel):
    id: str
    label: str
    activation: float            # 0.0–1.0
    dominant_modality: str
    description: str = ""


class UXMetrics(BaseModel):
    attention_score: float       # 0–100
    engagement_score: float      # 0–100
    cognitive_load: float        # 0–100
    emotional_valence: float     # -1 to 1
    memorability_score: float    # 0–100
    addiction_score: float       # 0–100
    overall_neuro_score: float   # 0–100


class TimelinePoint(BaseModel):
    timestamp_s: float
    attention: float
    engagement: float
    emotional_valence: float


class AnalysisResult(BaseModel):
    id: str
    media_type: MediaType
    brain_regions: List[BrainRegion]
    metrics: UXMetrics
    timeline: Optional[List[TimelinePoint]] = None
    processing_time_ms: int
    created_at: datetime


class CompareResult(BaseModel):
    result_a: AnalysisResult
    result_b: AnalysisResult
    delta: UXMetrics             # result_b - result_a (positive = b is better)


class BatchError(BaseModel):
    filename: str
    detail: str


class BatchJob(BaseModel):
    job_id: str
    status: str                  # "queued" | "processing" | "done" | "partial" | "failed"
    analysis_ids: List[str] = Field(default_factory=list)
    errors: List[BatchError] = Field(default_factory=list)


class FeedbackResponse(BaseModel):
    id: str
    analysis_id: str
    rating: str
    message: str = "Thank you for your feedback."
