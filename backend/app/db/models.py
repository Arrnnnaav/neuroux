import uuid
from datetime import datetime, timezone
from sqlalchemy import String, DateTime, Integer, Text
from sqlalchemy.orm import Mapped, mapped_column
from app.db.session import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    media_type: Mapped[str] = mapped_column(String(16), nullable=False)
    # JSON-serialised fields
    brain_regions: Mapped[str] = mapped_column(Text, nullable=False)   # JSON list[BrainRegion]
    metrics: Mapped[str] = mapped_column(Text, nullable=False)          # JSON UXMetrics
    suggestions: Mapped[str] = mapped_column(Text, nullable=False)      # JSON list[str]
    timeline: Mapped[str | None] = mapped_column(Text, nullable=True)   # JSON list[TimelinePoint] (video only)
    processing_time_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Feedback(Base):
    __tablename__ = "feedback"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    analysis_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    rating: Mapped[str] = mapped_column(String(8), nullable=False)   # "up" | "down"
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
