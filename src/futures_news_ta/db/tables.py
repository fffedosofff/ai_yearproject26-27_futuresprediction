from datetime import datetime

from sqlalchemy import JSON, DateTime, LargeBinary, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    candidate: Mapped[str]
    run_id: Mapped[str]
    direction: Mapped[str]
    probability_up: Mapped[float]
    elapsed_ms: Mapped[float]


class Experiment(Base):
    __tablename__ = "experiments"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    run_id: Mapped[str] = mapped_column(unique=True)
    candidate: Mapped[str]
    dataset_version: Mapped[str]
    status: Mapped[str]
    parameters: Mapped[dict[str, float]] = mapped_column(JSON)
    metrics: Mapped[dict[str, float]] = mapped_column(JSON)
    artifact: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)
