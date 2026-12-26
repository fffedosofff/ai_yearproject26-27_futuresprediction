"""Storage and latency aggregation for successful forecasts."""

import numpy as np
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from .tables import Prediction


def page(db: Session, limit: int, offset: int) -> list[Prediction]:
    query = (
        select(Prediction).order_by(Prediction.id.desc()).offset(offset).limit(limit)
    )
    return list(db.scalars(query))


def clear(db: Session) -> int:
    count = db.connection().execute(delete(Prediction)).rowcount
    db.commit()
    return count


def statistics(
    db: Session,
) -> tuple[int, int, float | None, float | None, float | None, float | None]:
    # PostgreSQL computes all quantiles in the database, without loading the history.
    if db.get_bind().dialect.name == "postgresql":
        latency = Prediction.elapsed_ms
        query = select(
            func.count(Prediction.id),
            func.count().filter(Prediction.direction == "up"),
            func.avg(latency),
            func.percentile_cont(0.50).within_group(latency),
            func.percentile_cont(0.95).within_group(latency),
            func.percentile_cont(0.99).within_group(latency),
        )
        return db.execute(query).one()._tuple()
    rows = db.execute(select(Prediction.direction, Prediction.elapsed_ms)).all()
    if not rows:
        return 0, 0, None, None, None, None
    up = sum(row.direction == "up" for row in rows)
    times = [row.elapsed_ms for row in rows]
    p50, p95, p99 = np.percentile(times, [50, 95, 99]).tolist()
    return len(rows), up, float(np.mean(times)), p50, p95, p99
