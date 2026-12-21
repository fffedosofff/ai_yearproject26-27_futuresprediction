"""Point-in-time evaluation and simple quote-only baselines for ES."""

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TA_FEATURES = ["ret", "close_over_sma_5", "volatility_5"]
ALWAYS_UP = "always_up"
MOMENTUM = "same_as_today"
LOGISTIC = "ta_logistic"
ES_POINT_VALUE_USD = 50.0
ES_TICK_VALUE_USD = 12.5


def evaluation_sample(prices: pd.DataFrame) -> pd.DataFrame:
    """Look up execution bars on the full calendar before filtering features."""
    bars = prices.sort_index()
    if not bars.index.is_unique:
        raise ValueError("ES session dates must be unique")
    sessions = pd.DatetimeIndex(bars["next_session"])
    execution = bars[["Open", "Close"]].reindex(sessions)
    sample = bars[["next_session", "y", *TA_FEATURES]].assign(
        entry_open=execution["Open"].to_numpy(),
        exit_close=execution["Close"].to_numpy(),
    )
    sample = sample.dropna(subset=["next_session", "y", *TA_FEATURES])
    sample = sample.loc[sample[["entry_open", "exit_close"]].gt(0).all(axis=1)]
    return sample.astype({"y": int})


def walk_forward(
    sample: pd.DataFrame, first_test_year: int, holdout_year: int
) -> Iterator[tuple[int, pd.DataFrame, pd.DataFrame]]:
    """Expand training by year and keep outcome dates inside each test block."""
    for year in range(first_test_year, holdout_year + 1):
        train, test = temporal_split(
            sample, pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        )
        yield year, train, test


def temporal_split(
    sample: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep training outcomes before the interval and test outcomes inside it."""
    train = sample.loc[(sample.index < start) & sample["next_session"].lt(start)]
    test = sample.loc[
        (sample.index >= start) & (sample.index < end) & sample["next_session"].lt(end)
    ]
    if train["y"].nunique() < 2 or test["y"].nunique() < 2:
        raise ValueError(
            f"Both classes are required for the split starting {start.date()}"
        )
    return train, test


def predict_fold(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Create out-of-sample scores, direction predictions and trading positions."""
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    )
    model.fit(train[TA_FEATURES], train["y"])
    market = test[["next_session", "y", "entry_open", "exit_close"]]
    momentum = test["ret"]
    probability = model.predict_proba(test[TA_FEATURES])[:, 1]
    momentum_label = momentum.gt(0).astype(int)
    logistic_label = (probability >= 0.5).astype(int)
    rows = [
        market.assign(model=ALWAYS_UP, prediction=1, score=np.nan, position=1),
        market.assign(
            model=MOMENTUM,
            prediction=momentum_label,
            score=momentum,
            position=np.sign(momentum).astype(int),
        ),
        market.assign(
            model=LOGISTIC,
            prediction=logistic_label,
            score=probability,
            position=2 * logistic_label - 1,
        ),
    ]
    return pd.concat(rows).rename_axis("signal_date").reset_index()


def apply_costs(predictions: pd.DataFrame, round_trip_usd: float) -> pd.DataFrame:
    """Simulate one contract from the next session's open to its close."""
    position = predictions["position"]
    gross = position * (predictions["exit_close"] - predictions["entry_open"])
    gross = gross * ES_POINT_VALUE_USD
    costs = position.abs() * round_trip_usd
    net = gross - costs
    notional = predictions["entry_open"] * ES_POINT_VALUE_USD
    return predictions.assign(
        gross_pnl_usd=gross,
        costs_usd=costs,
        net_pnl_usd=net,
        net_return_bps=1e4 * net / notional,
    )


def evaluation_metrics(rows: pd.DataFrame) -> dict:
    """Summarize classification and simulated execution on the same dates."""
    equity = rows.sort_values("next_session")["net_pnl_usd"].cumsum().to_numpy()
    previous_peaks = np.maximum.accumulate(np.r_[0.0, equity])[1:]
    return {
        "sessions": len(rows),
        "trades": int(rows["position"].ne(0).sum()),
        "balanced_accuracy": balanced_accuracy_score(rows["y"], rows["prediction"]),
        "accuracy": accuracy_score(rows["y"], rows["prediction"]),
        "roc_auc": (
            roc_auc_score(rows["y"], rows["score"])
            if rows["score"].notna().all()
            else np.nan
        ),
        "net_bps_per_session": rows["net_return_bps"].mean(),
        "net_pnl_usd": rows["net_pnl_usd"].sum(),
        "max_drawdown_usd": float((previous_peaks - equity).max()),
    }
