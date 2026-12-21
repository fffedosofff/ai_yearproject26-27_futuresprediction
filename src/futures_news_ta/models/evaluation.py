"""Walk-forward selection and fresh evaluation without filesystem dependencies."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from futures_news_ta.es_baseline import (
    ES_TICK_VALUE_USD,
    LOGISTIC,
    apply_costs,
    evaluation_metrics,
    predict_fold,
    temporal_split,
)
from futures_news_ta.models.training import (
    CANDIDATES,
    TA_CANDIDATES,
    THRESHOLDS,
    final_pipeline,
)

VALIDATION_START = pd.Timestamp("2026-04-01")
FRESH_START = pd.Timestamp("2026-10-27")
FRESH_END = pd.Timestamp("2026-11-28")
ROUND_TRIP_USD = 5.0 + 2 * ES_TICK_VALUE_USD


def predictions_for(
    test: pd.DataFrame, score: np.ndarray, threshold: float
) -> pd.DataFrame:
    label = (score >= threshold).astype(int)
    return (
        test[["next_session", "y", "entry_open", "exit_close"]]
        .assign(
            prediction=label,
            score=score,
            position=2 * label - 1,
        )
        .rename_axis("signal_date")
        .reset_index()
    )


def metrics_for(rows: pd.DataFrame) -> dict:
    return {
        **evaluation_metrics(rows),
        "recall_up": rows.loc[rows["y"].eq(1), "prediction"].eq(1).mean(),
        "recall_down": rows.loc[rows["y"].eq(0), "prediction"].eq(0).mean(),
    }


def tune(development: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    folds = [
        (
            start.strftime("%Y-%m"),
            *temporal_split(
                development,
                start,
                min(start + pd.offsets.MonthBegin(), FRESH_START),
            ),
        )
        for start in pd.date_range(VALIDATION_START, FRESH_START, freq="MS")
    ]
    records, all_scored = [], []
    for candidate, (_, _, parameters) in CANDIDATES.items():
        for parameter in parameters:
            scored = []
            for fold, train, test in folds:
                model = final_pipeline(candidate, parameter).fit(train, train["y"])
                scored.append(
                    predictions_for(
                        test,
                        model.predict_proba(test)[:, 1],
                        0.5,
                    ).assign(fold=fold)
                )
            predictions = pd.concat(scored, ignore_index=True).assign(
                candidate=candidate, parameter=parameter
            )
            all_scored.append(predictions)
            for threshold in THRESHOLDS:
                label = predictions["score"].ge(threshold).astype(int)
                rows = apply_costs(
                    predictions.assign(prediction=label, position=2 * label - 1),
                    ROUND_TRIP_USD,
                )
                records.append(
                    {
                        "candidate": candidate,
                        "parameter": parameter,
                        "threshold": threshold,
                        **metrics_for(rows),
                    }
                )
        print(f"Walk-forward: {candidate}", flush=True)
    return pd.DataFrame(records), pd.concat(all_scored, ignore_index=True)


def ranked(tuning: pd.DataFrame) -> pd.DataFrame:
    return tuning.sort_values(
        ["balanced_accuracy", "net_bps_per_session"], ascending=False, kind="stable"
    )


def importance(model, candidate: str) -> pd.DataFrame:
    preprocessing, classifier = model.steps[0][1], model.steps[-1][1]
    weights = (
        classifier.coef_[0]
        if hasattr(classifier, "coef_")
        else classifier.feature_importances_
    )
    frame = pd.DataFrame(
        {
            "candidate": candidate,
            "feature": preprocessing.get_feature_names_out(),
            "weight": weights,
            "kind": "coefficient" if hasattr(classifier, "coef_") else "impurity",
        }
    )
    return frame.loc[frame["weight"].abs().sort_values(ascending=False).index].head(15)


@dataclass
class Evaluation:
    model: Pipeline
    metadata: dict
    tables: dict[str, pd.DataFrame]


def evaluate(development: pd.DataFrame, fresh: pd.DataFrame) -> Evaluation:
    if (
        development.index.max() >= FRESH_START
        or development["next_session"].ge(FRESH_START).any()
    ):
        raise ValueError("Development data overlap the fresh period")
    tuning, validation_scores = tune(development)
    selected = ranked(tuning).drop_duplicates("candidate").set_index("candidate")
    challenger = selected.index[0]
    ta_control = selected.loc[selected.index.isin(TA_CANDIDATES)].index[0]
    print(
        f"Locked before fresh scoring: {challenger}; TA control: {ta_control}",
        flush=True,
    )

    fresh = fresh.loc[
        (fresh.index >= FRESH_START)
        & (fresh.index < FRESH_END)
        & fresh["next_session"].lt(FRESH_END)
    ]
    if fresh["y"].nunique() != 2:
        raise ValueError("The fresh period must include both classes")
    baseline = predict_fold(development, fresh)
    fresh_preds = [
        baseline.loc[baseline["model"].ne(LOGISTIC)].rename(
            columns={"model": "candidate"}
        )
    ]
    fits, importances = {}, []
    for candidate, settings in selected.iterrows():
        model = final_pipeline(candidate, settings.parameter).fit(
            development, development["y"]
        )
        fits[candidate] = model
        importances.append(importance(model, candidate))
        fresh_preds.append(
            predictions_for(
                fresh,
                model.predict_proba(fresh)[:, 1],
                settings.threshold,
            ).assign(candidate=candidate)
        )
    fresh_predictions = apply_costs(
        pd.concat(fresh_preds, ignore_index=True), ROUND_TRIP_USD
    )
    fresh_metrics = pd.DataFrame(
        {
            candidate: metrics_for(rows)
            for candidate, rows in fresh_predictions.groupby("candidate", sort=False)
        }
    ).T
    fresh_metrics.index.name = "candidate"
    improved = (
        fresh_metrics.loc[challenger, ["balanced_accuracy", "net_bps_per_session"]]
        .gt(fresh_metrics.loc[ta_control, ["balanced_accuracy", "net_bps_per_session"]])
        .all()
    )
    serving_candidate = challenger if improved else ta_control
    settings = selected.loc[serving_candidate]

    tables = {
        "tuning.csv": tuning,
        "validation_scores.csv": validation_scores,
        "selected_settings.csv": selected.reset_index(),
        "fresh_metrics.csv": fresh_metrics.reset_index(),
        "fresh_predictions.csv": fresh_predictions,
        "feature_importance.csv": pd.concat(importances, ignore_index=True),
    }
    metadata = {
        "development_sessions": len(development),
        "last_training_label": str(development["next_session"].max().date()),
        "fresh_sessions": len(fresh),
        "fresh_start": str(fresh.index.min().date()),
        "fresh_end": str(fresh.index.max().date()),
        "challenger": challenger,
        "ta_control": ta_control,
        "serving_candidate": serving_candidate,
        "threshold": float(settings.threshold),
        "parameter": float(settings.parameter),
        "requires_headlines": CANDIDATES[serving_candidate][0] != "ta",
        "round_trip_usd": ROUND_TRIP_USD,
        "selection": "validation balanced accuracy, then net bps; fresh gate beats TA on both",
    }
    return Evaluation(fits[serving_candidate], metadata, tables)
