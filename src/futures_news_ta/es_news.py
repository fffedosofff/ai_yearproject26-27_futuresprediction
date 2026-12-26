"""Point-in-time text models on the shared ES and GDELT sessions."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from futures_news_ta.es_baseline import TA_FEATURES, predict_fold

REPRESENTATIONS = ("bow", "tfidf")
MIN_DOCUMENTS = 2


def news_evaluation_sample(
    market: pd.DataFrame, news_sessions: pd.DataFrame
) -> pd.DataFrame:
    """Join prepared market features to complete news windows with matching labels."""
    ready = news_sessions.loc[news_sessions["ready_for_comparison"]].set_index(
        "session"
    )
    sample = market.reindex(ready.index)
    if (
        not ready.index.is_unique
        or sample["y"].isna().any()
        or not sample["y"].eq(ready["y"]).all()
        or not sample["next_session"].eq(ready["next_session"]).all()
        or not ready["news_complete"].all()
        or ready["headlines"].isna().any()
    ):
        raise ValueError(
            "ES and GDELT snapshots disagree on eligible sessions or labels"
        )
    return sample.assign(headlines=ready["headlines"]).sort_index()


def predict_news_fold(
    train: pd.DataFrame, test: pd.DataFrame, representations: tuple[str, ...]
) -> pd.DataFrame:
    """Fit separate text-only and joint models inside one train window."""
    predictions = [predict_fold(train, test)]
    market_columns = ["next_session", "y", "entry_open", "exit_close"]
    for representation in representations:
        vectorizer_class = {"bow": CountVectorizer, "tfidf": TfidfVectorizer}[
            representation
        ]
        for with_ta, family in ((False, "news"), (True, "ta_news")):
            vectorizer = vectorizer_class(lowercase=True, min_df=MIN_DOCUMENTS)
            transformers: list[tuple[str, object, str | list[str]]] = [
                ("news", vectorizer, "headlines")
            ]
            if with_ta:
                transformers.append(("ta", StandardScaler(), TA_FEATURES))
            features = ColumnTransformer(transformers, sparse_threshold=1.0)
            model = make_pipeline(
                features, LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
            )
            model.fit(train, train["y"])
            probability = model.predict_proba(test)[:, 1]
            label = (probability >= 0.5).astype(int)
            predictions.append(
                test[market_columns]
                .assign(
                    model=f"{family}_{representation}",
                    prediction=label,
                    score=probability,
                    position=2 * label - 1,
                )
                .rename_axis("signal_date")
                .reset_index()
            )
    return pd.concat(predictions, ignore_index=True)
