"""Estimators used for the final checkpoint comparison and serving."""

import re
from zlib import crc32

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from futures_news_ta.es_baseline import TA_FEATURES
from futures_news_ta.es_news import MIN_DOCUMENTS

TOKEN = re.compile(r"\b\w\w+\b")
THRESHOLDS = (0.50, 0.45, 0.55)
CANDIDATES = {
    "ta_logistic": ("ta", "logistic", (1.0, 0.1, 10.0)),
    "ta_forest": ("ta", "forest", (2, 4)),
    "news_word2vec": ("word2vec", "logistic", (1.0, 0.1, 10.0)),
    "ta_tfidf": ("ta_tfidf", "logistic", (1.0, 0.1, 10.0)),
    "ta_word2vec": ("ta_word2vec", "logistic", (1.0, 0.1, 10.0)),
    "ta_word2vec_forest": ("ta_word2vec", "forest", (2, 4)),
}
TA_CANDIDATES = ("ta_logistic", "ta_forest")


def _stable_hash(token: str) -> int:
    return crc32(token.encode())


class Word2VecDocuments(TransformerMixin, BaseEstimator):
    """Fit on training headlines and average known token vectors by session."""

    def __init__(self, vector_size: int = 16):
        self.vector_size = vector_size

    def fit(self, texts: pd.Series, y=None):
        tokens = [
            TOKEN.findall(line.lower()) for text in texts for line in text.splitlines()
        ]
        self.vectors_ = Word2Vec(
            sentences=tokens,
            vector_size=self.vector_size,
            window=4,
            min_count=2,
            workers=1,
            seed=42,
            sg=1,
            epochs=20,
            hashfxn=_stable_hash,
        ).wv
        return self

    def transform(self, texts: pd.Series) -> np.ndarray:
        result = np.zeros((len(texts), self.vector_size))
        for i, text in enumerate(texts):
            vectors = [
                self.vectors_[token]
                for token in TOKEN.findall(text.lower())
                if token in self.vectors_
            ]
            if vectors:
                result[i] = np.mean(vectors, axis=0)
        return result

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(
            [f"dimension_{i}" for i in range(self.vector_size)], dtype=object
        )


def final_pipeline(candidate: str, parameter: float) -> Pipeline:
    """Use a common feature and estimator specification in evaluation and serving."""
    inputs, estimator, _ = CANDIDATES[candidate]
    features: list[tuple[str, object, str | list[str]]] = []
    if inputs.startswith("ta"):
        features.append(("ta", StandardScaler(), TA_FEATURES))
    if inputs.endswith("tfidf"):
        features.append(("news", TfidfVectorizer(min_df=MIN_DOCUMENTS), "headlines"))
    if inputs.endswith("word2vec"):
        embedding = make_pipeline(Word2VecDocuments(), StandardScaler())
        features.append(("news", embedding, "headlines"))
    preprocessing = ColumnTransformer(features, sparse_threshold=1.0)
    classifier = (
        LogisticRegression(C=parameter, solver="lbfgs", max_iter=1000)
        if estimator == "logistic"
        else RandomForestClassifier(
            n_estimators=150,
            max_depth=int(parameter),
            min_samples_leaf=5,
            random_state=42,
        )
    )
    return make_pipeline(preprocessing, classifier)
