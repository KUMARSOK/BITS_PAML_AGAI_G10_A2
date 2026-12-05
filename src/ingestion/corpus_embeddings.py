"""Deterministic, corpus-fitted CPU embeddings for the Member 2 E2 comparison."""

from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, normalize
from threadpoolctl import threadpool_limits

CONFIGURATIONS = {
    "hashed_tfidf": {"dimensions": 512, "ngram_range": [1, 2], "sublinear_tf": True},
    "lsa": {
        "dimensions": 128, "ngram_range": [1, 2], "sublinear_tf": True,
        "max_features": 16000, "min_df": 2, "iterations": 4, "random_state": 42,
    },
}
TOKEN_PATTERN = r"(?u)\b[a-zA-Z0-9]+\b"


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


class CorpusEncoder:
    def __init__(self, name: str) -> None:
        spec = CONFIGURATIONS[name]
        ngrams = tuple(spec["ngram_range"])
        if name == "hashed_tfidf":
            self.pipeline = make_pipeline(
                HashingVectorizer(
                    n_features=spec["dimensions"], alternate_sign=False, norm=None,
                    ngram_range=ngrams, token_pattern=TOKEN_PATTERN, dtype=np.float32,
                ),
                TfidfTransformer(sublinear_tf=spec["sublinear_tf"]),
            )
        else:
            self.pipeline = make_pipeline(
                TfidfVectorizer(
                    dtype=np.float32, max_features=spec["max_features"], min_df=spec["min_df"],
                    ngram_range=ngrams, token_pattern=TOKEN_PATTERN, sublinear_tf=spec["sublinear_tf"],
                ),
                TruncatedSVD(
                    n_components=spec["dimensions"], n_iter=spec["iterations"], random_state=spec["random_state"],
                ),
                Normalizer(copy=False),
            )

    @staticmethod
    def _dense(vectors):
        if hasattr(vectors, "toarray"):
            vectors = vectors.toarray()
        return np.asarray(vectors, dtype=np.float32)

    def fit(self, texts):
        with threadpool_limits(limits=2):
            return self._dense(self.pipeline.fit_transform(texts))

    def queries(self, texts):
        with threadpool_limits(limits=2):
            return self._dense(normalize(self.pipeline.transform(texts), copy=False))

    def save(self, target: Path) -> None:
        joblib.dump(self.pipeline, target)

    @classmethod
    def load(cls, name: str, source: Path):
        encoder = cls(name)
        encoder.pipeline = joblib.load(source)
        return encoder
