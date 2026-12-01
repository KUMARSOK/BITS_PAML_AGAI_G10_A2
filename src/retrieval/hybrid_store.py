"""Hybrid multimodal retrieval store with metadata filtering, RRF fusion, caching, and memory."""

from __future__ import annotations

import math
import re
from collections import Counter, OrderedDict, defaultdict
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from src.schemas import ConversationTurn, DocumentChunk, RetrievalHit

try:
    from rank_bm25 import BM25Okapi  # type: ignore
except ImportError:  # pragma: no cover
    BM25Okapi = None


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class _BuiltinBM25:
    """Lightweight Okapi BM25 scorer when rank_bm25 is not installed."""

    def __init__(self, corpus_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus_tokens = corpus_tokens
        self.k1 = k1
        self.b = b
        self.n_docs = len(corpus_tokens)
        self.doc_lens = [len(doc) for doc in corpus_tokens]
        self.avgdl = sum(self.doc_lens) / self.n_docs if self.n_docs else 1.0
        self.tf: List[Counter[str]] = [Counter(doc) for doc in corpus_tokens]
        df: Dict[str, int] = defaultdict(int)
        for counts in self.tf:
            for term in counts:
                df[term] += 1
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def get_scores(self, query_tokens: List[str]) -> List[float]:
        scores = [0.0] * self.n_docs
        if not self.n_docs or not query_tokens:
            return scores
        for idx, counts in enumerate(self.tf):
            dl = self.doc_lens[idx]
            norm = self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-9)))
            total = 0.0
            for term in query_tokens:
                freq = counts.get(term, 0)
                if freq:
                    idf = self.idf.get(term, 0.0)
                    total += idf * (freq * (self.k1 + 1.0)) / (freq + norm)
            scores[idx] = total
        return scores


def _hashed_tfidf_embedding(tokens: Sequence[str], idf: Dict[str, float], dims: int = 256) -> List[float]:
    """Deterministic local dense-projection vector for offline similarity scoring."""
    vec = [0.0] * dims
    counts = Counter(tokens)
    for term, freq in counts.items():
        weight = (1.0 + math.log(freq)) * idf.get(term, 1.0)
        bucket = sum((i + 1) * ord(ch) for i, ch in enumerate(term)) % dims
        sign = 1.0 if (sum(ord(ch) for ch in term) % 2 == 0) else -1.0
        vec[bucket] += sign * weight
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0 else vec


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return max(0.0, sum(x * y for x, y in zip(a, b)))


class ShortTermMemory:
    """Bounded per-session conversation memory for multi-turn follow-ups (Experiment E4)."""

    def __init__(self, window_turns: int = 4) -> None:
        self.window_turns = max(1, window_turns)
        self._sessions: Dict[str, List[ConversationTurn]] = defaultdict(list)

    def add_turn(self, session_id: str, role: str, content: str, cited_sources: Optional[List[str]] = None) -> None:
        turns = self._sessions[session_id]
        turns.append(ConversationTurn(role=role, content=content, cited_sources=list(cited_sources or [])))
        max_messages = self.window_turns * 2
        if len(turns) > max_messages:
            self._sessions[session_id] = turns[-max_messages:]

    def get_history(self, session_id: str) -> List[ConversationTurn]:
        return list(self._sessions.get(session_id, []))

    def format_history(self, session_id: str) -> str:
        turns = self.get_history(session_id)
        if not turns:
            return "(no prior turns)"
        return "\n".join(f"{t.role.upper()}: {t.content}" for t in turns)

    def clear(self, session_id: Optional[str] = None) -> None:
        if session_id is None:
            self._sessions.clear()
        else:
            self._sessions.pop(session_id, None)


class HybridMultimodalStore:
    """Metadata-filtered hybrid (dense + BM25 RRF) retriever with query cache."""

    def __init__(
        self,
        *,
        dense_weight: float = 0.55,
        bm25_weight: float = 0.45,
        rrf_k: int = 60,
        candidate_pool_k: int = 15,
        enable_cache: bool = True,
        cache_max_entries: int = 256,
        embed_fn: Optional[Callable[[Sequence[str]], List[List[float]]]] = None,
    ) -> None:
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k
        self.candidate_pool_k = candidate_pool_k
        self.enable_cache = enable_cache
        self.cache_max_entries = max(1, cache_max_entries)
        self.embed_fn = embed_fn

        self._chunks: List[DocumentChunk] = []
        self._chunk_tokens: List[List[str]] = []
        self._bm25: Any = None
        self._idf: Dict[str, float] = {}
        self._vectors: List[List[float]] = []
        self._cache: OrderedDict[Tuple[Any, ...], List[RetrievalHit]] = OrderedDict()

    @property
    def size(self) -> int:
        return len(self._chunks)

    def index_chunks(self, chunks: Iterable[DocumentChunk]) -> int:
        """Build/rebuild hybrid BM25 + dense vector index over standardized chunks."""
        self._chunks = list(chunks)
        self._cache.clear()
        if not self._chunks:
            self._chunk_tokens = []
            self._bm25 = None
            self._vectors = []
            return 0

        enriched_texts = [
            f"{c.source} {c.section} {c.topic} {c.modality} {c.content}" for c in self._chunks
        ]
        self._chunk_tokens = [_tokenize(txt) for txt in enriched_texts]

        if BM25Okapi is not None:
            self._bm25 = BM25Okapi(self._chunk_tokens)
        else:
            self._bm25 = _BuiltinBM25(self._chunk_tokens)

        df: Dict[str, int] = defaultdict(int)
        for toks in self._chunk_tokens:
            for term in set(toks):
                df[term] += 1
        n = len(self._chunks)
        self._idf = {term: math.log((n + 1.0) / (freq + 1.0)) + 1.0 for term, freq in df.items()}

        if self.embed_fn is not None:
            self._vectors = self.embed_fn(enriched_texts)
        else:
            self._vectors = [_hashed_tfidf_embedding(toks, self._idf) for toks in self._chunk_tokens]
        return len(self._chunks)

    @staticmethod
    def _matches_filters(chunk: DocumentChunk, filters: Optional[Dict[str, Any]]) -> bool:
        if not filters:
            return True
        for key, expected in filters.items():
            if expected is None:
                continue
            actual = getattr(chunk, key, chunk.metadata.get(key))
            if isinstance(expected, (list, tuple, set)):
                if actual not in expected:
                    return False
            elif actual != expected:
                return False
        return True

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        blocked_sensitivities: Sequence[str] = ("restricted",),
    ) -> List[RetrievalHit]:
        """Retrieve top_k chunks using metadata filtering and weighted RRF fusion."""
        if not self._chunks or not query.strip():
            return []

        cache_key = (
            query.strip().lower(),
            top_k,
            tuple(sorted((k, str(v)) for k, v in (filters or {}).items())),
            tuple(sorted(blocked_sensitivities)),
        )
        if self.enable_cache and cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            return list(self._cache[cache_key])

        eligible_indices = [
            idx
            for idx, chunk in enumerate(self._chunks)
            if chunk.sensitivity not in blocked_sensitivities and self._matches_filters(chunk, filters)
        ]
        if not eligible_indices:
            return []

        q_tokens = _tokenize(query)
        raw_bm25 = self._bm25.get_scores(q_tokens) if self._bm25 is not None else [0.0] * len(self._chunks)
        if self.embed_fn is not None:
            q_vec = self.embed_fn([query])[0]
        else:
            q_vec = _hashed_tfidf_embedding(q_tokens, self._idf)

        bm25_scores = {idx: max(0.0, float(raw_bm25[idx])) for idx in eligible_indices}
        dense_scores = {idx: _cosine(q_vec, self._vectors[idx]) for idx in eligible_indices}

        pool_k = max(top_k, self.candidate_pool_k)
        bm25_ranked = sorted(eligible_indices, key=lambda i: bm25_scores[i], reverse=True)[:pool_k]
        dense_ranked = sorted(eligible_indices, key=lambda i: dense_scores[i], reverse=True)[:pool_k]

        rrf_scores: Dict[int, float] = defaultdict(float)
        for rank, idx in enumerate(dense_ranked, start=1):
            if dense_scores[idx] > 0:
                rrf_scores[idx] += self.dense_weight / (self.rrf_k + rank)
        for rank, idx in enumerate(bm25_ranked, start=1):
            if bm25_scores[idx] > 0:
                rrf_scores[idx] += self.bm25_weight / (self.rrf_k + rank)

        ranked_indices = sorted(
            [idx for idx, s in rrf_scores.items() if s > 0],
            key=lambda i: (rrf_scores[i], bm25_scores[i], dense_scores[i]),
            reverse=True,
        )[:top_k]

        hits = [
            RetrievalHit(
                chunk=self._chunks[idx],
                score=round(rrf_scores[idx] * 100.0, 6),
                dense_score=round(dense_scores[idx], 6),
                bm25_score=round(bm25_scores[idx], 6),
            )
            for idx in ranked_indices
        ]

        if self.enable_cache:
            self._cache[cache_key] = list(hits)
            if len(self._cache) > self.cache_max_entries:
                self._cache.popitem(last=False)
        return hits
