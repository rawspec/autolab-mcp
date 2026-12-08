"""Гибридный RAG по базе знаний ML/NLP-приёмов: BM25 + Dense/TF-IDF + RRF."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_KB_PATH = Path(__file__).resolve().parent.parent / "knowledge_base" / "ml_patterns.json"


def _tokenize(text: str) -> list[str]:
    """Простая токенизация для BM25 с поддержкой кириллицы и латиницы."""
    return re.findall(r"[a-zа-яё0-9_]+", text.lower())


class HybridRAG:
    """Объединяет лексический поиск (BM25) и семантический (Embeddings/TF-IDF) через RRF."""

    def __init__(self, kb_path: Path | str = DEFAULT_KB_PATH, fast_mode: bool | None = None) -> None:
        self.kb_path = Path(kb_path)
        if fast_mode is None:
            fast_mode = os.getenv("FAST_MODE", "true").lower() == "true"
        self.fast_mode = fast_mode

        with open(self.kb_path, "r", encoding="utf-8") as f:
            self.docs: list[dict[str, Any]] = json.load(f)

        self.corpus_texts = [
            f"{d['title']} {' '.join(d['tags'])} {d['description']} {d['code_hint']}"
            for d in self.docs
        ]
        self.bm25 = BM25Okapi([_tokenize(t) for t in self.corpus_texts])

        self._st_model = None
        self._dense_matrix: np.ndarray | None = None
        self._tfidf: TfidfVectorizer | None = None
        self._tfidf_matrix = None
        self._init_dense_index()

    def _init_dense_index(self) -> None:
        """В обычном режиме использует sentence-transformers, в FAST_MODE — символьный TF-IDF."""
        if not self.fast_mode:
            try:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
                self._dense_matrix = self._st_model.encode(self.corpus_texts, normalize_embeddings=True)
                return
            except Exception:
                pass  # Fallback на TF-IDF при отсутствии сети или весов

        self._tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self._tfidf_matrix = self._tfidf.fit_transform(self.corpus_texts)

    def search_bm25(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Только лексический поиск BM25 (для сравнения в eval)."""
        scores = self.bm25.get_scores(_tokenize(query))
        top_idx = [i for i in np.argsort(-scores, kind="stable") if scores[i] != 0][:top_k]
        return [{**self.docs[i], "score": float(scores[i])} for i in top_idx]

    def _dense_scores(self, query: str) -> np.ndarray:
        if self._st_model is not None and self._dense_matrix is not None:
            q_emb = self._st_model.encode([query], normalize_embeddings=True)
            return (self._dense_matrix @ q_emb.T).ravel()
        assert self._tfidf is not None and self._tfidf_matrix is not None
        q_vec = self._tfidf.transform([query])
        return cosine_similarity(self._tfidf_matrix, q_vec).ravel()

    def search_hybrid(self, query: str, top_k: int = 3, rrf_k: int = 60) -> list[dict[str, Any]]:
        """Гибридный поиск с Reciprocal Rank Fusion: 1 / (rrf_k + rank)."""
        bm25_scores = self.bm25.get_scores(_tokenize(query))
        dense_scores = self._dense_scores(query)

        _, bm25_ranks = np.unique(-bm25_scores, return_inverse=True)
        _, dense_ranks = np.unique(-dense_scores, return_inverse=True)

        lexical = np.where(bm25_scores != 0, 1.0 / (rrf_k + bm25_ranks + 1), 0.0)
        dense = np.where(dense_scores > 0, 1.0 / (rrf_k + dense_ranks + 1), 0.0)
        rrf_scores = lexical + dense
        top_idx = [i for i in np.argsort(-rrf_scores, kind="stable") if rrf_scores[i] > 0][:top_k]
        return [{**self.docs[i], "score": round(float(rrf_scores[i]), 5)} for i in top_idx]
