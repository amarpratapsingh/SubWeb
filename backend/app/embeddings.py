from __future__ import annotations

import hashlib
import logging
import re
import threading
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
STOP_WORDS = {
    "the",
    "and",
    "for",
    "that",
    "this",
    "with",
    "from",
    "are",
    "was",
    "were",
    "have",
    "has",
    "had",
    "not",
    "but",
    "you",
    "your",
    "about",
    "into",
    "what",
    "when",
    "where",
    "which",
    "while",
    "how",
    "why",
    "can",
    "will",
    "just",
    "more",
    "also",
    "very",
    "they",
    "them",
    "their",
    "then",
    "than",
    "out",
    "our",
    "all",
    "one",
    "two",
    "like",
    "get",
    "got",
    "video",
    "youtube",
    "subscribe",
    "channel",
    "https",
    "http",
    "www",
    "com",
}


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


def compose_video_text(
    title: str,
    channel_title: str = "",
    description: str = "",
    transcript: str = "",
    max_chars: int = 3500,
) -> str:
    """Build compact text representation emphasizing title while capturing transcript semantics."""
    parts = [title.strip(), title.strip()]
    if channel_title.strip():
        parts.append(f"Channel: {channel_title.strip()}")
    if transcript.strip():
        parts.append(transcript.strip()[: max_chars - 500])
    if description.strip():
        parts.append(description.strip()[:600])
    return "\n".join(p for p in parts if p)[:max_chars]


class Embedder(Protocol):
    model_id: str
    backend_name: str
    dimension: int

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...


class FastEmbedBackend:
    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)
        self.model_id = f"fastembed:{model_name}"
        self.backend_name = "fastembed"
        probe = self.embed_texts(["probe"])
        self.dimension = int(probe.shape[1])

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        arr = np.asarray(list(self._model.embed(texts)), dtype=np.float32)
        return normalize(arr)


class SentenceTransformersBackend:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self.model_id = f"st:{model_name}"
        self.backend_name = "sentence-transformers"
        self.dimension = int(self._model.get_sentence_embedding_dimension())

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        arr = self._model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(arr, dtype=np.float32)


class LocalHashFallbackBackend:
    """Zero-dependency hashed n-gram vectorizer used only when ML weights aren't installed yet."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.model_id = "fallback:hash-ngram-384"
        self.backend_name = "local-hash-fallback"

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        tokens = [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP_WORDS]
        if not tokens:
            return vec

        features: list[tuple[str, float]] = []
        for token in tokens:
            features.append((f"w:{token}", 1.0))
            if len(token) >= 5:
                features.append((f"p:{token[:4]}", 0.5))
        for i in range(len(tokens) - 1):
            features.append((f"b:{tokens[i]}_{tokens[i + 1]}", 0.7))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight
        return vec

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        mat = np.stack([self._encode_one(t) for t in texts], axis=0)
        return normalize(mat)


class EmbeddingService:
    """Lazy-initializing thread-safe embedding service with open-source ML backends."""

    def __init__(self, model_name: str, prefer_fallback: bool = False) -> None:
        self.model_name = model_name
        self._prefer_fallback = prefer_fallback
        self._backend: Embedder | None = None
        self._lock = threading.Lock()

    def _load(self) -> Embedder:
        if self._prefer_fallback:
            return LocalHashFallbackBackend()

        # Prefer sentence-transformers (widest HuggingFace support), then fastembed (ONNX).
        for loader in (
            lambda: SentenceTransformersBackend(self.model_name),
            lambda: FastEmbedBackend(self.model_name),
        ):
            try:
                backend = loader()
                logger.info("Loaded embedding backend: %s", backend.model_id)
                return backend
            except Exception as exc:
                logger.debug("Embedding backend unavailable (%s): %s", self.model_name, exc)

        logger.warning(
            "Neither sentence-transformers nor fastembed is available for %s. "
            "Using local hash fallback. Install with: uv sync --extra ml (or --extra fastembed).",
            self.model_name,
        )
        return LocalHashFallbackBackend()

    @property
    def backend(self) -> Embedder:
        if self._backend is None:
            with self._lock:
                if self._backend is None:
                    self._backend = self._load()
        return self._backend

    @property
    def model_id(self) -> str:
        return self.backend.model_id

    @property
    def backend_name(self) -> str:
        return self.backend.backend_name

    @property
    def is_ml_model(self) -> bool:
        return self.backend_name != "local-hash-fallback"

    def status_snapshot(self) -> tuple[str, str, bool]:
        """Return (model_id, backend_name, is_ml_model) without blocking to download weights."""
        if self._backend is None:
            return self.model_name, "unloaded", not self._prefer_fallback
        return (
            self._backend.model_id,
            self._backend.backend_name,
            self._backend.backend_name != "local-hash-fallback",
        )

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return self.backend.embed_texts(texts)

    def embed_query(self, query: str) -> np.ndarray:
        return self.backend.embed_texts([query])[0]
