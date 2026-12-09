"""Провайдеры эмбеддингов.

1. ``local`` — TF-IDF (слова + символьные n-граммы) + LSA (TruncatedSVD).
   Работает полностью офлайн, не требует PyTorch и скачивания моделей.
   LSA — классический метод латентно-семантического анализа; он даёт
   обобщение по смыслу лучше, чем чистый TF-IDF, и используется как
   воспроизводимый fallback.
2. ``openai`` — нейросетевые эмбеддинги OpenAI (text-embedding-3-small).
3. ``sentence-transformers`` — локальные нейросетевые эмбеддинги
   (например, paraphrase-multilingual-MiniLM-L12-v2), если установлен PyTorch.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from ..config import settings
from .text_utils import tokenize

logger = logging.getLogger(__name__)

try:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion
    from sklearn.preprocessing import normalize

    _SKLEARN_AVAILABLE = True
except Exception:  # pragma: no cover
    _SKLEARN_AVAILABLE = False
    TruncatedSVD = None  # type: ignore
    TfidfVectorizer = None  # type: ignore
    FeatureUnion = None  # type: ignore
    normalize = None  # type: ignore


class EmbeddingError(RuntimeError):
    pass


class EmbeddingBackend:
    name = "base"
    label = "base"
    signature = "base"
    requires_fit = False
    supports_lexical = False

    def fit(self, texts: list[str]) -> None:  # noqa: D401
        """Обучить модель на корпусе (только для локального LSA)."""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        raise NotImplementedError

    def lexical_scores(self, text: str) -> Optional[np.ndarray]:
        return None

    def save(self, path: Path) -> None:  # pragma: no cover - у нейросетевых не нужно
        return None

    def load(self, path: Path) -> bool:  # pragma: no cover
        return False


class LocalLsaEmbedding(EmbeddingBackend):
    """TF-IDF + TruncatedSVD, полностью локальный и детерминированный."""

    name = "local"
    label = "Локальные эмбеддинги (TF-IDF + LSA)"
    requires_fit = True
    supports_lexical = True

    def __init__(self, dim: int = 192) -> None:
        if not _SKLEARN_AVAILABLE:
            raise EmbeddingError("Для локальных эмбеддингов требуется scikit-learn.")
        self.dim = dim
        self.signature = f"local-lsa-v2:dim={dim}"
        self.vectorizer = None
        self.svd = None
        self.doc_tfidf = None
        self.vectors: Optional[np.ndarray] = None
        self.mode = "unfitted"

    def _build_vectorizer(self):
        word = TfidfVectorizer(
            tokenizer=tokenize,
            lowercase=False,
            token_pattern=None,
            ngram_range=(1, 2),
            min_df=1,
            max_features=40_000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
            max_features=60_000,
            sublinear_tf=True,
            lowercase=True,
            dtype=np.float32,
        )
        return FeatureUnion([("word", word), ("char", char)])

    def fit(self, texts: list[str]) -> None:
        texts = [t for t in texts if t and t.strip()]
        if not texts:
            raise EmbeddingError("Нет текстов для построения индекса.")
        self.vectorizer = self._build_vectorizer()
        matrix = self.vectorizer.fit_transform(texts)
        if matrix.shape[1] == 0:
            # Крайний случай: только стоп-слова/цифры.
            self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
            matrix = self.vectorizer.fit_transform(texts)
        matrix = normalize(matrix, copy=False)
        self.doc_tfidf = matrix.tocsr()

        n_samples, n_features = matrix.shape
        n_components = min(self.dim, max(1, n_samples - 1), max(1, n_features - 1))
        if n_samples >= 4 and n_features >= 8 and n_components >= 2:
            self.svd = TruncatedSVD(
                n_components=n_components,
                random_state=42,
                algorithm="randomized",
                n_iter=8,
            )
            vectors = self.svd.fit_transform(matrix)
            self.vectors = normalize(vectors).astype(np.float32)
            self.mode = f"svd:{n_components}"
        else:
            self.svd = None
            self.vectors = matrix.toarray().astype(np.float32)
            self.mode = "tfidf"
        logger.info(
            "Локальный индекс обучен: %s чанков, %s признаков, режим %s",
            n_samples,
            n_features,
            self.mode,
        )

    def _transform(self, texts: list[str]) -> np.ndarray:
        if self.vectorizer is None:
            raise EmbeddingError("Модель эмбеддингов не обучена.")
        matrix = normalize(self.vectorizer.transform(texts), copy=False)
        if self.svd is not None:
            return normalize(self.svd.transform(matrix)).astype(np.float32)
        return matrix.toarray().astype(np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._transform(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._transform([text])[0]

    def lexical_scores(self, text: str) -> Optional[np.ndarray]:
        if self.vectorizer is None or self.doc_tfidf is None:
            return None
        query = normalize(self.vectorizer.transform([text]), copy=False)
        # ``doc_tfidf @ query.T`` — разреженная матрица; в новых scipy
        # np.asarray для неё может вернуть object-массив, поэтому явно
        # приводим результат к плотному массиву.
        scores = self.doc_tfidf @ query.T
        if hasattr(scores, "toarray"):
            scores = scores.toarray()
        return np.asarray(scores, dtype=np.float32).ravel()

    def save(self, path: Path) -> None:
        import joblib

        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "dim": self.dim,
                "signature": self.signature,
                "vectorizer": self.vectorizer,
                "svd": self.svd,
                "doc_tfidf": self.doc_tfidf,
                "vectors": self.vectors,
                "mode": self.mode,
            },
            path,
            compress=3,
        )

    def load(self, path: Path) -> bool:
        import joblib

        if not path.is_file():
            return False
        try:
            payload = joblib.load(path)
            if payload.get("signature") != self.signature:
                return False
            self.vectorizer = payload["vectorizer"]
            self.svd = payload["svd"]
            self.doc_tfidf = payload["doc_tfidf"]
            self.vectors = payload["vectors"]
            self.mode = payload.get("mode", "svd")
            return self.vectors is not None
        except Exception:
            logger.exception("Не удалось загрузить локальную модель эмбеддингов")
            return False


class OpenAIEmbedding(EmbeddingBackend):
    name = "openai"
    label = "OpenAI embeddings"

    def __init__(self) -> None:
        if not settings.openai_api_key:
            raise EmbeddingError("Не задан OPENAI_API_KEY.")
        self.model = settings.openai_embedding_model
        self.signature = f"openai:{self.model}"
        self.base_url = settings.openai_base_url.rstrip("/")
        self.batch_size = 64

    def _request(self, texts: list[str]) -> np.ndarray:
        import httpx

        headers = {
            "Authorization": f"Bearer {settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        result: list[list[float]] = []
        with httpx.Client(timeout=90) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                response = client.post(
                    f"{self.base_url}/embeddings",
                    headers=headers,
                    json={"model": self.model, "input": batch},
                )
                if response.status_code >= 400:
                    raise EmbeddingError(
                        f"OpenAI embeddings: HTTP {response.status_code} {response.text[:300]}"
                    )
                data = response.json()
                items = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
                result.extend(item["embedding"] for item in items)
        vectors = np.asarray(result, dtype=np.float32)
        return normalize(vectors).astype(np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._request(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._request([text])[0]


class SentenceTransformerEmbedding(EmbeddingBackend):
    name = "sentence-transformers"
    label = "SentenceTransformers"

    def __init__(self, model_name: Optional[str] = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:  # pragma: no cover
            raise EmbeddingError(
                "sentence-transformers/PyTorch не установлены."
            ) from exc
        self.model_name = model_name or settings.sentence_transformer_model
        self.signature = f"sentence-transformers:{self.model_name}"
        self.model = SentenceTransformer(self.model_name)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vector = self.model.encode(
            [text], normalize_embeddings=True, show_progress_bar=False
        )[0]
        return np.asarray(vector, dtype=np.float32)


def create_embedding_backend() -> EmbeddingBackend:
    """Создаёт backend согласно настройкам, с безопасным fallback на local."""
    requested = settings.embedding_backend
    if requested == "auto":
        requested = "openai" if settings.openai_api_key else "local"

    if requested == "openai":
        try:
            return OpenAIEmbedding()
        except EmbeddingError as exc:
            logger.warning("OpenAI embeddings недоступны (%s), использую local.", exc)
            return LocalLsaEmbedding(settings.local_embedding_dim)

    if requested in {"sentence-transformers", "sentence_transformers", "st"}:
        try:
            return SentenceTransformerEmbedding()
        except Exception as exc:
            logger.warning(
                "SentenceTransformers недоступны (%s), использую local.", exc
            )
            return LocalLsaEmbedding(settings.local_embedding_dim)

    return LocalLsaEmbedding(settings.local_embedding_dim)


def describe_embedding_backend(backend: EmbeddingBackend) -> dict[str, str]:
    return {"name": backend.name, "label": backend.label, "signature": backend.signature}
