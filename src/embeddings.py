from functools import lru_cache
import numpy as np
from sentence_transformers import SentenceTransformer
from .config import EMBEDDING_MODEL

@lru_cache(maxsize=1)
def get_model():
    # Loaded once and reused by the API and command-line tasks.
    return SentenceTransformer(EMBEDDING_MODEL)

def embed_texts(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, 384), dtype=np.float32)
    vectors = get_model().encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return np.asarray(vectors, dtype=np.float32)

def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0].tolist()
