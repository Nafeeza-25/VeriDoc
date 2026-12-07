from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

import config
from ingest import Chunk, load_chunks


@dataclass
class Hit:
    chunk: Chunk
    score: float


@lru_cache(maxsize=1)
def get_model():
    return SentenceTransformer(config.EMBED_MODEL)


def embed(texts):
    return get_model().encode(texts, normalize_embeddings=True, show_progress_bar=False)


class Store:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vectors = embed([config.PASSAGE_PREFIX + c.text for c in chunks])

    @classmethod
    def build(cls, size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
        return cls(load_chunks(size, overlap))

    def search(self, query, k=config.TOP_K):
        vector = embed([config.QUERY_PREFIX + query])[0]
        scores = self.vectors @ vector
        order = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order]
