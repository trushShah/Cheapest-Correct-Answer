import time
import numpy as np


class SemanticCache:
    """
    Cosine-similarity semantic cache using normalized dense embeddings.
    Stores verified answers to serve paraphrased or repeated queries without LLM calls.
    """

    def __init__(self, embed_model, threshold: float = 0.80):
        self.embed_model = embed_model
        self.threshold = threshold
        self.entries = []
        self.embeddings = None  # Shape: (N, D) L2-normalized matrix

    def lookup(self, query_text: str):
        """
        Embeds query_text and checks cosine similarity against cached entries.
        Returns: (hit: bool, matched_entry: dict | None, best_score: float, q_emb: np.ndarray, latency_ms: float)
        """
        t0 = time.perf_counter()
        q_emb = self.embed_model.encode(
            [query_text],
            normalize_embeddings=True,
            show_progress_bar=False
        )[0]

        if not self.entries or self.embeddings is None:
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return False, None, 0.0, q_emb, lat_ms

        sims = np.dot(self.embeddings, q_emb)
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        lat_ms = (time.perf_counter() - t0) * 1000.0

        if best_score >= self.threshold:
            return True, self.entries[best_idx], best_score, q_emb, lat_ms

        return False, None, best_score, q_emb, lat_ms

    def insert(self, query_text: str, answer: str, q_emb=None, meta: dict = None):
        """
        Inserts a verified query-answer pair into the cache.
        """
        if q_emb is None:
            q_emb = self.embed_model.encode(
                [query_text],
                normalize_embeddings=True,
                show_progress_bar=False
            )[0]

        entry = {
            "query": query_text,
            "answer": answer,
            **(meta or {})
        }
        self.entries.append(entry)

        q_vec = q_emb.reshape(1, -1)
        if self.embeddings is None:
            self.embeddings = q_vec
        else:
            self.embeddings = np.vstack([self.embeddings, q_vec])

    def clear(self):
        """Resets the cache completely to guarantee workload isolation."""
        self.entries = []
        self.embeddings = None