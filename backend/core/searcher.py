import re
import numpy as np
from typing import List, Dict, Optional
from rank_bm25 import BM25Okapi
from scipy.stats import rankdata
from backend.core.embedder import embedder_manager
from backend.core.temporal import compute_temporal_iou
from backend.config import DEFAULT_HYBRID_ALPHA, DEFAULT_TOP_K, DEFAULT_MODEL_KEY, DEFAULT_RRF_K

def tokenize_text(text: str) -> List[str]:
    """
    Tokenizes text for BM25 search. Handles both Vietnamese syllables and English words.
    """
    clean = re.sub(r'[^\w\s]', ' ', text.lower())
    tokens = [t for t in clean.split() if len(t) > 1]
    return tokens


def _reciprocal_rank_scores(scores: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """Give tied matches equal average ranks. Absent matches contribute zero."""
    contributions = np.zeros(len(scores), dtype=float)
    ranks = rankdata(-scores[eligible], method="average")
    contributions[eligible] = 1.0 / (DEFAULT_RRF_K + ranks)
    return contributions


class LectureSearchEngine:
    """
    Hybrid Search Engine combining dense and BM25 rankings with weighted RRF.
    """
    def __init__(self, chunks: List[Dict], model_key: str = DEFAULT_MODEL_KEY):
        self.chunks = chunks
        self.model_key = model_key
        self.embeddings: Optional[np.ndarray] = None
        self.bm25: Optional[BM25Okapi] = None
        self.tokenized_corpus: List[List[str]] = []
        
        self._initialize_index()

    def _initialize_index(self):
        if not self.chunks:
            return

        # 1. Initialize BM25 with multimodal text (speech + OCR keywords + slide title)
        self.tokenized_corpus = [tokenize_text(c.get("semantic_metadata_text", c["text"])) for c in self.chunks]
        if any(self.tokenized_corpus):
            self.bm25 = BM25Okapi(self.tokenized_corpus)

        # 2. Initialize / load cached embeddings
        self.embeddings = embedder_manager.embed_chunks(self.chunks, model_key=self.model_key)

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        alpha: float = DEFAULT_HYBRID_ALPHA
    ) -> List[Dict]:
        """
        Returns top-k video segments using weighted reciprocal rank fusion.
        alpha weights the dense ranking (0.0 = BM25 only, 1.0 = dense only).
        Ranks cover all matching chunks before temporal NMS. RRF scores are
        scaled by k + 1 for RAG bonuses. Disabled branches report a score of 0.
        The scaled score is a ranking score, not a calibrated probability.
        """
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if not self.chunks or not query.strip() or top_k <= 0:
            return []

        query_tokens = tokenize_text(query)
        rrf_scores = np.zeros(len(self.chunks))
        dense_scores = np.zeros_like(rrf_scores)
        bm25_norm_scores = np.zeros_like(rrf_scores)

        if alpha > 0:
            query_vec = embedder_manager.embed_query(query, model_key=self.model_key)
            dense_scores = np.clip(np.dot(self.embeddings, query_vec), 0.0, 1.0)
            rrf_scores += alpha * _reciprocal_rank_scores(dense_scores, dense_scores > 0)

        if alpha < 1 and query_tokens and self.bm25 is not None:
            # Small corpora can give matching terms zero or negative BM25 scores.
            terms = set(query_tokens)
            matches = np.array([not terms.isdisjoint(tokens) for tokens in self.tokenized_corpus])
            raw = np.asarray(self.bm25.get_scores(query_tokens))
            rrf_scores += (1 - alpha) * _reciprocal_rank_scores(raw, matches)

            # Normalization is only for the API diagnostics.
            low, high = raw.min(), raw.max()
            if high > low:
                bm25_norm_scores = (raw - low) / (high - low)
            elif high > 0:
                bm25_norm_scores.fill(0.5)

        ranked_indices = np.argsort(-rrf_scores, kind="stable")
        ranked_indices = ranked_indices[rrf_scores[ranked_indices] > 0]
        selected = self._temporal_nms(ranked_indices, top_k)
        results = []
        for rank, idx in enumerate(selected, start=1):
            chunk = self.chunks[idx]
            
            # Extract key matching words for evidence explanation
            chunk_tokens = set(self.tokenized_corpus[idx])
            matched_words = [tok for tok in query_tokens if tok in chunk_tokens]
            
            evidence_summary = f"Từ khóa trùng khớp: {len(matched_words)}"
            if matched_words:
                evidence_summary += f" ({', '.join(matched_words[:4])})"
            if alpha > 0:
                evidence_summary = f"Cosine: {dense_scores[idx]:.3f}, {evidence_summary}"

            results.append({
                "rank": rank,
                "chunk_id": chunk["chunk_id"],
                "start": chunk["start"],
                "end": chunk["end"],
                "duration": chunk["duration"],
                "start_str": chunk["start_str"],
                "end_str": chunk["end_str"],
                "text": chunk["text"],
                "score": round(float(rrf_scores[idx] * (DEFAULT_RRF_K + 1)), 6),
                "rrf_score": round(float(rrf_scores[idx]), 10),
                "dense_score": round(float(dense_scores[idx]), 4),
                "bm25_score": round(float(bm25_norm_scores[idx]), 4),
                "matched_keywords": matched_words,
                "evidence": evidence_summary,
                "slide_title": chunk.get("slide_title", ""),
                "ocr_keywords": chunk.get("ocr_keywords", ""),
                "ocr_text": chunk.get("ocr_text", ""),
                "keyframe_url": chunk.get("keyframe_url"),
                "keyframe_timestamp": chunk.get("keyframe_timestamp"),
                "keyframe_timestamp_str": chunk.get("keyframe_timestamp_str")
            })

        return results

    def _temporal_nms(self, ranked_indices: np.ndarray, top_k: int, iou_threshold: float = 0.6) -> List[int]:
        """Select diverse intervals before building the result payloads."""
        selected = []
        intervals = []
        for idx in ranked_indices:
            chunk = self.chunks[idx]
            interval = (chunk["start"], chunk["end"])
            if any(compute_temporal_iou(interval, other) >= iou_threshold for other in intervals):
                continue
            selected.append(int(idx))
            intervals.append(interval)
            if len(selected) >= top_k:
                break
        return selected
