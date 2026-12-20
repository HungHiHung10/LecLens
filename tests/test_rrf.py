import unittest
from unittest.mock import Mock, patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.audio.subtitle_parser import seconds_to_timestamp
from backend.config import DEFAULT_RRF_K
from backend.core.searcher import LectureSearchEngine, embedder_manager
from backend.core.video_grounding_rag import VideoGroundingRAG
from backend.routers.search import router
from backend.routers.system import router as system_router
from backend.state import current_state


class TestReciprocalRankFusion(unittest.TestCase):
    def setUp(self):
        query_patch = patch.object(embedder_manager, "embed_query", return_value=np.array([1.0]))
        self.query_mock = query_patch.start()
        self.addCleanup(query_patch.stop)

    def make_engine(self, dense_scores, bm25_scores, texts=None, starts=None):
        texts = texts or ["Shared term in a lecture sentence."] * len(dense_scores)
        starts = starts if starts is not None else [i * 50.0 for i in range(len(texts))]
        chunks = [
            {
                "chunk_id": f"chunk_{i}", "text": text,
                "start": start, "end": start + 20.0, "duration": 20.0,
                "start_str": seconds_to_timestamp(start),
                "end_str": seconds_to_timestamp(start + 20.0),
            }
            for i, (text, start) in enumerate(zip(texts, starts))
        ]
        with patch.object(embedder_manager, "embed_chunks", return_value=np.array(dense_scores)[:, None]):
            engine = LectureSearchEngine(chunks)
        engine.bm25 = Mock()
        engine.bm25.get_scores.return_value = np.array(bm25_scores)
        return engine

    def test_fusion_uses_ranks_and_exposes_raw_and_scaled_scores(self):
        engine = self.make_engine([0.99, 0.2, 0.1], [1.0, 3.0, 2.0])
        results = engine.search("term", alpha=0.5)
        self.assertEqual([r["chunk_id"] for r in results], ["chunk_1", "chunk_0", "chunk_2"])
        expected = 0.5 / (DEFAULT_RRF_K + 2) + 0.5 / (DEFAULT_RRF_K + 1)
        self.assertAlmostEqual(results[0]["rrf_score"], expected, places=9)
        self.assertAlmostEqual(results[0]["score"], expected * (DEFAULT_RRF_K + 1), places=6)

        # Changing magnitudes without changing ranks must preserve fusion.
        engine.embeddings = np.array([[0.8], [0.79], [0.05]])
        engine.bm25.get_scores.return_value = np.array([100.0, 9000.0, 8000.0])
        rescaled = engine.search("term", alpha=0.5)
        self.assertEqual(
            [(r["chunk_id"], r["rrf_score"]) for r in results],
            [(r["chunk_id"], r["rrf_score"]) for r in rescaled],
        )

    def test_alpha_preserves_dense_and_sparse_modes(self):
        engine = self.make_engine([0.9, 0.5, 0.2], [1.0, 3.0, 2.0])
        self.assertEqual(engine.search("term", alpha=1.0)[0]["chunk_id"], "chunk_0")
        self.assertEqual(engine.search("term", alpha=0.0)[0]["chunk_id"], "chunk_1")
        for alpha in (-0.1, 1.1, float("nan")):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                engine.search("term", alpha=alpha)

    def test_disabled_branch_skips_query_scoring(self):
        engine = self.make_engine([0.9, 0.2], [1.0, 2.0])
        sparse = engine.search("term", alpha=0.0)
        self.query_mock.assert_not_called()
        self.assertEqual(sparse[0]["dense_score"], 0.0)

        engine.bm25.get_scores.reset_mock()
        dense = engine.search("term", alpha=1.0)
        engine.bm25.get_scores.assert_not_called()
        self.assertEqual(dense[0]["bm25_score"], 0.0)

    def test_empty_token_corpus_can_still_use_dense_search(self):
        chunks = self.make_engine([0.9], [0.0], texts=["a"]).chunks
        with patch.object(embedder_manager, "embed_chunks", return_value=np.array([[0.9]])):
            engine = LectureSearchEngine(chunks)
        self.assertIsNone(engine.bm25)
        self.assertEqual(engine.search("term", alpha=0.0), [])
        self.assertEqual(engine.search("term")[0]["chunk_id"], "chunk_0")

    def test_missing_keyword_matches_do_not_add_arbitrary_ranks(self):
        engine = self.make_engine([0.2, 0.9, 0.5], [0.0, 0.0, 0.0])
        results = engine.search("unmatched", alpha=0.7)
        self.assertEqual([r["chunk_id"] for r in results], ["chunk_1", "chunk_2", "chunk_0"])
        self.assertAlmostEqual(results[0]["rrf_score"], 0.7 / (DEFAULT_RRF_K + 1), places=9)
        self.assertEqual(engine.search("unmatched", alpha=0.0), [])

    def test_equal_scores_receive_equal_contributions(self):
        engine = self.make_engine([0.5, 0.5, 0.5], [2.0, 2.0, 2.0])
        results = engine.search("term")
        self.assertEqual([r["chunk_id"] for r in results], ["chunk_0", "chunk_1", "chunk_2"])
        self.assertEqual(len({r["rrf_score"] for r in results}), 1)
        self.assertAlmostEqual(results[0]["rrf_score"], 1.0 / (DEFAULT_RRF_K + 2), places=9)

    def test_actual_bm25_matches_survive_zero_or_negative_idf(self):
        engine = self.make_engine(
            [0.0, 0.0, 0.0], [-0.5, 0.0, 0.0],
            texts=["term", "unrelated", "another"],
        )
        for matching_score in (-0.5, 0.0):
            with self.subTest(matching_score=matching_score):
                engine.bm25.get_scores.return_value = np.array([matching_score, 0.0, 0.0])
                results = engine.search("term", alpha=0.0)
                self.assertEqual([r["chunk_id"] for r in results], ["chunk_0"])
        self.assertEqual(engine.search("absent"), [])

    def test_nms_can_fill_top_k_after_many_overlapping_candidates(self):
        engine = self.make_engine(
            [0.9, 0.8, 0.7, 0.6, 0.5, 0.4], [0.0] * 6,
            starts=[0.0, 0.0, 0.0, 0.0, 0.0, 100.0],
        )
        results = engine.search("term", top_k=2, alpha=1.0)
        self.assertEqual([r["chunk_id"] for r in results], ["chunk_0", "chunk_5"])
        self.assertEqual([r["rank"] for r in results], [1, 2])

    def test_empty_queries_corpora_and_nonpositive_limits(self):
        engine = self.make_engine([0.8], [1.0])
        self.assertEqual(engine.search("   "), [])
        self.assertEqual(engine.search("term", top_k=0), [])
        self.assertEqual(engine.search("term", top_k=-1), [])
        engine.chunks = []
        self.assertEqual(engine.search("term"), [])
        self.query_mock.assert_not_called()

    def test_search_and_rag_api_use_rrf_with_existing_payloads(self):
        engine = self.make_engine([0.99, 0.2, 0.1], [1.0, 3.0, 2.0])
        rag = VideoGroundingRAG(engine, engine.chunks)
        app = FastAPI()
        app.include_router(router)
        app.include_router(system_router)
        with patch.dict(current_state, {"search_engine": engine, "rag_engine": rag}):
            with TestClient(app) as client:
                response = client.post("/api/search", json={"query": "term", "alpha": 0.5})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["results"][0]["chunk_id"], "chunk_1")
                self.assertIn("rrf_score", response.json()["results"][0])

                response = client.post("/api/rag/ask", json={
                    "query": "term", "alpha": 0.5, "use_query_expansion": False,
                })
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["primary_grounding"]["start"], 50.0)
                self.assertTrue(response.json()["evidence_citations"])

                for endpoint in ("/api/search", "/api/rag/ask"):
                    response = client.post(endpoint, json={"query": "term", "alpha": 1.5})
                    self.assertEqual(response.status_code, 422)
                    response = client.post(endpoint, json={"query": "term", "alpha": None})
                    self.assertEqual(response.status_code, 200)

                response = client.post("/api/benchmark/run?alpha=-0.1")
                self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
