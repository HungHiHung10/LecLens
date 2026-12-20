import unittest
from backend.audio.subtitle_parser import format_srt, parse_srt_or_vtt
from backend.audio.chunker import create_temporal_chunks
from backend.core.searcher import LectureSearchEngine
from backend.config import SAMPLES_DIR


class TestSubtitleCache(unittest.TestCase):
    def test_srt_round_trip_preserves_subsecond_boundaries(self):
        cue = {"start": 59.75, "end": 60.25, "text": "Ví dụ ngắn"}
        output = format_srt([cue])
        self.assertIn("00:00:59,750 --> 00:01:00,250", output)
        parsed, = parse_srt_or_vtt(output)
        for field, value in cue.items():
            self.assertEqual(parsed[field], value)


class TestSearchEngine(unittest.TestCase):
    def setUp(self):
        sample_file = SAMPLES_DIR / "machine_learning_intro_vi.srt"
        subs = parse_srt_or_vtt(sample_file)
        self.chunks = create_temporal_chunks(subs, window_seconds=30.0, stride_seconds=15.0)
        self.engine = LectureSearchEngine(self.chunks, model_key="vietnamese-sbert")

    def test_overfitting_search(self):
        res = self.engine.search("Mô hình bị overfitting ở đoạn nào?", top_k=3, alpha=0.7)
        self.assertGreater(len(res), 0)
        self.assertLess(res[0]["start"], 60.0)

    def test_dropout_search(self):
        res = self.engine.search("Kỹ thuật Dropout hoạt động như thế nào?", top_k=3, alpha=0.7)
        self.assertGreater(len(res), 0)
        self.assertTrue(any("Dropout" in r["text"] or "nơ-ron" in r["text"] for r in res))

if __name__ == "__main__":
    unittest.main()
