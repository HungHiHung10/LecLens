import unittest

from backend.core.multimodal_indexer import enrich_chunks_with_multimodal_metadata
from backend.vision.vision_extractor import vision_extractor

class TestVisionExtractor(unittest.TestCase):
    def test_singleton_initialization(self):
        self.assertIsNotNone(vision_extractor)

    def test_nonexistent_video_returns_empty(self):
        kfs = vision_extractor.extract_slide_keyframes(
            video_path="nonexistent_video.mp4",
            video_id="mock_video"
        )
        self.assertEqual(kfs, [])

    def test_get_keyframe_for_timestamp(self):
        mock_keyframes = [
            {"timestamp": 10.0, "timestamp_str": "00:10", "slide_title": "Intro"},
            {"timestamp": 60.0, "timestamp_str": "01:00", "slide_title": "Architecture"},
            {"timestamp": 120.0, "timestamp_str": "02:00", "slide_title": "Conclusion"}
        ]
        kf = vision_extractor.get_keyframe_for_timestamp(mock_keyframes, 75.0)
        self.assertIsNotNone(kf)
        self.assertEqual(kf["slide_title"], "Architecture")

        kf_start = vision_extractor.get_keyframe_for_timestamp(mock_keyframes, 5.0)
        self.assertEqual(kf_start["slide_title"], "Intro")


class TestMultimodalIndex(unittest.TestCase):
    def setUp(self):
        self.chunk = {"start": 0, "end": 30, "text": "Overfitting xảy ra khi nào?"}

    def test_no_slide_preserves_transcript_without_inferred_keywords(self):
        result, = enrich_chunks_with_multimodal_metadata([self.chunk])
        self.assertEqual(result["semantic_metadata_text"], self.chunk["text"])
        self.assertEqual(result["slide_title"], "")
        self.assertEqual(result["ocr_keywords"], "")
        self.assertNotIn("slide_title", self.chunk)

    def test_cached_placeholders_keep_image_without_affecting_search(self):
        for placeholder in ("Slide Content", "Nội dung Slide", None):
            frame = {"slide_title": "Slide 1 (00:05)", "ocr_keywords": placeholder,
                     "timestamp": 5, "image_url": "/keyframes/test.jpg"}
            result, = enrich_chunks_with_multimodal_metadata([self.chunk], [frame])
            self.assertEqual(result["semantic_metadata_text"], self.chunk["text"])
            self.assertEqual(result["keyframe_url"], frame["image_url"])
            self.assertEqual(result["keyframe_timestamp"], 5)

    def test_slide_text_and_keywords(self):
        frame = {"slide_title": "Slide design", "timestamp": 5,
                 "ocr_text": "Validation loss", "ocr_keywords": ["Validation", "loss"]}
        result, = enrich_chunks_with_multimodal_metadata([self.chunk], [frame])
        self.assertEqual(result["ocr_keywords"], "Validation, loss")
        self.assertEqual(result["semantic_metadata_text"].splitlines(),
                         ["Slide design", "Validation loss", self.chunk["text"]])

    def test_nearby_slide_with_keywords_only(self):
        frames = [{"timestamp": 0}, {"timestamp": 20, "slide_title": "Mô hình",
                                     "ocr_keywords": "Regularization"}]
        result, = enrich_chunks_with_multimodal_metadata([self.chunk], frames)
        self.assertEqual(result["keyframe_timestamp"], 20)
        self.assertIn("Regularization", result["semantic_metadata_text"])


if __name__ == "__main__":
    unittest.main()
