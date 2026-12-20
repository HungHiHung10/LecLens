import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.core.translator import TranslationManager, TranslationUnavailable
from backend.routers.translation import router


class TestTranslation(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(router)
        self.client = TestClient(app)

    def test_both_directions_and_order(self):
        for key in ("vi2en", "en2vi"):
            with patch("backend.routers.translation.translation_manager.translate",
                       return_value=["first", "second"]) as translate:
                response = self.client.post("/api/translate", json={
                    "model_key": key, "texts": ["one", "two"],
                })
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["translations"], ["first", "second"])
                translate.assert_called_once_with(["one", "two"], key)

    def test_invalid_requests_do_not_load_models(self):
        with patch("backend.routers.translation.translation_manager.translate") as translate:
            for payload in (
                {"model_key": "unknown", "texts": ["hello"]},
                {"model_key": "vi2en", "texts": []},
                {"model_key": "vi2en", "texts": ["   "]},
                {"model_key": "en2vi", "texts": ["hello"] * 33},
            ):
                self.assertEqual(self.client.post("/api/translate", json=payload).status_code, 422)
            translate.assert_not_called()

    def test_load_failure_returns_503(self):
        with patch("backend.routers.translation.translation_manager.translate",
                   side_effect=TranslationUnavailable("Model unavailable")):
            response = self.client.post("/api/translate", json={
                "model_key": "vi2en", "texts": ["hello"],
            })
            self.assertEqual(response.status_code, 503)

    def test_token_limit_preserves_eos_and_rejects_truncation(self):
        manager = TranslationManager()
        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 2]
        tokenizer.convert_ids_to_tokens.return_value = ["hello", "</s>"]
        tokenizer.decode.return_value = "xin chào"
        translator = Mock()
        translator.translate_batch.return_value = [SimpleNamespace(hypotheses=[["xin", "chào"]])]
        manager._models["en2vi"] = (translator, tokenizer)
        self.assertEqual(manager.translate(["hello"], "en2vi"), ["xin chào"])
        self.assertEqual(translator.translate_batch.call_args.args[0], [["hello", "</s>"]])
        translator.reset_mock()
        tokenizer.convert_ids_to_tokens.return_value = ["token"] * 513
        with self.assertRaises(ValueError):
            manager.translate(["long text"], "en2vi")
        translator.translate_batch.assert_not_called()

    def test_list_models_is_lazy(self):
        with patch("backend.routers.translation.translation_manager.get_model") as load:
            models = self.client.get("/api/translation/models").json()["models"]
            self.assertEqual(set(models), {"vi2en", "en2vi"})
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
