"""Lazy CPU INT8 Marian translation with a project-local Hugging Face cache."""
import json
import os
from threading import Lock

from backend.config import CACHE_DIR, TRANSLATION_MODELS


class TranslationUnavailable(RuntimeError):
    pass


class TranslationManager:
    def __init__(self):
        self._models = {}
        self._lock = Lock()

    def get_model(self, model_key):
        if model_key not in TRANSLATION_MODELS:
            raise ValueError("Unsupported translation model")
        with self._lock:
            if model_key not in self._models:
                try:
                    import ctranslate2
                    from huggingface_hub import snapshot_download
                    from transformers import MarianTokenizer

                    meta = TRANSLATION_MODELS[model_key]
                    options = {"cache_dir": str(CACHE_DIR / "huggingface")}
                    if os.environ.get("HF_TOKEN"):
                        options["token"] = os.environ["HF_TOKEN"]
                    model_path = snapshot_download(
                        meta["name"],
                        allow_patterns=["config.json", "model.bin", "shared_vocabulary.json"],
                        **options,
                    )
                    tokenizer_path = snapshot_download(
                        meta["tokenizer"],
                        allow_patterns=["*.json", "*.spm"],
                        **options,
                    )
                    tokenizer = MarianTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
                    # CT2 may omit the padding token from its vocabulary.
                    with open(os.path.join(model_path, "shared_vocabulary.json"), encoding="utf-8") as handle:
                        vocabulary = json.load(handle)
                    if any(tokenizer.convert_tokens_to_ids(token) != index
                           for index, token in enumerate(vocabulary)):
                        raise ValueError("Tokenizer vocabulary does not match the CT2 model")
                    translator = ctranslate2.Translator(
                        model_path, device="cpu", compute_type="int8", intra_threads=4,
                    )
                    self._models[model_key] = (translator, tokenizer)
                except Exception:
                    # Do not expose Hub exceptions, which can contain credentials.
                    raise TranslationUnavailable(
                        "Không thể tải model dịch. Kiểm tra kết nối, HF_TOKEN và các thư viện phụ thuộc."
                    ) from None
            return self._models[model_key]

    def translate(self, texts, model_key):
        translator, tokenizer = self.get_model(model_key)
        sources = [tokenizer.convert_ids_to_tokens(tokenizer.encode(text)) for text in texts]
        if any(len(tokens) > 512 for tokens in sources):
            raise ValueError("Mỗi đoạn dịch chỉ được chứa tối đa 512 token; hãy chia nhỏ văn bản.")
        results = translator.translate_batch(
            sources, beam_size=4, max_input_length=512, max_decoding_length=512,
        )
        return [tokenizer.decode(tokenizer.convert_tokens_to_ids(result.hypotheses[0]),
                                 skip_special_tokens=True) for result in results]


translation_manager = TranslationManager()
