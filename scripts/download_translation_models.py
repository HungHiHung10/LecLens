"""Download and validate both translation models before offline use."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import TRANSLATION_MODELS
from backend.core.translator import translation_manager


if __name__ == "__main__":
    for key in TRANSLATION_MODELS:
        translation_manager.get_model(key)
        print(f"{key}: ready")
