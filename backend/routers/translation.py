from typing import Annotated, List, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from backend.config import TRANSLATION_MODELS
from backend.core.translator import TranslationUnavailable, translation_manager

router = APIRouter(tags=["Translation"])


class TranslationRequest(BaseModel):
    texts: List[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10000)]] = Field(min_length=1, max_length=32)
    model_key: Literal["vi2en", "en2vi"]


@router.get("/api/translation/models")
def list_translation_models():
    return {"models": TRANSLATION_MODELS}


@router.post("/api/translate")
def translate(req: TranslationRequest):
    try:
        translations = translation_manager.translate(req.texts, req.model_key)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
    except TranslationUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error)) from None
    meta = TRANSLATION_MODELS[req.model_key]
    return {"model_key": req.model_key, "model": meta["name"],
            "source_lang": meta["source_lang"], "target_lang": meta["target_lang"],
            "translations": translations}
