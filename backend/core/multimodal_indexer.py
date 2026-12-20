import re
from typing import Dict, List, Optional

from backend.vision.vision_extractor import vision_extractor


def _slide_title(frame: Dict) -> str:
    title = (frame.get("slide_title") or "").strip()
    # Cached frames without a title have a generated number and optional timestamp.
    return "" if re.fullmatch(r"Slide \d+(?: \([\d:.,]+\))?", title) else title


def _ocr_keywords(frame: Dict) -> str:
    keywords = frame.get("ocr_keywords") or []
    if isinstance(keywords, str):
        keywords = keywords.split(",")
    placeholders = {"Slide Content", "Nội dung Slide", ""}
    return ", ".join(k.strip() for k in keywords if k and k.strip() not in placeholders)


def enrich_chunks_with_multimodal_metadata(
    chunks: List[Dict], keyframes: Optional[List[Dict]] = None
) -> List[Dict]:
    """Attach slide evidence and use the original transcript when none is available."""
    frames = keyframes or []
    enriched = []
    for chunk in chunks:
        midpoint = (chunk["start"] + chunk["end"]) / 2
        frame = vision_extractor.get_keyframe_for_timestamp(frames, midpoint) or {}
        if frame and not _slide_title(frame):
            frame = next((
                candidate for candidate in frames
                if chunk["start"] - 5 <= candidate["timestamp"] <= chunk["end"] + 15
                and _slide_title(candidate)
            ), frame)

        title = _slide_title(frame)
        keywords = _ocr_keywords(frame)
        ocr = (frame.get("ocr_text") or "").strip()
        parts = [title, ocr or keywords, chunk["text"]]
        enriched.append({
            **chunk,
            "slide_title": title,
            "ocr_keywords": keywords,
            "ocr_text": ocr,
            "keyframe_url": frame.get("image_url"),
            "keyframe_timestamp": frame.get("timestamp"),
            "keyframe_timestamp_str": frame.get("timestamp_str"),
            "semantic_metadata_text": "\n".join(part for part in parts if part),
        })
    return enriched
