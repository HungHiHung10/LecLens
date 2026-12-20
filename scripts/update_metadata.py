"""Rebuild cached slide titles and keywords for one lecture."""
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.config import KEYFRAMES_DIR, SAMPLES_DIR, UPLOADS_DIR
from backend.vision.vietnamese_text_enhancer import VietnameseTextEnhancer


def main(*, preview=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_id", help="Lecture folder name under data/keyframes")
    args = parser.parse_args()
    video_id = args.video_id
    if not video_id or Path(video_id).name != video_id or video_id == "..":
        parser.error("Expected a lecture folder name.")
    path = KEYFRAMES_DIR / video_id / "keyframes_metadata.json"
    if not path.is_file():
        parser.error(f"No cached slides for {video_id}")

    srt = UPLOADS_DIR / f"{video_id}.mp4.srt"
    if not srt.exists():
        srt = SAMPLES_DIR / f"{video_id}.srt"
    enhancer = VietnameseTextEnhancer(srt_path=str(srt))
    frames = json.loads(path.read_text(encoding="utf-8"))
    for index, frame in enumerate(frames, 1):
        lines = [line.strip() for line in (frame.get("ocr_text") or "").split("|") if line.strip()]
        timestamp = frame.get("timestamp_str", "00:00")
        fallback = f"Slide {index} ({timestamp})"
        frame["slide_title"] = enhancer.detect_title(lines, fallback)
        frame["ocr_keywords"] = ", ".join(enhancer.extract_keywords(lines, max_keywords=8))
        if preview:
            print(f"[{timestamp}] {frame['slide_title']} — {frame['ocr_keywords']}")

    if not preview:
        path.write_text(json.dumps(frames, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Updated {len(frames)} slides. Reload the lecture to refresh the index.")


if __name__ == "__main__":
    main()
