import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.audio.audio_transcriber import fetch_youtube_transcript
from backend.audio.subtitle_parser import format_srt
from backend.config import BASE_DIR, SAMPLES_DIR


def main():
    content = format_srt(fetch_youtube_transcript("rjbkWSTjHzM"))
    stem = "Lecture-8-Data-Splits-Models-Cross-Validation-Stanford-CS229-Machine-Learning-Au"
    for path in (
        SAMPLES_DIR / "stanford_cs229_lecture_8.srt",
        SAMPLES_DIR / f"{stem}.srt",
        SAMPLES_DIR / f"{stem}_002_720p.srt",
        BASE_DIR / f"{stem}.srt",
    ):
        path.write_text(content, encoding="utf-8")
        print(f"Generated: {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
