import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.config import BASE_DIR, SAMPLES_DIR
from backend.audio.subtitle_parser import format_srt
from backend.audio.groq_transcriber import transcribe_with_groq, get_saved_groq_key


def main():
    key = get_saved_groq_key()
    video_path = str(BASE_DIR / "Lecture-8-Data-Splits-Models-Cross-Validation-Stanford-CS229-Machine-Learning-Au.mp4")

    print(f"Bắt đầu trích xuất âm thanh và gọi Groq Whisper API...")
    print(f"File video: {video_path}")

    t0 = time.time()
    subs = transcribe_with_groq(video_path, api_key=key, model="whisper-large-v3")
    t_elapsed = time.time() - t0

    print(f"\n==========================================")
    print(f"THÀNH CÔNG: Đã trích xuất {len(subs)} câu phụ đề trong {t_elapsed:.2f} giây!")
    print(f"==========================================\n")

    print("3 câu đầu tiên:")
    for c in subs[:3]:
        print(f"  [{c['start_str']} -> {c['end_str']}]: {c['text']}")

    print("\n3 câu cuối cùng:")
    for c in subs[-3:]:
        print(f"  [{c['start_str']} -> {c['end_str']}]: {c['text']}")

    # Lưu ra file SRT
    content = format_srt(subs)
    out_paths = [
        SAMPLES_DIR / "stanford_cs229_lecture_8.srt",
        Path(video_path).with_suffix(".groq.srt"),
        Path(video_path).with_suffix(".srt")
    ]

    for out_srt in out_paths:
        out_srt.parent.mkdir(parents=True, exist_ok=True)
        out_srt.write_text(content, encoding="utf-8")
        print(f"Đã lưu phụ đề vào: {out_srt} ({out_srt.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
