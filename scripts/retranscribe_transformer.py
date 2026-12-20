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
    video_path = str(BASE_DIR / "Tất cả những gì bạn cần biết về Transformer trong 35 phút.mp4")

    print(f"Bắt đầu nhận dạng chính xác tiếng Việt cho: {Path(video_path).name}")
    t0 = time.time()
    subs = transcribe_with_groq(video_path, api_key=key, model="whisper-large-v3", language="vi")
    elapsed = time.time() - t0

    print(f"\nHoàn tất {len(subs)} câu phụ đề trong {elapsed:.2f}s!")

    content = format_srt(subs)
    out_paths = [
        SAMPLES_DIR / "transformer_35_phut_vi.srt",
        Path(video_path).with_suffix(".srt"),
    ]

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        print(f"Đã lưu: {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
