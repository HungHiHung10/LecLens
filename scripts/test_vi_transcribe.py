import sys
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.config import BASE_DIR
from backend.audio.groq_transcriber import get_saved_groq_key, encode_numpy_to_mp3
from faster_whisper.audio import decode_audio
from groq import Groq


def main():
    key = get_saved_groq_key()
    client = Groq(api_key=key)

    video_path = str(BASE_DIR / "Tất cả những gì bạn cần biết về Transformer trong 35 phút.mp4")
    print("Decoding audio from minute 17 to 20...")
    audio = decode_audio(video_path, sampling_rate=16000)

    s_start = 17 * 60 * 16000
    s_end = 20 * 60 * 16000
    chunk_audio = audio[s_start:s_end]

    with TemporaryDirectory() as temp:
        tmp_mp3 = str(Path(temp) / "test_slice1.mp3")
        encode_numpy_to_mp3(chunk_audio, tmp_mp3, sr=16000, bit_rate=32000)

        print("Sending to Groq with language='vi'...")
        with open(tmp_mp3, "rb") as f:
            res = client.audio.transcriptions.create(
                file=("test_slice1.mp3", f),
                model="whisper-large-v3",
                response_format="verbose_json",
                language="vi",
                temperature=0.0
            )

    segments = getattr(res, "segments", [])
    print(f"Total segments returned: {len(segments)}")
    for seg in segments[:8]:
        start = seg.get("start") if isinstance(seg, dict) else getattr(seg, "start", 0)
        text = seg.get("text") if isinstance(seg, dict) else getattr(seg, "text", "")
        print(f"[{start:.1f}s]: {text}")


if __name__ == "__main__":
    main()
