import whisper
from pathlib import Path

def transcribe_audio(audio_path: str, model_name: str = "base") -> dict:
    """
    Transcribe audio using Whisper.
    Returns:
      {
        "full_text": str,
        "segments": [
          {"start": float (s), "end": float (s), "text": str},
          ...
        ]
      }
    """
    model = whisper.load_model(model_name)
    result = model.transcribe(audio_path, verbose=False)
    return {
        "full_text": result["text"].strip(),
        "segments": result["segments"],  # list of dicts with start, end, text
    }

def save_transcript_to_txt(transcript: dict, output_path: str) -> None:
    """
    Save full transcript and segments as a readable text file.
    """
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("=== FULL TRANSCRIPT ===\n\n")
        f.write(transcript["full_text"] + "\n\n")
        f.write("=== SEGMENTS (with timestamps) ===\n\n")
        for seg in transcript["segments"]:
            start = seg.get("start", 0.0)
            end = seg.get("end", 0.0)
            text = seg.get("text", "").strip()
            f.write(f"[{start:.2f}s - {end:.2f}s] {text}\n")

if __name__ == "__main__":
    import sys
    if len(sys.argv) not in [2, 3]:
        print("Usage: python -m app.transcribe <audio_path> [model_name]")
        print("  model_name: tiny, base, small, medium, large (default: base)")
        sys.exit(1)

    audio_path = sys.argv[1]
    model_name = sys.argv[2] if len(sys.argv) == 3 else "base"

    print(f"Transcribing {audio_path} with Whisper model '{model_name}'...")
    transcript = transcribe_audio(audio_path, model_name)

    out_txt = Path(audio_path).with_suffix(".txt")
    save_transcript_to_txt(transcript, str(out_txt))

    print(f"Transcription saved to: {out_txt}")
    print(f"Full text (first 300 chars):\n{transcript['full_text'][:300]}...")
