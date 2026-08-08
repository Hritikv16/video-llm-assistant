import os
import subprocess
from pathlib import Path

def ensure_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def extract_audio(video_path: str, audio_path: str) -> None:
    (
        subprocess.run([
            "ffmpeg",
            "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            "-y",
            audio_path
        ], check=True)
    )

def extract_frames(video_path: str, frames_dir: str, fps: int = 1) -> None:
    ensure_dir(frames_dir)
    pattern = os.path.join(frames_dir, "frame_%04d.png")
    subprocess.run([
        "ffmpeg",
        "-i", video_path,
        "-vf", f"fps={fps}",
        "-qscale:v", "2",
        "-y",
        pattern
    ], check=True)

def preprocess_video(video_path: str, output_dir: str, fps: int = 1) -> dict:
    out = ensure_dir(output_dir)
    video_name = Path(video_path).stem

    dest_video = out / f"{video_name}.mp4"
    audio_path = out / "audio.wav"
    frames_dir = out / "frames"

    subprocess.run(["cp", video_path, str(dest_video)], check=False)

    extract_audio(video_path, str(audio_path))
    extract_frames(video_path, str(frames_dir), fps=fps)

    return {
        "video_path": str(dest_video),
        "audio_path": str(audio_path),
        "frames_dir": str(frames_dir),
    }

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python -m app.preprocess <video_path> <output_dir>")
        sys.exit(1)

    video_path = sys.argv[1]
    output_dir = sys.argv[2]

    result = preprocess_video(video_path, output_dir)
    print("Preprocessing done:")
    for k, v in result.items():
        print(f"  {k}: {v}")
