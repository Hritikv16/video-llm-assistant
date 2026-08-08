import os
import uuid
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .preprocess import preprocess_video
from .transcribe import transcribe_audio, save_transcript_to_txt
from .summarize import summarize_transcript
from .qa import VideoQA

app = FastAPI(title="Video LLM Assistant API")

DATA_ROOT = Path("data/jobs")

class AskRequest(BaseModel):
    video_id: str
    question: str

class ProcessResponse(BaseModel):
    video_id: str
    status: str
    summary_path: str | None = None
    transcript_path: str | None = None

# In-memory cache for QA objects (for demo; use DB in real app)
qa_cache = {}

@app.post("/process", response_model=ProcessResponse)
async def process_video(file: UploadFile = File(...)):
    job_id = str(uuid.uuid4())
    job_dir = DATA_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    video_path = job_dir / "input.mp4"
    with open(video_path, "wb") as f:
        f.write(await file.read())

    # Preprocess
    pre = preprocess_video(str(video_path), str(job_dir / "processed"))
    audio_path = pre["audio_path"]

    # Transcribe
    transcript = transcribe_audio(audio_path, model_name="base")
    transcript_txt = str(Path(audio_path).with_suffix(".txt"))
    save_transcript_to_txt(transcript, transcript_txt)

    if not transcript["segments"]:
        # No speech; still return job, but no summary/QA
        return ProcessResponse(
            video_id=job_id,
            status="no_speech_detected",
            transcript_path=transcript_txt,
            summary_path=None,
        )

    # Summarize
    summary_txt = str(Path(transcript_txt).with_name("summary.txt"))
    summarize_transcript(transcript_txt, summary_txt)

    # Initialize QA (cached)
    qa = VideoQA(transcript_txt)
    qa_cache[job_id] = qa

    return ProcessResponse(
        video_id=job_id,
        status="ok",
        transcript_path=transcript_txt,
        summary_path=summary_txt,
    )

@app.get("/summary/{video_id}")
async def get_summary(video_id: str):
    if video_id not in qa_cache:
        # Try to infer from data/jobs structure if needed; for demo, require in cache
        raise HTTPException(status_code=404, detail="Video not found or not processed yet.")
    qa_obj = qa_cache[video_id]
    # For now, just return a placeholder; in a fuller version, store summary text
    return {"video_id": video_id, "message": "Summary available at summary.txt in job folder."}

@app.post("/ask")
async def ask_question(req: AskRequest):
    if req.video_id not in qa_cache:
        raise HTTPException(status_code=404, detail="Video not found or not processed yet.")
    qa_obj = qa_cache[req.video_id]
    answer = qa_obj.ask(req.question)
    return {"video_id": req.video_id, "question": req.question, "answer": answer}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
