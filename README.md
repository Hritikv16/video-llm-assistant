# Video LLM Assistant

Local video assistant: transcribe, summarize, and answer questions.

## Features

- Whisper-based speech-to-text with timestamps  
- LLM-powered chapter-wise summarization  
- Retrieval-augmented Q&A over the transcript  
- FastAPI backend + Streamlit UI (fully local)

## Quick start

```bash
pip install -r requirements.txt
python -m app.main               # FastAPI backend
streamlit run ui/app_streamlit.py  # Web UI
```

## Demo

- API docs (local): http://localhost:8000/docs  
- UI (local): http://localhost:8501

## Repo

https://github.com/Hritikv16/video-llm-assistant
