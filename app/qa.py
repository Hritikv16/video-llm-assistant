import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import faiss
import numpy as np
from pathlib import Path
import textwrap

DEFAULT_LLM = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_EMBEDDER = "all-MiniLM-L6-v2"

def load_embedder(model_name: str = DEFAULT_EMBEDDER):
    return SentenceTransformer(model_name)

def load_llm(model_name: str = DEFAULT_LLM):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
    )
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
        top_p=0.95,
    )
    return pipe

def load_transcript_segments(txt_path: str) -> list[dict]:
    """
    Parse transcript file and return list of segments:
    [
      {"start": float (s), "end": float (s), "text": str},
      ...
    ]
    """
    segments = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("[") and "]" in line:
                # Format: [start_s - end_s] text
                header, text = line.split("]", 1)
                header = header.strip("[]")
                start_str, end_str = header.split("-")
                start = float(start_str.replace("s", "").strip())
                end = float(end_str.replace("s", "").strip())
                segments.append({
                    "start": start,
                    "end": end,
                    "text": text.strip(),
                })
    return segments

def build_index(segments: list[dict], embedder):
    texts = [seg["text"] for seg in segments]
    embeddings = embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product (cosine similarity with normalized vectors)
    index.add(embeddings.astype("float32"))
    return index, embeddings

def retrieve_segments(query: str, index, segments: list[dict], embedder, top_k: int = 3) -> list[dict]:
    q_emb = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores, idxs = index.search(q_emb.astype("float32"), top_k)
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        seg = segments[idx].copy()
        seg["score"] = float(score)
        results.append(seg)
    return results

QA_PROMPT_TEMPLATE = textwrap.dedent("""
You are a video Q&A assistant. Answer the user's question using ONLY the following transcript excerpts.
Include timestamps in your answer when relevant.

Excerpts:
{excerpts}

Question: {question}

Answer:
""")

def answer_question(pipe, query: str, retrieved: list[dict]) -> str:
    excerpts_text = "\n".join(
        f"[{seg['start']:.2f}s - {seg['end']:.2f}s] {seg['text']}"
        for seg in retrieved
    )
    prompt = QA_PROMPT_TEMPLATE.format(excerpts=excerpts_text, question=query)
    out = pipe(prompt, truncation=True)
    generated = out[0]["generated_text"]
    answer = generated[len(prompt):].strip()
    return answer

class VideoQA:
    def __init__(self, transcript_txt_path: str, embedder_name: str = DEFAULT_EMBEDDER, llm_name: str = DEFAULT_LLM):
        print("Loading embedder...")
        self.embedder = load_embedder(embedder_name)
        print("Loading transcript segments...")
        self.segments = load_transcript_segments(transcript_txt_path)
        print("Building FAISS index...")
        self.index, _ = build_index(self.segments, self.embedder)
        print("Loading LLM...")
        self.pipe = load_llm(llm_name)

    def ask(self, question: str, top_k: int = 3) -> str:
        retrieved = retrieve_segments(question, self.index, self.segments, self.embedder, top_k=top_k)
        return answer_question(self.pipe, question, retrieved)

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python -m app.qa <transcript_txt_path>")
        sys.exit(1)

    transcript_txt_path = sys.argv[1]
    qa = VideoQA(transcript_txt_path)

    print("\nInteractive Q&A over this video transcript.")
    print("Type your question and press Enter. Type 'quit' to exit.\n")

    while True:
        q = input("Q: ").strip()
        if q.lower() in ["quit", "exit"]:
            break
        if not q:
            continue
        ans = qa.ask(q)
        print("A:", ans, "\n")
