import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from pathlib import Path
import textwrap

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

def load_llm(model_name: str = DEFAULT_MODEL):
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
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        top_p=0.95,
    )
    return pipe

def load_transcript_txt(txt_path: str) -> str:
    with open(txt_path, "r", encoding="utf-8") as f:
        content = f.read()
    lines = content.splitlines()
    start_idx = 0
    for i, line in enumerate(lines):
        if "=== FULL TRANSCRIPT ===" in line:
            start_idx = i + 1
            break
    text = "\n".join(lines[start_idx:]).strip()
    text = text.strip()
    return text

def chunk_text(text: str, max_chars: int = 1500) -> list[str]:
    chunks = []
    current = ""
    for sentence in text.replace("\n", " ").split(". "):
        sentence = sentence.strip()
        if not sentence:
            continue
        candidate = current + (" " if current else "") + sentence + "."
        if len(candidate) > max_chars and current:
            chunks.append(current.strip())
            current = sentence + "."
        else:
            current = candidate
    if current.strip():
        chunks.append(current.strip())
    return chunks

SUMMARY_PROMPT_TEMPLATE = textwrap.dedent("""
You are a video summarization assistant. Below is a transcript excerpt from a video.

Produce a concise bullet-point summary of the key ideas in this excerpt.
Keep it clear and factual. Do not add information that is not in the text.

Transcript excerpt:
{excerpt}

Summary:
""")

def summarize_text(pipe, text: str) -> str:
    prompt = SUMMARY_PROMPT_TEMPLATE.format(excerpt=text)
    out = pipe(prompt, truncation=True)
    generated = out[0]["generated_text"]
    summary = generated[len(prompt):].strip()
    return summary

def summarize_transcript(transcript_txt_path: str, output_path: str, model_name: str = DEFAULT_MODEL):
    text = load_transcript_txt(transcript_txt_path)
    chunks = chunk_text(text, max_chars=1500)

    print(f"Loading LLM: {model_name} (first time will download weights)...")
    pipe = load_llm(model_name)

    chapter_summaries = []
    for i, chunk in enumerate(chunks, start=1):
        print(f"Summarizing chunk {i}/{len(chunks)}...")
        s = summarize_text(pipe, chunk)
        chapter_summaries.append(f"Chapter {i}:\n{s}")

    full_summary = "\n\n".join(chapter_summaries)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("=== VIDEO SUMMARY (CHAPTER-WISE) ===\n\n")
        f.write(full_summary + "\n")

    print(f"Summary saved to: {output_path}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) not in [2, 3]:
        print("Usage: python -m app.summarize <transcript_txt_path> [model_name]")
        print("  model_name: e.g. Qwen/Qwen2.5-1.5B-Instruct (default)")
        sys.exit(1)

    transcript_txt_path = sys.argv[1]
    model_name = sys.argv[2] if len(sys.argv) == 3 else DEFAULT_MODEL

    out_path = Path(transcript_txt_path).with_name("summary.txt")
    summarize_transcript(transcript_txt_path, str(out_path), model_name)
