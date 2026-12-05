"""
Experiment 10: BERT vs DistilGPT-2 vs Flan-T5
FastAPI web application for comparing three transformer models on DSA questions.

Run from this folder:
    python -m pip install -r requirements.txt
    python -m uvicorn app:app --reload

Then open:
    http://127.0.0.1:8000
    http://127.0.0.1:8000/docs
"""

import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    pipeline,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Experiment 10 - Transformer Model Comparison")

print("Loading models. The first run may take several minutes...")
bert = pipeline("fill-mask", model="bert-base-uncased")
gpt2 = pipeline("text-generation", model="distilgpt2")
flan_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
flan_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
print("Models ready.")


GOLDEN = [
    {
        "question": "Which data structure uses LIFO order?",
        "expected": "stack",
        "cloze": "The data structure that uses LIFO order is a [MASK].",
        "stem": "The data structure that uses LIFO order is a",
    },
    {
        "question": "Which data structure uses FIFO order?",
        "expected": "queue",
        "cloze": "The data structure that uses FIFO order is a [MASK].",
        "stem": "The data structure that uses FIFO order is a",
    },
    {
        "question": "Which search halves a sorted array at every step?",
        "expected": "binary",
        "cloze": "The search that halves a sorted array at every step is [MASK] search.",
        "stem": "The search that halves a sorted array at every step is called",
    },
    {
        "question": "Which graph traversal uses a queue?",
        "expected": "breadth",
        "cloze": "The graph traversal that uses a queue is [MASK]-first search.",
        "stem": "The graph traversal that uses a queue is called",
    },
    {
        "question": "A function that calls itself is called what?",
        "expected": "recursive",
        "cloze": "A function that calls itself is called a [MASK] function.",
        "stem": "A function that calls itself is called a",
    },
]


def timed(function, *args):
    """Run a function and return its output and elapsed time in milliseconds."""
    start = time.time()
    output = function(*args)
    elapsed_ms = round((time.time() - start) * 1000)
    return output, elapsed_ms


def run_bert(cloze: str):
    output = bert(cloze, top_k=3)
    return [
        {"token": item["token_str"].strip(), "p": round(item["score"], 3)}
        for item in output
    ]


def run_gpt2(stem: str, max_new_tokens: int = 25):
    output = gpt2(
        stem,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=gpt2.tokenizer.eos_token_id,
    )[0]["generated_text"]
    return output[len(stem):].strip()


def run_flan(prompt: str, max_new_tokens: int = 40):
    inputs = flan_tokenizer(prompt, return_tensors="pt")
    output = flan_model.generate(**inputs, max_new_tokens=max_new_tokens)
    return flan_tokenizer.decode(output[0], skip_special_tokens=True)


class CompareIn(BaseModel):
    bert_text: str
    text: str
    context: Optional[str] = None


@app.get("/")
def home():
    """Serve the browser interface."""
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/compare")
def compare(body: CompareIn):
    """Compare the three models on the supplied text/question."""
    context = (body.context or "").strip()
    text = body.text.strip()

    bert_input = f"{context} {body.bert_text}".strip()
    if text.endswith("?"):
        gpt2_input = f"{context} Question: {text}\nAnswer:".strip()
        flan_input = (
            f"Context: {context}\nQuestion: {text}" if context else text
        )
    else:
        gpt2_input = f"{context} {text}".strip()
        flan_input = f"Context: {context}\n{text}" if context else text

    result = {
        "inputs": {
            "bert": bert_input,
            "gpt2": gpt2_input,
            "flan": flan_input,
        }
    }

    if "[MASK]" in bert_input:
        result["bert"], result["bert_ms"] = timed(run_bert, bert_input)
    else:
        result["bert"] = [
            {"token": "Add [MASK] to the BERT sentence", "p": 0}
        ]
        result["bert_ms"] = 0

    result["gpt2"], result["gpt2_ms"] = timed(run_gpt2, gpt2_input)
    result["flan"], result["flan_ms"] = timed(run_flan, flan_input)
    return result


@app.get("/golden")
def golden():
    """Run the five-question test set and count first-answer matches."""
    rows = []
    score = {"bert": 0, "gpt2": 0, "flan": 0}

    for item in GOLDEN:
        bert_answer = run_bert(item["cloze"])[0]["token"]
        gpt2_text = run_gpt2(item["stem"], 12)
        gpt2_answer = gpt2_text.split()[0].strip(".,") if gpt2_text else ""
        flan_words = run_flan(
            f"Answer the question in one word: {item['question']}", 10
        ).split()
        flan_answer = flan_words[0].strip(".,") if flan_words else ""

        hits = {
            "bert": bert_answer.lower().startswith(item["expected"]),
            "gpt2": gpt2_answer.lower().startswith(item["expected"]),
            "flan": flan_answer.lower().startswith(item["expected"]),
        }

        for model_name, matched in hits.items():
            score[model_name] += int(matched)

        rows.append(
            {
                "question": item["question"],
                "expected": item["expected"],
                "bert": bert_answer,
                "gpt2": gpt2_answer,
                "flan": flan_answer,
                "hits": hits,
            }
        )

    return {"rows": rows, "score": score, "total": len(GOLDEN)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
