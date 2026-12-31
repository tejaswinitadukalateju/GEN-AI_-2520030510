import json
import csv
import time
import urllib.request
import urllib.error
from collections import defaultdict

MODEL = "llama3.2:1b"
API_URL = "http://localhost:11434/api/generate"
REPETITIONS = 2

CONFIGURATIONS = [
    {"setting_id": "A", "temperature": 0.2, "top_k": 20, "top_p": 0.8},
    {"setting_id": "B", "temperature": 0.7, "top_k": 40, "top_p": 0.9},
    {"setting_id": "C", "temperature": 1.0, "top_k": 60, "top_p": 0.95}
]

def generate(prompt, config, seed):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": config["temperature"],
            "top_k": config["top_k"],
            "top_p": config["top_p"],
            "seed": seed,
            "num_predict": 150
        }
    }

    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    start = time.perf_counter()

    with urllib.request.urlopen(request, timeout=300) as response:
        result = json.loads(response.read().decode("utf-8"))

    elapsed = time.perf_counter() - start
    latency = result.get("total_duration", 0) / 1000000
    eval_count = result.get("eval_count", 0)
    eval_duration = result.get("eval_duration", 0)

    speed = eval_count / (eval_duration / 1000000000) if eval_duration else 0

    return result.get("response", "").strip(), latency if latency else elapsed * 1000, eval_count, speed

def main():
    with open("golden.json", "r", encoding="utf-8-sig") as file:
        questions = json.load(file)

    raw_rows = []
    grouped = defaultdict(list)

    total_runs = len(CONFIGURATIONS) * len(questions) * REPETITIONS
    current_run = 0

    print("Model:", MODEL)
    print("Total experiment runs:", total_runs)

    for config in CONFIGURATIONS:
        for question in questions:
            for repetition in range(1, REPETITIONS + 1):
                current_run += 1
                seed = 40 + repetition

                print(
                    f"Run {current_run}/{total_runs}: "
                    f"Setting {config['setting_id']}, "
                    f"Question {question['id']}, "
                    f"Repetition {repetition}"
                )

                output, latency, token_count, speed = generate(
                    question["prompt"], config, seed
                )

                expected = question["expected_keywords"]
                matched = [
                    word for word in expected
                    if word.lower() in output.lower()
                ]
                hit_rate = len(matched) / len(expected) if expected else 0

                row = {
                    "setting_id": config["setting_id"],
                    "temperature": config["temperature"],
                    "top_k": config["top_k"],
                    "top_p": config["top_p"],
                    "prompt_id": question["id"],
                    "repetition": repetition,
                    "seed": seed,
                    "response": output,
                    "matched_keywords": ";".join(matched),
                    "keyword_hit_rate": round(hit_rate, 4),
                    "latency_ms": round(latency, 2),
                    "eval_count": token_count,
                    "tokens_per_second": round(speed, 2)
                }

                raw_rows.append(row)
                grouped[config["setting_id"]].append(row)

    with open("sweep_raw.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    summary_rows = []

    for config in CONFIGURATIONS:
        rows = grouped[config["setting_id"]]
        count = len(rows)

        summary_rows.append({
            "setting_id": config["setting_id"],
            "temperature": config["temperature"],
            "top_k": config["top_k"],
            "top_p": config["top_p"],
            "runs": count,
            "average_keyword_hit_rate": round(
                sum(r["keyword_hit_rate"] for r in rows) / count, 4
            ),
            "average_latency_ms": round(
                sum(r["latency_ms"] for r in rows) / count, 2
            ),
            "average_tokens_per_second": round(
                sum(r["tokens_per_second"] for r in rows) / count, 2
            )
        })

    with open("sweep_summary.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nExperiment completed successfully.")
    print("Raw measurements saved to sweep_raw.csv")
    print("Summary saved to sweep_summary.csv")
    print("\nSummary:")

    for row in summary_rows:
        print(row)

if __name__ == "__main__":
    try:
        main()
    except urllib.error.URLError as error:
        print("\nCould not connect to Ollama.")
        print("Check that Ollama is running.")
        print("Details:", error)
    except Exception as error:
        print("\nExperiment stopped because of an error:")
        print(error)
