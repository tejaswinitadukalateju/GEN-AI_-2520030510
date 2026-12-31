import csv
from pathlib import Path
from config import GENERATION_DEFAULTS

SUMMARY_FILE = Path(__file__).with_name("sweep_summary.csv")

def main():
    if not SUMMARY_FILE.exists():
        print("sweep_summary.csv was not found.")
        return

    with SUMMARY_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    required = {
        "setting_id",
        "temperature",
        "top_k",
        "top_p",
        "average_keyword_hit_rate",
        "average_latency_ms",
        "average_tokens_per_second"
    }

    if not rows or not required.issubset(rows[0].keys()):
        print("CSV is empty or its columns do not match the experiment.")
        return

    try:
        for row in rows:
            for key in required - {"setting_id"}:
                row[key] = float(row[key])
    except (TypeError, ValueError):
        print("Invalid numeric measurement in CSV.")
        return

    best = sorted(
        rows,
        key=lambda row: (
            -row["average_keyword_hit_rate"],
            row["average_latency_ms"]
        )
    )[0]

    print("\nWEEK 12 - GENERATION DEFAULT SELECTION")
    print("--------------------------------------")
    print("Measured settings:")
    for row in rows:
        print(
            f"Setting {row['setting_id']}: "
            f"hit rate={row['average_keyword_hit_rate']:.2%}, "
            f"latency={row['average_latency_ms']:.2f} ms, "
            f"speed={row['average_tokens_per_second']:.2f} tokens/sec"
        )

    print("\nRecommended setting:", best["setting_id"])
    print("Temperature:", best["temperature"])
    print("Top-k:", int(best["top_k"]))
    print("Top-p:", best["top_p"])
    print("Selection rule: highest keyword hit rate, then lower latency.")

    print("\nConfigured defaults:", GENERATION_DEFAULTS)

if __name__ == "__main__":
    main()
