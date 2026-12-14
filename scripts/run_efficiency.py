import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from findkin.efficiency import (dynamic_quantization, measure_latency,
                                model_size_mb, structured_pruning)
from findkin.models import FindKinEmbedding


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="New CSV path")
    args = parser.parse_args()
    model = FindKinEmbedding(128)
    strategies = [
        ("baseline", model),
        ("dynamic_linear_quantized", dynamic_quantization(model)),
        ("25_percent_pruned", structured_pruning(model, 0.25)),
    ]
    rows = []
    for name, candidate in strategies:
        latency = measure_latency(candidate, batch_size=1, image_size=128, repeats=20)
        rows.append({
            "strategy": name,
            "parameters": latency["parameter_count"],
            "size_mb": model_size_mb(candidate),
            "latency_ms": latency["mean_ms"],
            "recall_at_1": "not_retrained",
        })
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(rows)


if __name__ == "__main__":
    main()
