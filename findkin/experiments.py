import argparse
import json
from pathlib import Path

from findkin.config import FindKinConfig
from findkin.train import train


def run_ablation(name: str, epochs: int, output_dir: str) -> dict:
    config = FindKinConfig(
        seed=42,
        epochs=epochs,
        output_dir=str(Path(output_dir) / name),
    )
    if name == "embedding64":
        config.embedding_dim = 64
    elif name == "synthetic_small":
        config.num_synthetic_identities = 8
        config.images_per_identity = 8
    elif name == "baseline":
        config.embedding_dim = 32
    elif name != "default":
        raise ValueError(f"Unknown ablation: {name}")
    result = train(config)
    return {"name": name, "result": result}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FindKin ablations")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--output", required=True, help="Fresh directory for the run")
    parser.add_argument("--ablations", nargs="+",
                        default=["default", "embedding64", "synthetic_small"])
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("--output already exists")
    results = [run_ablation(name, args.epochs, args.output) for name in args.ablations]
    output = Path(args.output) / "results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
