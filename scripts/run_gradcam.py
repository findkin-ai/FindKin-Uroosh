import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt
from findkin.config import FindKinConfig
from findkin.data import SyntheticIdentityDataset, stratified_identity_split
from findkin.gradcam import gradcam_embedding
from findkin.demo_inference import load_configured_encoder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="outputs/findkin_embedding.pt")
    parser.add_argument("--output", required=True, help="Fresh directory for the figure")
    args = parser.parse_args()
    output = Path(args.output)
    config_path = Path(args.model).parent / "config.json"
    config = FindKinConfig.load(config_path) if config_path.is_file() else FindKinConfig()
    if config.dataset_kind != "synthetic":
        parser.error("this diagnostic expects a synthetic checkpoint")
    model = load_configured_encoder(args.model, config)
    dataset = SyntheticIdentityDataset(config.num_synthetic_identities, config.images_per_identity,
                                       config.image_size, config.seed)
    _, _, test_set = stratified_identity_split(dataset, config.train_split, config.val_split,
                                                config.seed)
    image, label, _ = test_set[0]
    output.mkdir(parents=True, exist_ok=False)
    cam = gradcam_embedding(model, image)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(image.permute(1, 2, 0).cpu())
    axes[0].set_title(f"Query identity {label}")
    axes[1].imshow(image.permute(1, 2, 0).cpu())
    axes[1].imshow(cam.numpy(), cmap="jet", alpha=0.45)
    axes[1].set_title("Grad-CAM")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    path = output / "gradcam_demo.png"
    fig.savefig(path)
    plt.close(fig)
    report = {
        "output": str(path),
        "label": int(label),
        "data_disclosure": "Synthetic development example; not a real shortcut-learning claim.",
        "shortcut_checks_required": ["background", "glasses", "hat", "lighting"],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
