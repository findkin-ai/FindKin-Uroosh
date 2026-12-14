import argparse
from hashlib import sha256
import json
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

from findkin.config import FindKinConfig
from findkin.data import SyntheticIdentityDataset
from findkin.models import FindKinEmbedding
from findkin.demo_inference import load_gallery, prepare_face, rank_candidates


CSS = """
.gradio-container {max-width: 1060px !important; margin: 0 auto;}
#intro {padding: 14px 4px 6px;}
#workspace {gap: 20px;}
#workspace > div {min-width: min(310px, 100%);}
.findkin-state {
    background: var(--block-background-fill);
    border: 1px solid var(--border-color-primary);
    border-radius: 12px; padding: 14px; color: var(--body-text-color);
}
.findkin-state p {margin: 4px 0 0;}
.findkin-state[data-state="warning"] {border-left: 4px solid #a6660c;}
.findkin-state[data-state="ready"] {border-left: 4px solid #5373b9;}
.findkin-ranked {list-style: none; padding: 0; margin: 8px 0;}
.findkin-ranked li {
    display: grid; grid-template-columns: 2rem 1fr auto; align-items: center; gap: 8px;
    border-bottom: 1px solid var(--border-color-primary); padding: 9px 4px;
    color: var(--body-text-color);
}
.findkin-ranked span {font-variant-numeric: tabular-nums;}
.findkin-ranked meter {grid-column: 2 / 4; width: 100%; height: 9px; accent-color: #5373b9;}
"""


def state(title: str, body: str = "", kind: str = "neutral") -> str:
    return (f'<div class="findkin-state" role="status" data-state="{kind}">'
            f"<strong>{title}</strong><p>{body}</p></div>")


def build_demo(model_path: str, gallery_npz: str, threshold: float | None = None,
               operating_point: str | None = None):
    model_path = Path(model_path)
    config_path = model_path.parent / "config.json"
    config = FindKinConfig.load(config_path) if config_path.is_file() else FindKinConfig()
    if operating_point:
        if threshold is not None:
            raise ValueError("Choose an operating point or a manual cutoff")
        frozen = json.loads(Path(operating_point).read_text(encoding="utf-8"))
        if (frozen.get("partition") != "validation"
                or frozen.get("checkpoint_sha256") != sha256(model_path.read_bytes()).hexdigest()
                or frozen.get("manifest_sha256") != config.face_source[2]
                or Path(gallery_npz).resolve() != model_path.with_name("gallery.npz").resolve()):
            raise ValueError("The operating point must match the checkpoint and its saved validation gallery")
        if frozen.get("gallery_sha256") and frozen["gallery_sha256"] != sha256(Path(gallery_npz).read_bytes()).hexdigest():
            raise ValueError("The gallery bytes do not match the frozen operating point")
        threshold = float(frozen["models"]["trained_cnn"]["threshold"])
    threshold = config.reject_threshold if threshold is None else threshold
    if not np.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
        raise ValueError("The demo cosine cutoff must be in [-1, 1]")
    if config.image_size < 4:
        raise ValueError("The configured image size must be at least 4")
    gallery_vectors, gallery_labels = load_gallery(gallery_npz, config.embedding_dim)
    model = FindKinEmbedding(config.embedding_dim, spatial_bins=config.spatial_bins)
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()
    identity_count = int(np.unique(gallery_labels).size)
    is_synthetic = config.dataset_kind == "synthetic"
    benchmark = (
        "Use the built-in synthetic example or your own generated images."
        if is_synthetic else
        "This local research interface uses an authorized reference gallery. Keep dataset images private."
    )
    waiting = state("Waiting for a query", "Upload an image or use the synthetic example if available.")

    def predict(upload):
        if upload is None:
            return state("Choose an image first"), "", ""
        if (not isinstance(upload, np.ndarray) or upload.ndim != 3
                or upload.shape[2] not in (3, 4) or not upload.size
                or upload.dtype != np.uint8):
            return state("Image could not be read", "Choose a PNG or JPEG image.", "warning"), "", ""

        query = prepare_face(Image.fromarray(upload), config.image_size)
        ranked = rank_candidates(model, query, gallery_vectors, gallery_labels)
        candidates = []
        for _, label, score in ranked:
            candidates.append(
                f"<li><span>{len(candidates) + 1}</span><strong>ID {label:02d}</strong>"
                f"<span>{score:.4f}</span><meter min='-1' max='1' value='{score:.6f}' "
                f"aria-label='Cosine similarity for identity {label}'></meter></li>"
            )

        top = ranked[0][2]
        if top < threshold:
            status = state("Below the demo cutoff", "The leading candidate was rejected. Review image quality and evidence independently.", "warning")
        else:
            status = state(
                "Candidate above the demo cutoff", "The score measures similarity. Verify independently through authorized human review.",
                "ready",
            )
        return status, f"<ol class='findkin-ranked'>{''.join(candidates)}</ol>", f"{top:.4f}"

    theme = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate")
    with gr.Blocks(title="FindKin Retrieval Lab", theme=theme, css=CSS, analytics_enabled=False) as interface:
        gr.Markdown(
            "# FindKin Retrieval Lab\n"
            "Compare a query image with an enrolled gallery. " + benchmark,
            elem_id="intro",
        )
        with gr.Row(elem_id="workspace"):
            with gr.Column():
                image_input = gr.Image(type="numpy", image_mode="RGB", label="Query image",
                                       sources=["upload", "clipboard"], height=340)
                with gr.Row():
                    analyze = gr.Button("Find candidates", variant="primary")
                    clear = gr.Button("Clear")
                if is_synthetic:
                    example = gr.Button("Load synthetic example", variant="secondary")
            with gr.Column():
                gr.Markdown("## Candidate ranking")
                status_output = gr.HTML(waiting, padding=False)
                results_output = gr.HTML(padding=False)
                score_output = gr.Textbox(value="", placeholder="Awaiting query",
                                          label="Top cosine similarity", interactive=False)
                gr.Markdown(
                    f"{len(gallery_labels)} gallery images · {identity_count} identities · "
                    f"demo cutoff {threshold:.4f}\n\n"
                    "Each candidate shows the best-scoring image for that identity. "
                    "Cosine ranges from −1 to 1 and measures similarity between embeddings."
                )
        outputs = [status_output, results_output, score_output]
        analyze.click(predict, inputs=image_input, outputs=outputs,
                      api_name="retrieve", show_progress="minimal")
        image_input.change(lambda: (waiting, "", ""), outputs=outputs,
                           queue=False, api_name=False)
        clear.click(lambda: (None, waiting, "", ""), outputs=[image_input, *outputs],
                    queue=False, api_name=False)
        if is_synthetic:
            def synthetic_example():
                labels = np.unique(gallery_labels)
                identity = next((int(x) for x in labels if 0 <= x < config.num_synthetic_identities), 0)
                data = SyntheticIdentityDataset(
                    config.num_synthetic_identities, config.images_per_identity,
                    config.image_size, config.seed,
                )
                sample, _, _ = data[(identity + 1) * config.images_per_identity - 1]
                return np.rint(sample.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)

            example.click(synthetic_example, outputs=image_input, api_name="synthetic_example")
    return interface


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch the local FindKin retrieval demonstration")
    parser.add_argument("--model", default="outputs/findkin_embedding.pt")
    parser.add_argument("--gallery", default="outputs/gallery.npz")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--operating-point", help="Frozen validation operating-point.json")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_demo(args.model, args.gallery, args.threshold, args.operating_point).launch(
        server_name="127.0.0.1", server_port=args.port, share=False
    )
