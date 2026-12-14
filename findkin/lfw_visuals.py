"""Render measured LFW results and cosine-targeted attribution without face images."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def cosine_cam(model, query, reference):
    """Attribute the cosine against a fixed gallery embedding to query pixels."""
    model.eval()
    layer = [unit for unit in model.modules() if isinstance(unit, torch.nn.Conv2d)][-1]
    captured = []

    def hook(_, __, feature):
        captured.append(feature)

    handle = layer.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            embedding = model(query.unsqueeze(0))
            cosine = (embedding[0] * torch.as_tensor(reference)).sum()
            feature, = captured
            gradient, = torch.autograd.grad(cosine, feature)
            cam = (gradient.mean(dim=(-2, -1), keepdim=True) * feature).sum(dim=1).relu()[0]
            return (cam / cam.max().clamp_min(1e-8)).detach().cpu().numpy()
    finally:
        handle.remove()


def save_attributions(model, probes, gallery_vectors, failures, output):
    if not failures:
        return
    fig, axes = plt.subplots(1, len(failures), figsize=(2.1 * len(failures), 2.8), squeeze=False,
                             layout="constrained")
    for i, (ax, item) in enumerate(zip(axes[0], failures), 1):
        query, _, _ = probes[item["query_index"]]
        ref = gallery_vectors[item["top_gallery_index"]]
        cam = cosine_cam(model, query, ref)
        ax.imshow(cam, cmap="magma", vmin=0, vmax=1)
        ax.set_title(f"Case {i} · cosine {item['top_cosine']:.3f}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Query feature regions supporting the top candidate")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_results(report, output):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    ax = axes[0, 0]
    for row in report["ablations"]["baseline"]["runs"]:
        ax.plot([point["epoch"] for point in row["history"]],
                [point["loss"] for point in row["history"]], "o-", label=str(row["seed"]))
    ax.set(xlabel="Epoch", ylabel="Cross-entropy", title="Reference training loss", xticks=[1, 2, 3])
    ax.legend(title="Seed", frameon=False)
    ax = axes[0, 1]
    rows = report["ablations"]
    names = [name.replace("_", " ") for name in rows]
    ax.barh(names, [row["rank1_mean"] for row in rows.values()],
            xerr=[row["rank1_sd"] for row in rows.values()], color="#3e829a")
    ax.set(xlabel="Validation Rank-1 ± sample SD", title="Four single-factor ablations")
    ax.invert_yaxis()
    ax = axes[1, 0]
    for name, curve in report["cmc"].items():
        ax.step(range(1, 21), curve[:20], where="post", label=name.replace("_", " "))
    ax.set(xlabel="Rank", ylabel="Fraction of enrolled probes", title="Clean test cumulative match", ylim=(0, 1))
    ax.legend(frameon=False)
    ax = axes[1, 1]
    ax.plot([0, 1], [0, 1], color="#999999", linestyle="--")
    for name, row in report["calibration"].items():
        x = [bin_["mean_confidence"] for bin_ in row["bins"]]
        y = [bin_["accuracy"] for bin_ in row["bins"]]
        ax.scatter(x, y, s=[18 + bin_["count"] for bin_ in row["bins"]],
                   alpha=.72, label=name.replace("_", " "))
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence", ylabel="Correct candidate fraction",
           title="Candidate reliability")
    ax.legend(frameon=False, fontsize=8)
    for ax in axes.ravel():
        ax.grid(alpha=.2)
    fig.savefig(output / "training-ranking-calibration.png", dpi=180)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    stress = {"clean": report["clean_test"]["trained_cnn"], **report["robustness"]}
    ax1.barh([key.replace("_", " ") for key in stress],
             [row["rank1_accuracy"] for row in stress.values()], color="#3e829a")
    ax1.set(xlabel="Enrolled test Rank-1", title="Fixed-model stress checks")
    ax1.invert_yaxis()
    ax1.grid(axis="x", alpha=.2)
    markers = ["o", "s", "^", "D"]
    for marker, (name, row) in zip(markers, report["efficiency"].items()):
        ax2.scatter(row["state_dict_bytes"] / 1024, row["test_rank1"],
                    marker=marker, s=65, label=name.replace("_", " "))
    ax2.set(xlabel="Serialized state (KiB)", ylabel="Enrolled test Rank-1", title="Size versus Rank-1")
    ax2.grid(alpha=.2)
    ax2.legend(frameon=False, fontsize=8)
    fig.savefig(output / "robustness-efficiency.png", dpi=180)
    plt.close(fig)
