from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class FindKinConfig:
    seed: int = 42
    image_size: int = 128
    embedding_dim: int = 128
    batch_size: int = 32
    epochs: int = 5
    learning_rate: float = 1e-3
    margin: float = 0.2
    num_synthetic_identities: int = 24
    images_per_identity: int = 12
    train_split: float = 0.7
    val_split: float = 0.15
    reject_threshold: float = 0.5
    device: str = "cpu"
    output_dir: str = "outputs"
    forestpersons_root: str = ""
    coco_annotation: str = ""
    celeba_root: str = ""
    celeba_manifest: str = ""
    training_identity_ids: list[int] | None = None
    dataset: str | None = None
    celeba_manifest_sha256: str = ""
    lfw_manifest: str = ""
    lfw_root: str = ""
    lfw_manifest_sha256: str = ""
    logit_scale: float = 1.0
    label_smoothing: float = 0.0
    horizontal_flip: bool = False
    spatial_bins: int = 1

    @property
    def dataset_kind(self) -> str:
        celeba = (self.celeba_manifest, self.celeba_root)
        forest = (self.forestpersons_root, self.coco_annotation)
        lfw = (self.lfw_manifest, self.lfw_root)
        inferred = "lfw" if any(lfw) else "celeba" if any(celeba) else "forestpersons" if any(forest) else "synthetic"
        kind = inferred if self.dataset is None else self.dataset
        if kind not in ("synthetic", "celeba", "lfw", "forestpersons"):
            raise ValueError(f"Unsupported dataset: {kind}")
        if kind == "celeba" and not all(celeba):
            raise ValueError("CelebA requires both celeba_manifest and celeba_root")
        if kind == "forestpersons" and not all(forest):
            raise ValueError("ForestPersons requires both forestpersons_root and coco_annotation")
        if kind == "lfw" and not all(lfw):
            raise ValueError("LFW requires both lfw_manifest and lfw_root")
        if any(kind != name and any(paths) for name, paths in
               (("celeba", celeba), ("forestpersons", forest), ("lfw", lfw))):
            raise ValueError("Dataset paths conflict with the selected dataset")
        return kind

    @property
    def face_source(self) -> tuple[str, str, str]:
        if self.dataset_kind == "lfw":
            return self.lfw_manifest, self.lfw_root, self.lfw_manifest_sha256
        if self.dataset_kind == "celeba":
            return self.celeba_manifest, self.celeba_root, self.celeba_manifest_sha256
        raise ValueError("The configured dataset has no face manifest")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "FindKinConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)
