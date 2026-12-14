from io import BytesIO
import json
import random
from pathlib import Path
from hashlib import sha256

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset, Subset
from collections import Counter


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class SyntheticIdentityDataset(Dataset):
    """Small deterministic image dataset for pipeline development."""

    def __init__(self, num_identities: int = 24, images_per_identity: int = 12,
                 image_size: int = 128, seed: int = 42):
        self.num_identities = num_identities
        self.images_per_identity = images_per_identity
        self.image_size = image_size
        self.rng = np.random.default_rng(seed)
        self._generate()

    def _generate(self) -> None:
        self.images = []
        self.labels = []
        self.metadata = []
        for identity_id in range(self.num_identities):
            base_hue = self.rng.integers(0, 255, size=3)
            for view in range(self.images_per_identity):
                angle = int(view * 360 / self.images_per_identity)
                canvas = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
                noise = self.rng.integers(0, 18, size=canvas.shape, dtype=np.uint8)
                canvas[:] = np.clip(base_hue + noise - 9, 0, 255)

                pil = Image.fromarray(canvas)
                draw = ImageDraw.Draw(pil)
                cx = self.image_size // 2 + int(8 * np.cos(np.deg2rad(angle)))
                cy = self.image_size // 2 + int(5 * np.sin(np.deg2rad(angle)))
                radius = self.image_size // 5
                draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius),
                             fill=tuple(int(v) for v in np.clip(base_hue - 40, 0, 255)))
                draw.ellipse((cx - radius // 2, cy - radius // 3,
                              cx - radius // 6, cy + radius // 10), fill=(20, 20, 20))
                draw.ellipse((cx + radius // 6, cy - radius // 3,
                              cx + radius // 2, cy + radius // 10), fill=(20, 20, 20))
                draw.arc((cx - radius // 2, cy - radius // 4,
                          cx + radius // 2, cy + radius // 2), 10, 170, fill=(40, 20, 20), width=2)

                array = np.asarray(pil).astype(np.float32) / 255.0
                array = np.transpose(array, (2, 0, 1))
                self.images.append(array)
                self.labels.append(identity_id)
                visibility = "visible" if view % 3 else "occluded"
                pose = ["frontal", "left", "right"][view % 3]
                scene = ["forest", "trail", "day"][view % 3]
                self.metadata.append({"visibility": visibility, "pose": pose, "scene": scene})

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        return torch.from_numpy(self.images[index].copy()), self.labels[index], self.metadata[index]


class COCOForestPersonsDataset(Dataset):
    """COCO-style ForestPersons adapter. No network access is performed."""

    def __init__(self, root: str | Path, annotation: str | Path,
                 image_size: int = 128, split: str = ""):
        self.root = Path(root)
        self.annotation = Path(annotation)
        if not self.annotation.exists():
            raise FileNotFoundError(
                f"COCO annotation not found: {self.annotation}. "
                "Provide the locally downloaded ForestPersons images and annotations."
            )
        payload = json.loads(self.annotation.read_text(encoding="utf-8"))
        images = payload.get("images", [])
        anns = payload.get("annotations", [])
        person_category_ids = {
            c["id"] for c in payload.get("categories", [])
            if str(c.get("name", "")).lower() in {"person", "human"}
        }
        by_image = {}
        for ann in anns:
            if person_category_ids and ann.get("category_id") not in person_category_ids:
                continue
            by_image.setdefault(ann["image_id"], []).append(ann)
        self.samples = []
        for image in images:
            anns_for_image = by_image.get(image["id"], [])
            if not anns_for_image:
                continue
            file_name = image["file_name"]
            path = self.root / file_name
            if not path.exists():
                continue
            for ann in anns_for_image:
                identity = ann.get("person_id", ann.get("identity_id"))
                if identity is None:
                    continue
                self.samples.append((path, int(identity), ann, image))
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, identity, ann, image = self.samples[index]
        with Image.open(path).convert("RGB") as pil:
            x, y, w, h = ann.get("bbox", [0, 0, pil.width, pil.height])
            crop = pil.crop((max(0, x), max(0, y), min(pil.width, x + w), min(pil.height, y + h)))
            crop = crop.resize((self.image_size, self.image_size))
            array = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) / 255.0
        metadata = {
            "visibility": ann.get("visibility", image.get("visibility", "unknown")),
            "pose": ann.get("pose", image.get("pose", "unknown")),
            "scene": image.get("scene", "unknown"),
            "file_name": path.name,
        }
        return torch.from_numpy(array), identity, metadata


def stratified_identity_split(dataset: Dataset, train: float, val: float, seed: int = 42):
    labels = [int(dataset[i][1]) for i in range(len(dataset))]
    identity_indices = {}
    for index, label in enumerate(labels):
        identity_indices.setdefault(label, []).append(index)
    rng = random.Random(seed)
    identities = list(identity_indices)
    rng.shuffle(identities)
    if len(identities) < 3:
        raise ValueError(
            "Identity-disjoint splitting requires at least three identities "
            "(train, validation, and test)"
        )
    n_train = max(1, int(round(len(identities) * train)))
    n_val = max(1, int(round(len(identities) * val)))
    n_test = len(identities) - n_train - n_val
    if n_test < 1:
        n_test = 1
        n_val = max(1, n_val - 1)
    if n_train + n_val + n_test != len(identities):
        n_train = len(identities) - n_val - n_test
    if n_train < 1:
        raise ValueError("Identity-disjoint split leaves no train identities")

    train_ids = identities[:n_train]
    val_ids = identities[n_train:n_train + n_val]
    test_ids = identities[n_train + n_val:n_train + n_val + n_test]
    train_indices = [index for identity in train_ids for index in identity_indices[identity]]
    val_indices = [index for identity in val_ids for index in identity_indices[identity]]
    test_indices = [index for identity in test_ids for index in identity_indices[identity]]
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)
    return Subset(dataset, train_indices), Subset(dataset, val_indices), Subset(dataset, test_indices)


def split_gallery_probes(partition: Subset) -> tuple[Subset, Subset]:
    """Enroll alternating views of each identity and query with the remaining views."""
    indices_by_identity = {}
    for index in sorted(partition.indices):
        identity = int(partition.dataset[index][1])
        indices_by_identity.setdefault(identity, []).append(index)

    gallery_indices, probe_indices = [], []
    for identity, indices in indices_by_identity.items():
        if len(indices) < 2:
            raise ValueError(f"Identity {identity} needs at least two independent samples")
        gallery_indices.extend(indices[::2])
        probe_indices.extend(indices[1::2])
    if not probe_indices:
        raise ValueError("The evaluation partition is empty")
    return Subset(partition.dataset, gallery_indices), Subset(partition.dataset, probe_indices)


def read_celeba_manifest(path, expected_sha256="", *, dataset="CelebA"):
    content = Path(path).read_bytes()
    digest = sha256(content).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise ValueError(f"The {dataset} manifest has changed since training")
    manifest = json.loads(content)
    if (manifest.get("dataset") != dataset or manifest.get("schema_version") != 2
            or manifest.get("protocol") != "heldout_identity" or not manifest.get("locked")):
        raise ValueError(f"Expected a schema v2 held-out {dataset} manifest")
    identity_sets = {split: set() for split in (
        "train", "val_gallery", "val", "val_unknown", "gallery", "in_dist_test", "ood_unknown"
    )}
    names = set()
    for record in manifest["records"]:
        label = int(record["identity"])
        name = Path(record["path"]).name.casefold()
        split = record["split"]
        if (split not in identity_sets or label < 1 or not name or name in names
                or len(record.get("image_sha256", "")) != 64):
            raise ValueError("Unexpected split, identity or duplicate source filename in CelebA manifest")
        names.add(name)
        identity_sets[split].add(label)
    if (not all(identity_sets.values())
            or identity_sets["val_gallery"] != identity_sets["val"]
            or identity_sets["gallery"] != identity_sets["in_dist_test"]):
        raise ValueError("CelebA galleries and known queries must contain the same identities")
    groups = [identity_sets[split] for split in ("train", "val", "val_unknown", "in_dist_test", "ood_unknown")]
    if sum(map(len, groups)) != len(set.union(*groups)):
        raise ValueError("Training, validation, test and unknown identity groups must be disjoint")
    return manifest, digest


class CelebADataset(Dataset):
    """Loads one partition of a prebuilt CelebA manifest."""

    def __init__(self, manifest_path: str | Path, root: str | Path,
                 image_size: int = 64, split: str = "", *, manifest: dict | None = None):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"CelebA image root does not exist: {self.root}")
        self.image_size = image_size
        self.split = split
        if manifest is None:
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        all_records = manifest["records"]
        self.records = [r for r in all_records if not split or r["split"] == split]
        if not self.records:
            raise ValueError(f"No CelebA records found for split={split!r}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        path = (self.root / record["path"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"CelebA image path is outside the configured source root: {record['path']}")
        expected = record.get("image_sha256")
        if expected:
            content = path.read_bytes()
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"CelebA source image changed after the manifest was built: {record['path']}")
            source_image = BytesIO(content)
        else:
            source_image = path
        with Image.open(source_image) as source:
            rgb = source.convert("RGB").resize((self.image_size, self.image_size),
                                              Image.Resampling.BICUBIC)
            array = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0
        metadata = {
            "file_name": path.name,
            "identity": str(record["identity"]),
            "domain": record["domain"],
            **{key: record[key] for key in ("eyeglasses", "hat", "blurry") if key in record},
        }
        label = int(str(record["identity"]).removeprefix("unknown_"))
        return torch.from_numpy(array), label, metadata


def identity_counts(dataset: Dataset) -> dict[str, int]:
    counts = Counter(str(dataset[i][1]) for i in range(len(dataset)))
    return dict(sorted(counts.items(), key=lambda item: int(item[0])))
