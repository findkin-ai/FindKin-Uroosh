"""Inspect CelebA and build a manifest-only subset from an approved split plan."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
from statistics import median

from PIL import Image


SHIFT_FIELDS = ("Eyeglasses", "Wearing_Hat", "Blurry")
GROUPS = ("train", "validation_known", "validation_unknown", "test_known", "test_unknown")
ROLES = ("train", "gallery", "query", "unknown", "shift")


def read_identity_file(path: Path) -> dict[str, int]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    declared = int(lines.pop(0)) if lines and lines[0].strip().isdigit() else None
    labels = {}
    for line in lines:
        name, label = line.split()
        if name in labels or Path(name).name != name or int(label) < 1:
            raise ValueError(f"Invalid or repeated identity annotation for {name}")
        labels[name] = int(label)
    if not labels or (declared is not None and declared != len(labels)):
        raise ValueError("Identity annotation count does not match the file header")
    return labels


def read_attr_file(path: Path) -> tuple[list[str], dict[str, tuple[int, ...]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        if path.suffix.lower() == ".csv":
            rows = csv.reader(handle)
            _, *fields = next(rows)
            declared = None
        else:
            declared = int(next(handle).strip())
            fields = next(handle).split()
            rows = (line.split() for line in handle if line.strip())
        attrs = {}
        if not fields or len(set(fields)) != len(fields) or not set(SHIFT_FIELDS) <= set(fields):
            raise ValueError("Missing, repeated, or unsupported attribute headers")
        for name, *values in rows:
            if (name in attrs or Path(name).name != name or len(values) != len(fields)
                    or any(value not in ("-1", "1") for value in values)):
                raise ValueError(f"Invalid or repeated attributes for {name}")
            attrs[name] = tuple(map(int, values))
    if not attrs or (declared is not None and declared != len(attrs)):
        raise ValueError("Attribute annotation count does not match the file header")
    return fields, attrs


def find_celeba_layout(root: Path, images_dir: Path | None, identity_file: Path | None,
                       attributes_file: Path | None) -> tuple[Path, Path, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"CelebA image root does not exist: {root}")
    if images_dir is None:
        images_dir = root / "img_align_celeba"
        if (images_dir / "img_align_celeba").is_dir():
            images_dir /= "img_align_celeba"
        elif not images_dir.is_dir() and any(root.glob("*.jpg")):
            images_dir = root
    if not images_dir.is_dir() or not images_dir.resolve().is_relative_to(root.resolve()):
        raise ValueError("--images-dir must be an existing directory under --root")
    if identity_file is None:
        identity_file = root / "identity_CelebA.txt"
    if not identity_file.is_file():
        raise FileNotFoundError(
            "Provide the authorized CUHK identity_CelebA.txt using --identity-file. "
            "The Kaggle image mirror does not list it."
        )
    if attributes_file is None:
        attributes_file = next((root / name for name in ("list_attr_celeba.csv", "list_attr_celeba.txt")
                                if (root / name).is_file()), None)
    if attributes_file is None or not attributes_file.is_file():
        raise FileNotFoundError("Provide list_attr_celeba.csv or list_attr_celeba.txt using --attributes-file")
    return images_dir.resolve(), identity_file, attributes_file


def index_data(images_dir, labels, attrs):
    images = {}
    for path in images_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            if path.name in images:
                raise ValueError(f"Repeated image filename: {path.name}")
            images[path.name] = path
    annotated = labels.keys() & attrs.keys()
    joined = sorted(images.keys() & annotated)
    if not joined:
        raise ValueError("No images have both filename-matched annotations")
    counts = Counter(labels[name] for name in joined)
    return joined, images, {
        "image_files": len(images),
        "identity_rows": len(labels),
        "attribute_rows": len(attrs),
        "joined_rows": len(joined),
        "missing_image_files": len(annotated - images.keys()),
        "images_missing_identity": len(images.keys() - labels.keys()),
        "images_missing_attributes": len(images.keys() - attrs.keys()),
        "identity_rows_missing_attributes": len(labels.keys() - attrs.keys()),
        "attribute_rows_missing_identity": len(attrs.keys() - labels.keys()),
        "identity_count": len(counts),
        "images_per_identity": {"min": min(counts.values()), "median": median(counts.values()),
                                "max": max(counts.values())},
    }


def positive_counts(plan, key, keys):
    values = plan[key]
    if set(values) != set(keys) or any(type(value) is not int or value < 1 for value in values.values()):
        raise ValueError(f"{key} must specify positive integer counts for {', '.join(keys)}")
    return values


def assign_splits(plan, names, labels, attrs, fields):
    if plan.get("protocol") != "heldout_identity":
        raise ValueError("Expected the approved heldout_identity protocol")
    if type(plan.get("seed")) is not int or not str(plan.get("approval", "")).strip():
        raise ValueError("The plan must record its integer seed and student approval")
    groups = positive_counts(plan, "identity_counts", GROUPS)
    quota = positive_counts(plan, "images_per_identity", ROLES)
    shift = plan["shift_attributes"]
    if not isinstance(shift, list) or not shift or len(set(shift)) != len(shift) or not set(shift) <= set(fields):
        raise ValueError("Select one or more valid shift attributes in the plan")
    shift_columns = [fields.index(field) for field in shift]
    by_identity = defaultdict(lambda: {"clean": [], "shifted": []})
    for name in names:
        kind = "shifted" if any(attrs[name][i] == 1 for i in shift_columns) else "clean"
        by_identity[labels[name]][kind].append(name)

    requirements = {
        "test_known": quota["gallery"] + quota["query"],
        "validation_known": quota["gallery"] + quota["query"],
        "train": quota["train"],
        "validation_unknown": quota["unknown"],
        "test_unknown": quota["unknown"],
    }
    selection_order = ["test_known"] + sorted(
        (group for group in GROUPS if group != "test_known"), key=requirements.get, reverse=True
    )
    rng = random.Random(plan["seed"])
    remaining = sorted(by_identity)
    rng.shuffle(remaining)
    rows = []
    for group in selection_order:
        candidates = [
            identity for identity in remaining
            if len(by_identity[identity]["clean"]) >= requirements[group]
            and (group != "test_known" or len(by_identity[identity]["shifted"]) >= quota["shift"])
        ]
        selected = set(candidates[:groups[group]])
        if len(selected) != groups[group]:
            raise ValueError(f"{group} needs {groups[group]} eligible unused identities, found {len(selected)}")
        remaining = [identity for identity in remaining if identity not in selected]
        for identity in sorted(selected):
            clean = by_identity[identity]["clean"].copy()
            rng.shuffle(clean)
            if group in ("validation_known", "test_known"):
                g, q = quota["gallery"], quota["query"]
                gallery, query = ("val_gallery", "val") if group == "validation_known" else ("gallery", "in_dist_test")
                rows.extend((name, gallery) for name in clean[:g])
                rows.extend((name, query) for name in clean[g:g + q])
                if group == "test_known":
                    shifted = rng.sample(by_identity[identity]["shifted"], quota["shift"])
                    rows.extend((name, "shifted_test_locked") for name in shifted)
            else:
                split = {"train": "train", "validation_unknown": "val_unknown",
                         "test_unknown": "ood_unknown"}[group]
                limit = quota["train"] if group == "train" else quota["unknown"]
                rows.extend((name, split) for name in clean[:limit])
    return rows


def verify_images(path_splits):
    """Reject exact duplicates and report candidate cross-split near duplicates."""
    seen = {}
    buckets = defaultdict(list)
    near_count = 0
    examples = []
    source_hashes = {}
    for path, split in path_splits:
        try:
            raw = path.read_bytes()
            source_hashes[path.name] = sha256(raw).hexdigest()
            with Image.open(BytesIO(raw)) as source:
                rgb = source.convert("RGB")
                pixels = rgb.tobytes()
                digest = sha256(f"{rgb.width}x{rgb.height}:".encode() + pixels).hexdigest()
                thumbnail = rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
                gray = list(thumbnail.getdata())
                dhash = sum(
                    int(gray[y * 9 + x] > gray[y * 9 + x + 1]) << (8 * y + x)
                    for y in range(8) for x in range(8)
                )
        except (OSError, ValueError) as error:
            raise ValueError(f"Image could not be decoded: {path.name}") from error
        if digest in seen:
            raise ValueError(f"Exact decoded image duplicate: {path.name} and {seen[digest]}")
        seen[digest] = path.name
        keys = [(i, (dhash >> (16 * i)) & 0xFFFF) for i in range(4)]
        # A Hamming distance of at most three leaves at least one 16-bit block equal.
        candidates = {item for key in keys for item in buckets[key] if item[1] != split}
        for previous, other_split, other_hash in sorted(candidates):
            if (dhash ^ other_hash).bit_count() <= 3:
                near_count += 1
                if len(examples) < 20:
                    examples.append([previous, other_split, path.name, split])
        for key in keys:
            buckets[key].append((path.name, split, dhash))
    return {"cross_split_dhash_candidates": near_count, "examples": examples}, source_hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Raw CelebA root")
    parser.add_argument("--images-dir", type=Path)
    parser.add_argument("--identity-file", type=Path)
    parser.add_argument("--attributes-file", type=Path)
    parser.add_argument("--audit-only", action="store_true", help="Scan image filenames and annotation coverage")
    parser.add_argument("--plan", type=Path, help="Student-approved JSON split plan")
    parser.add_argument("--output", type=Path, help="New manifest JSON file")
    args = parser.parse_args()
    if ((args.audit_only and (args.plan or args.output))
            or (not args.audit_only and not (args.plan and args.output))):
        parser.error("Use --audit-only, or provide both --plan and --output")
    try:
        images_dir, identity_file, attributes_file = find_celeba_layout(
            args.root, args.images_dir, args.identity_file, args.attributes_file
        )
        labels = read_identity_file(identity_file)
        fields, attrs = read_attr_file(attributes_file)
        names, images, audit = index_data(images_dir, labels, attrs)
        provenance = {
            "identity_sha256": sha256(identity_file.read_bytes()).hexdigest(),
            "attributes_sha256": sha256(attributes_file.read_bytes()).hexdigest(),
        }
        print(json.dumps({"audit": audit, "provenance": provenance}, indent=2))
        if args.audit_only:
            return
        if args.output.exists():
            raise FileExistsError(f"Manifest already exists: {args.output}")
        if any(audit[key] for key in ("missing_image_files", "images_missing_identity",
                                     "images_missing_attributes", "identity_rows_missing_attributes",
                                     "attribute_rows_missing_identity")):
            raise ValueError("Image and annotation coverage does not match. Resolve the audited counts first.")
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        rows = assign_splits(plan, names, labels, attrs, fields)
        near_duplicates, source_hashes = verify_images((images[name], split) for name, split in rows)
        cols = [fields.index(field) for field in SHIFT_FIELDS]
        records = []
        for name, split in rows:
            path = images[name].resolve().relative_to(args.root.resolve()).as_posix()
            eye, hat, blurry = (attrs[name][column] == 1 for column in cols)
            records.append({"path": path, "image_sha256": source_hashes[name],
                            "identity": labels[name], "split": split,
                            "domain": "unknown" if split in ("val_unknown", "ood_unknown") else "known",
                            "eyeglasses": eye, "hat": hat, "blurry": blurry})
        locked_path = args.output.with_suffix(".locked.json")
        if locked_path.exists():
            raise FileExistsError(f"Locked companion already exists: {locked_path}")
        locked_records = [record for record in records if record["split"] == "shifted_test_locked"]
        unlocked_records = [record for record in records if record["split"] != "shifted_test_locked"]
        locked_text = json.dumps({"records": locked_records}, indent=2) + "\n"
        output = {
            "schema_version": 2, "dataset": "CelebA", "protocol": plan["protocol"],
            "source": "CUHK CelebA; local aligned images",
            "provenance": provenance, "audit": audit, "plan": plan,
            "locked": True, "shift_lock": "shifted_test_locked",
            "split_counts": dict(Counter(split for _, split in rows)),
            "selected_decodable_images": len(records), "exact_decoded_duplicates": 0,
            "near_duplicate_audit": {"cross_split_dhash_candidates": near_duplicates["cross_split_dhash_candidates"]},
            "records": unlocked_records,
            "shift_manifest": locked_path.name,
            "shift_manifest_sha256": sha256(locked_text.encode("utf-8")).hexdigest(),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with locked_path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(locked_text)
        with args.output.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(output, handle, indent=2)
            handle.write("\n")
        print(json.dumps({"near_duplicate_audit": near_duplicates}, indent=2))
        print(f"Manifest written: {args.output}")
    except (OSError, ValueError, KeyError, StopIteration) as error:
        parser.exit(2, f"CelebA preparation stopped: {error}\n")


if __name__ == "__main__":
    main()
