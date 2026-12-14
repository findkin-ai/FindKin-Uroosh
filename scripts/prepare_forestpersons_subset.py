import argparse
import csv
import json
import random
import sys
import time
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import get_token
from PIL import Image


DATASET_ID = "etri/ForestPersons"
SEED = 42
OUTPUT_DIR = Path("data/processed/forestpersons_subset")


class ExtractionStopped(RuntimeError):
    pass


def resolve_field(row: dict, names: tuple[str, ...]) -> str | None:
    normalized = {key.lower().replace("-", "_").replace(" ", "_"): key for key in row}
    for name in names:
        exact = normalized.get(name)
        if exact is not None:
            return exact
    return None


def find_image_field(row: dict) -> str | None:
    return resolve_field(row, ("image", "img", "picture", "photo"))


def find_bbox_field(row: dict) -> str | None:
    return resolve_field(row, ("bbox", "bboxes", "box", "boxes", "objects", "annotations"))


def metadata_value(row: dict, kind: str) -> str:
    aliases = {
        "visibility": ("visibility", "vis", "occlusion", "occluded", "visibility_label"),
        "pose": ("pose", "pose_label", "orientation"),
        "scene": ("scene", "condition", "scene_label", "environment", "location"),
    }
    key = resolve_field(row, aliases[kind])
    if key is None:
        return "unknown"
    value = row[key]
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, default=str)
    return "unknown" if value is None else str(value)


def normalize_image(value):
    if hasattr(value, "convert"):
        return value.convert("RGB")
    if isinstance(value, dict):
        for key in ("bytes", "path"):
            if key in value:
                if key == "bytes" and isinstance(value[key], (bytes, bytearray)):
                    from io import BytesIO
                    return Image.open(BytesIO(value[key])).convert("RGB")
                if key == "path" and value[key]:
                    return Image.open(value[key]).convert("RGB")
    if isinstance(value, (bytes, bytearray)):
        from io import BytesIO
        return Image.open(BytesIO(value)).convert("RGB")
    return None


def normalize_boxes(value):
    if value is None:
        return []

    if isinstance(value, dict):
        if all(name in value for name in ("bbox", "bbox_id")):
            value = [value]
        elif "bbox" in value:
            value = value["bbox"]
        else:
            for candidate in ("boxes", "bboxes", "objects", "annotations"):
                if candidate in value:
                    value = value[candidate]
                    break

    if isinstance(value, dict):
        return [value]
    if not isinstance(value, list):
        return []

    boxes = []
    for item in value:
        if isinstance(item, (list, tuple)):
            if len(item) >= 4:
                boxes.append([item[0], item[1], item[2], item[3]])
            continue
        if isinstance(item, dict):
            if all(name in item for name in ("x", "y", "w", "h")):
                boxes.append([item["x"], item["y"], item["w"], item["h"]])
            elif all(name in item for name in ("xmin", "ymin", "xmax", "ymax")):
                boxes.append([item["xmin"], item["ymin"],
                              item["xmax"] - item["xmin"],
                              item["ymax"] - item["ymin"]])
            elif all(name in item for name in ("x1", "y1", "x2", "y2")):
                boxes.append([item["x1"], item["y1"],
                              item["x2"] - item["x1"],
                              item["y2"] - item["y1"]])
    return boxes


def reservoir_add(rng: random.Random, reservoir: list, item, capacity: int) -> None:
    if len(reservoir) < capacity:
        reservoir.append(item)
    else:
        index = rng.randrange(capacity)
        reservoir[index] = item


def disk_usage_mib(root: Path) -> float:
    if not root.exists():
        return 0.0
    total = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    return total / (1024 * 1024)


def probe_split(split: str):
    print(f"Streaming schema probe: split={split}")
    try:
        dataset = load_dataset(DATASET_ID, split=split, streaming=True)
        row = next(iter(dataset), None)
    except Exception as exc:
        raise ExtractionStopped(
            f"ForestPersons streaming access failed for split '{split}'. "
            f"Exact error: {type(exc).__name__}: {exc}"
        ) from exc
    if row is None:
        raise ExtractionStopped(
            f"ForestPersons split '{split}' returned no streamed row."
        )

    image_key = find_image_field(row)
    bbox_key = find_bbox_field(row)
    print(json.dumps({"split": split, "fields": sorted(row.keys()),
                      "image_field": image_key, "bbox_field": bbox_key},
                     indent=2))
    if image_key is None:
        raise ExtractionStopped(
            "No image field was found in the actual streamed schema. "
            f"Observed fields: {sorted(row.keys())}"
        )
    if bbox_key is None:
        raise ExtractionStopped(
            "No bounding-box/annotation field was found in the actual streamed schema. "
            f"Observed fields: {sorted(row.keys())}"
        )
    boxes = normalize_boxes(row[bbox_key])
    if not boxes:
        raise ExtractionStopped(
            f"Observed bbox field '{bbox_key}' did not contain supported "
            "four-coordinate bounding boxes in the one-row schema probe."
        )
    return dataset, row, image_key, bbox_key


def extract_split(split: str, target: int, seed: int, output_dir: Path,
                  max_disk_mib: float, max_rows: int):
    dataset, probe_row, image_key, bbox_key = probe_split(split)
    rng = random.Random(seed)
    stratum_buckets = defaultdict(list)
    global_reservoir = []
    global_seen = 0
    start = time.time()

    streamed = dataset.shuffle(seed=seed, buffer_size=min(10000, max(1000, target)))
    for original_index, row in enumerate(streamed):
        global_seen += 1
        if global_seen > max_rows:
            raise ExtractionStopped(
                f"Could not reach the {target}-image target for split '{split}' "
                f"after {max_rows} streamed rows. No full download was attempted."
            )
        if disk_usage_mib(output_dir) > max_disk_mib:
            raise ExtractionStopped(
                f"Subset output reached {max_disk_mib:.0f} MiB before extraction "
                f"completed. Stopping instead of creating a large download."
            )

        image = normalize_image(row.get(image_key))
        boxes = normalize_boxes(row.get(bbox_key))
        if image is None or not boxes:
            continue

        visibility = metadata_value(row, "visibility")
        pose = metadata_value(row, "pose")
        scene = metadata_value(row, "scene")
        stratum = (visibility, pose, scene)

        original_id = row.get("id", row.get("image_id", original_index))
        record = {
            "row": row,
            "original_id": str(original_id),
            "original_index": original_index,
            "split": split,
            "image": image,
            "boxes": boxes,
            "visibility": visibility,
            "pose": pose,
            "scene": scene,
        }
        reservoir_add(rng, stratum_buckets[stratum], record, target)
        reservoir_add(rng, global_reservoir, record, target)

        if len(global_reservoir) >= target:
            break

    candidates = []
    buckets = list(stratum_buckets.items())
    buckets.sort(key=lambda item: str(item[0]))
    while len(candidates) < target and buckets:
        for stratum, bucket in buckets:
            if bucket:
                index = rng.randrange(len(bucket))
                candidates.append(bucket.pop(index))
            if len(candidates) >= target:
                break

    if len(candidates) < target:
        raise ExtractionStopped(
            f"Selected only {len(candidates)} usable images for split '{split}'; "
            f"target was {target}. This stopped after {global_seen} streamed rows "
            f"in {time.time() - start:.1f}s."
        )

    return candidates[:target]


def save_selected(output_dir: Path, candidates: list[dict], seed: int):
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.csv"

    fieldnames = [
        "original_dataset_identifier", "original_index", "split", "image_path",
        "bbox_x", "bbox_y", "bbox_width", "bbox_height",
        "visibility", "pose", "scene", "selection_seed",
        "image_width", "image_height",
    ]
    manifest_rows = []
    annotation_count = 0

    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for candidate in candidates:
            split = candidate["split"]
            original_id = candidate["original_id"]
            safe_id = "".join(
                char if char.isalnum() or char in "-_." else "_"
                for char in original_id
            )[:80]
            filename = f"{split}_{safe_id}_{candidate['original_index']:08d}.jpg"
            image_path = images_dir / filename
            image = candidate["image"]
            image.save(image_path, format="JPEG", quality=95)

            for box in candidate["boxes"]:
                x, y, w, h = box
                row = {
                    "original_dataset_identifier": original_id,
                    "original_index": candidate["original_index"],
                    "split": split,
                    "image_path": str(image_path.as_posix()),
                    "bbox_x": float(x),
                    "bbox_y": float(y),
                    "bbox_width": float(w),
                    "bbox_height": float(h),
                    "visibility": candidate["visibility"],
                    "pose": candidate["pose"],
                    "scene": candidate["scene"],
                    "selection_seed": seed,
                    "image_width": image.width,
                    "image_height": image.height,
                }
                writer.writerow(row)
                manifest_rows.append(row)
                annotation_count += 1

    return manifest_rows, annotation_count


def verify(output_dir: Path, manifest_rows: list[dict]):
    missing = []
    for row in manifest_rows:
        path = Path(row["image_path"])
        if not path.exists():
            missing.append(row["image_path"])
    if missing:
        raise ExtractionStopped(
            f"Verification failed: {len(missing)} manifest image paths are missing."
        )

    unique_images = {row["image_path"] for row in manifest_rows}
    if len(unique_images) == 0:
        raise ExtractionStopped("Verification failed: no images were written.")
    return len(unique_images)


def print_summary(output_dir: Path, manifest_rows: list[dict],
                  image_count: int, annotation_count: int):
    split_counts = Counter(row["split"] for row in
                           {row["image_path"]: row for row in manifest_rows}.values())
    visibility = Counter(row["visibility"] for row in manifest_rows)
    pose = Counter(row["pose"] for row in manifest_rows)
    print("\nForestPersons subset summary")
    print(f"Images: {image_count}")
    print(f"Annotations: {annotation_count}")
    print(f"By split: {dict(split_counts)}")
    print(f"By visibility: {dict(visibility)}")
    print(f"By pose: {dict(pose)}")
    print(f"Disk size: {disk_usage_mib(output_dir):.2f} MiB")


def main():
    parser = argparse.ArgumentParser(
        description="Build a bounded streaming subset of authorized ForestPersons"
    )
    parser.add_argument("--train", type=int, default=4000)
    parser.add_argument("--validation", type=int, default=750)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--max-disk-mib", type=float, default=5000)
    parser.add_argument("--max-rows-per-split", type=int, default=80000)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not (3000 <= args.train <= 5000):
        raise SystemExit("Train target must be between 3000 and 5000.")
    if not (500 <= args.validation <= 1000):
        raise SystemExit("Validation target must be between 500 and 1000.")
    if not (900 <= args.test <= 1100):
        raise SystemExit("Test target must be approximately 1000.")

    if get_token() is None:
        raise SystemExit(
            "Hugging Face authentication is missing. Run 'hf auth login', "
            "accept the ForestPersons terms, then rerun this script."
        )

    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.csv"
    if manifest_path.exists() and not args.force:
        raise SystemExit(
            f"{manifest_path} already exists. Re-run with --force to replace "
            "the generated subset manifest."
        )

    try:
        targets = {"train": args.train, "validation": args.validation, "test": args.test}
        all_candidates = []
        for split, target in targets.items():
            all_candidates.extend(
                extract_split(
                    split, target, SEED, args.output,
                    args.max_disk_mib, args.max_rows_per_split,
                )
            )
        manifest_rows, annotation_count = save_selected(args.output, all_candidates, SEED)
        image_count = verify(args.output, manifest_rows)
        print_summary(args.output, manifest_rows, image_count, annotation_count)
    except ExtractionStopped as exc:
        print(f"STOPPED: {exc}", file=sys.stderr)
        raise SystemExit(2)
    except Exception as exc:
        print(
            f"STOPPED: unexpected streaming extraction error: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(3)


if __name__ == "__main__":
    main()
