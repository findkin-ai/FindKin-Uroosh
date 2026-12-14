"""Validate raw CelebA image and CSV coverage before identity annotations arrive."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from scripts.build_celeba_subset import read_attr_file, SHIFT_FIELDS


def inspect_image(path: Path):
    try:
        raw = path.read_bytes()
        with Image.open(BytesIO(raw)) as image:
            image.load()
            description = f"{image.format}/{image.mode}/{image.width}x{image.height}"
        return sha256(raw).digest(), description
    except (OSError, ValueError):
        return None


def audit(root: Path, *, source_version: int | None = None, workers: int = 12) -> dict:
    attrs_file = root / "list_attr_celeba.csv"
    fields, attrs = read_attr_file(attrs_file)
    images = root / "img_align_celeba"
    if (images / "img_align_celeba").is_dir():
        images /= "img_align_celeba"
    paths = sorted(images.glob("*.jpg"))
    if not paths:
        raise ValueError(f"No aligned JPG images found in {images}")
    names = {path.name for path in paths}
    with (root / "list_eval_partition.csv").open(encoding="utf-8-sig", newline="") as stream:
        partitions = list(csv.DictReader(stream))
    partition_names = {row["image_id"] for row in partitions}
    formats = Counter()
    seen = set()
    exact_duplicates = 0
    corrupt = []
    corrupt_count = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(paths), 512):
            batch = paths[start:start + 512]
            for index, (path, checked) in enumerate(zip(batch, pool.map(inspect_image, batch)), start + 1):
                if checked is None:
                    corrupt_count += 1
                    if len(corrupt) < 20:
                        corrupt.append(path.name)
                else:
                    digest, description = checked
                    exact_duplicates += digest in seen
                    seen.add(digest)
                    formats[description] += 1
                if index % 10_000 == 0:
                    print(f"Checked {index} of {len(paths)} images", flush=True)
    columns = {field: fields.index(field) for field in SHIFT_FIELDS}
    report = {
        "source": "https://www.kaggle.com/datasets/jessicali9530/celeba-dataset",
        "kaggle_version": source_version,
        "images": len(paths), "attribute_rows": len(attrs), "attribute_columns": len(fields),
        "missing_images": len(attrs.keys() - names),
        "images_without_attributes": len(names - attrs.keys()),
        "attribute_positive_counts": {
            field: sum(row[column] == 1 for row in attrs.values())
            for field, column in columns.items()
        },
        "sidecar_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in root.glob("*.csv")},
        "mirror_image_partitions": dict(Counter(row["partition"] for row in partitions)),
        "mirror_partition_duplicate_rows": len(partitions) - len(partition_names),
        "mirror_partition_missing_images": len(partition_names.symmetric_difference(names)),
        "decoded_images": sum(formats.values()), "image_formats": dict(formats),
        "corrupt_images": corrupt_count, "corrupt_example_names": corrupt,
        "extra_byte_identical_files": exact_duplicates,
    }
    single_file_zip = root.parent / "list_attr_celeba.csv.zip"
    if single_file_zip.is_file():
        with ZipFile(single_file_zip) as archive:
            standalone_hash = sha256(archive.read("list_attr_celeba.csv")).hexdigest()
        report["attribute_matches_single_file_download"] = (
            standalone_hash == report["sidecar_sha256"]["list_attr_celeba.csv"]
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New JSON report path")
    parser.add_argument("--source-version", type=int)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output already exists")
    if args.workers < 1:
        parser.error("--workers must be positive")
    report = audit(args.root, source_version=args.source_version, workers=args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
