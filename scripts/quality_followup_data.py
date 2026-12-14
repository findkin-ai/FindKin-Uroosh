"""Source-disjoint flower inputs for the non-identity quality follow-up."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import PurePosixPath
import random
import tarfile

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from scripts.quality_study_data import ARCHIVE_SHA, CATEGORIES, LABELS, digest, perceptual_hash


SEED = 16341
SIZE = 128
PARTITIONS = {"train": 48, "validation": 12, "test": 12, "shift": 12}


def select_sources(archive_path, earlier_manifest):
    if digest(archive_path) != ARCHIVE_SHA:
        raise ValueError("Unexpected Flowers archive checksum")
    previous = json.loads(earlier_manifest.read_bytes())
    if len(previous) != 480 or not all("archive_member" in item and "dhash" in item for item in previous):
        raise ValueError("Expected the original quality study's complete source manifest")
    seen_names = {item["archive_member"] for item in previous}
    seen_flickr = {PurePosixPath(name).stem.split("_")[0] for name in seen_names}
    seen_hashes = [int(item["dhash"], 16) for item in previous]
    seen_bytes = set()
    candidates = {kind: [] for kind in CATEGORIES}
    with tarfile.open(archive_path, "r|gz") as tar:
        for member in tar:
            parts = PurePosixPath(member.name).parts
            if (not member.isfile() or len(parts) != 3 or parts[0] != "flower_photos"
                    or parts[1] not in candidates or not parts[2].endswith(".jpg")
                    or member.name in seen_names or PurePosixPath(parts[2]).stem.split("_")[0] in seen_flickr):
                continue
            with Image.open(BytesIO(tar.extractfile(member).read())) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                prior_frame = ImageOps.fit(image, (96, 96), Image.Resampling.LANCZOS)
                match = perceptual_hash(prior_frame)
                if any((match ^ other).bit_count() <= 4 for other in seen_hashes):
                    continue
                frame = np.asarray(ImageOps.fit(image, (SIZE, SIZE), Image.Resampling.LANCZOS)).copy()
            candidates[parts[1]].append((member.name, match, frame))
    rng = random.Random(SEED)
    result = {split: [] for split in PARTITIONS}
    for category in CATEGORIES:
        options = sorted(candidates[category], key=lambda item: item[0])
        rng.shuffle(options)
        take = iter(options)
        for split, count in PARTITIONS.items():
            kept = 0
            while kept < count:
                try:
                    path, match, frame = next(take)
                except StopIteration as exc:
                    raise ValueError(f"Insufficient disjoint sources for {category} / {split}") from exc
                flickr_id = PurePosixPath(path).stem.split("_")[0]
                image_hash = sha256(frame.tobytes()).hexdigest()
                if flickr_id in seen_flickr or image_hash in seen_bytes or any((match ^ p).bit_count() <= 4 for p in seen_hashes):
                    continue
                seen_flickr.add(flickr_id)
                seen_bytes.add(image_hash)
                seen_hashes.append(match)
                result[split].append(({"source": image_hash[:16], "split": split, "category": category,
                                       "archive_member": path, "flickr_id": flickr_id,
                                       "sha256": image_hash, "dhash96": f"{match:016x}"}, frame))
                kept += 1
    assert len({record["source"] for rows in result.values() for record, _ in rows}) == sum(PARTITIONS.values()) * len(CATEGORIES)
    return result


def jpeg(array, quality, offset=None):
    if offset is not None:
        rows, cols = offset
        array = np.pad(array, ((rows, 8 - rows), (cols, 8 - cols), (0, 0)), mode="reflect")
    with BytesIO() as stream:
        Image.fromarray(array).save(stream, format="JPEG", quality=quality, subsampling=2)
        stream.seek(0)
        with Image.open(stream) as decoded:
            result = np.asarray(decoded.convert("RGB")).copy()
    if offset is not None:
        result = result[rows:rows + SIZE, cols:cols + SIZE].copy()
    return result


def motion_blur(array, taps):
    padded = np.pad(array, ((0, 0), (taps // 2, taps // 2), (0, 0)), mode="reflect")
    return np.rint(sum(padded[:, i:i + SIZE].astype(np.float32) for i in range(taps)) / taps).astype(np.uint8)


def variants(array, source, shifted=False):
    rng = random.Random(SEED ^ int(source[:16], 16) ^ (313 if shifted else 0))
    if shifted:
        taps = rng.choice((7, 9, 11))
        gamma = round(rng.uniform(1.4, 1.9), 3)
        quality = rng.randint(32, 52)
        grid = (rng.randint(1, 7), rng.randint(1, 7))
        dim = np.rint(255 * (array / 255.0) ** gamma * .79).astype(np.uint8)
        return [array, motion_blur(array, taps), dim, jpeg(array, quality, grid)], [
            "unaltered", {"motion_taps": taps}, {"gamma": gamma, "scale": .79}, {"quality": quality, "offset": grid}
        ]
    radius = round(rng.uniform(1.35, 3.2), 3)
    intensity = round(rng.uniform(.26, .59), 3)
    quality = rng.randint(8, 24)
    original = Image.fromarray(array)
    return [array, np.asarray(original.filter(ImageFilter.GaussianBlur(radius))),
            np.asarray(ImageEnhance.Brightness(original).enhance(intensity)), jpeg(array, quality)], [
        "unaltered", {"gaussian_radius": radius}, {"brightness": intensity}, {"quality": quality}
    ]


def build_cases(sources, shifted=False):
    frames, labels, metadata = [], [], []
    for record, base in sources:
        examples, conditions = variants(base, record["source"], shifted)
        frames.extend(examples)
        labels.extend(range(len(LABELS)))
        metadata.extend({"source": record["source"], "label": label, "settings": settings}
                        for label, settings in zip(LABELS, conditions))
    assert set(Counter(labels).values()) == {len(sources)}
    return np.stack(frames), np.array(labels, dtype=np.int64), metadata


def statistics(images):
    gray = images.astype(np.float32) @ np.asarray([.299, .587, .114], dtype=np.float32) / 255
    h, v = np.abs(np.diff(gray, axis=2)), np.abs(np.diff(gray, axis=1))
    block = np.arange(7, gray.shape[1] - 1, 8)
    inside = np.ones(h.shape[2], dtype=bool)
    inside[block] = False
    lap = 4*gray[:, 1:-1, 1:-1] - gray[:, :-2, 1:-1] - gray[:, 2:, 1:-1] - gray[:, 1:-1, :-2] - gray[:, 1:-1, 2:]
    return np.column_stack((
        gray.mean(axis=(1, 2)), gray.std(axis=(1, 2)), (gray < .25).mean(axis=(1, 2)),
        np.log1p(10000 * lap.var(axis=(1, 2))),
        h[:, :, block].mean(axis=(1, 2)) / (h[:, :, inside].mean(axis=(1, 2)) + 1e-6),
        v[:, block, :].mean(axis=(1, 2)) / (v[:, inside, :].mean(axis=(1, 2)) + 1e-6),
    ))
