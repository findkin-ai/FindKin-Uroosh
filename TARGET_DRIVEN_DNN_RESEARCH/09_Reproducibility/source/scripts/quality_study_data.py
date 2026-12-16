"""Build paired quality conditions from a checksum-verified flowers archive."""
from collections import Counter
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import PurePosixPath
import random
import tarfile

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


ARCHIVE_SHA = "4c54ace7911aaffe13a365c34f650e71dd5bf1be0a58b464e5a7183e3e595d9c"
SIZE = 96
SEED = 341
LABELS = ("Clean", "Blur", "Low illumination", "JPEG compression")
CATEGORIES = ("daisy", "dandelion", "roses", "sunflowers", "tulips")
PARTITION = {"train": 64, "validation": 16, "test": 16}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def perceptual_hash(image):
    pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    return int.from_bytes(np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes(), "big")


def read_archive(path):
    if digest(path) != ARCHIVE_SHA:
        raise ValueError("Flower archive bytes differ from the published release")
    groups = {name: [] for name in CATEGORIES}
    license_text = ""
    with tarfile.open(path, "r|gz") as archive:
        for item in archive:
            parts = PurePosixPath(item.name).parts
            if parts == ("flower_photos", "LICENSE.txt") and item.isfile():
                license_text = archive.extractfile(item).read().decode("utf-8", errors="replace")
            if (not item.isfile() or len(parts) != 3 or parts[0] != "flower_photos"
                    or parts[1] not in groups or not parts[2].endswith(".jpg")):
                continue
            with Image.open(BytesIO(archive.extractfile(item).read())) as source:
                image = ImageOps.fit(ImageOps.exif_transpose(source).convert("RGB"),
                                     (SIZE, SIZE), Image.Resampling.LANCZOS)
            array = np.asarray(image, dtype=np.uint8).copy()
            groups[parts[1]].append((item.name, sha256(array.tobytes()).hexdigest(),
                                     perceptual_hash(image), array))
    if sum(map(len, groups.values())) != 3670 or "creativecommons.org/licenses/by/2.0" not in license_text.lower():
        raise ValueError("Unexpected flowers inventory or attribution notice")
    return groups, license_text


def choose_sources(groups):
    rng = random.Random(SEED)
    seen_digests, seen_hashes = set(), []
    retained = {}
    classes = list(CATEGORIES)
    for category in classes:
        members = sorted(groups[category], key=lambda row: row[0])
        rng.shuffle(members)
        selected = []
        for record in members:
            _, sha, similarity, _ = record
            if sha in seen_digests or any((similarity ^ prior).bit_count() <= 4 for prior in seen_hashes):
                continue
            seen_digests.add(sha)
            seen_hashes.append(similarity)
            selected.append(record)
            if len(selected) == sum(PARTITION.values()):
                break
        if len(selected) != sum(PARTITION.values()):
            raise ValueError(f"Insufficient filtered records in {category}")
        retained[category] = selected
    result = {name: [] for name in PARTITION}
    for category, records in retained.items():
        offset = 0
        for label, count in PARTITION.items():
            for row in records[offset:offset + count]:
                result[label].append((category, *row))
            offset += count
    flat = [row for rows in result.values() for row in rows]
    assert len({row[1] for row in flat}) == len({row[2] for row in flat}) == len(flat)
    return result


def variants(frame, seed):
    rng = random.Random(seed)
    radius = round(rng.uniform(1.35, 3.2), 3)
    intensity = round(rng.uniform(.26, .59), 3)
    quality = rng.randint(8, 24)
    base = Image.fromarray(frame)
    with BytesIO() as stream:
        base.save(stream, format="JPEG", quality=quality, subsampling=2)
        stream.seek(0)
        with Image.open(stream) as compressed:
            jpeg = np.asarray(compressed.convert("RGB")).copy()
    samples = [frame, np.asarray(base.filter(ImageFilter.GaussianBlur(radius))),
               np.asarray(ImageEnhance.Brightness(base).enhance(intensity)), jpeg]
    return samples, ["none", radius, intensity, quality]


def prepare(path):
    groups, credit = read_archive(path)
    sources = choose_sources(groups)
    result = {}
    manifest = []
    for split, records in sources.items():
        frames, labels, metadata = [], [], []
        for category, name, sha, simple_hash, image in records:
            alias = sha[:12]
            images, settings = variants(image, SEED ^ int(sha[:16], 16))
            frames.extend(images)
            labels.extend(range(len(LABELS)))
            metadata.extend({"source": alias, "condition": condition, "strength": setting}
                            for condition, setting in zip(LABELS, settings))
            manifest.append({"source": alias, "split": split, "category": category,
                             "archive_member": name, "rgb_sha256": sha, "dhash": f"{simple_hash:016x}"})
        result[split] = (np.stack(frames), np.asarray(labels, dtype=np.int64), metadata)
    assert len({record["source"] for record in manifest}) == len(manifest)
    return result, manifest, credit


def statistical_features(images):
    gray = images.astype(np.float32) @ np.asarray([.299, .587, .114], dtype=np.float32) / 255
    average = gray.mean(axis=(1, 2))
    contrast = gray.std(axis=(1, 2))
    dark = (gray < .25).mean(axis=(1, 2))
    horiz, vert = np.abs(np.diff(gray, axis=2)), np.abs(np.diff(gray, axis=1))
    block = np.r_[7:SIZE - 1:8]
    mask = np.ones(SIZE - 1, dtype=bool)
    mask[block] = False
    hratio = horiz[:, :, block].mean(axis=(1, 2)) / (horiz[:, :, mask].mean(axis=(1, 2)) + 1e-6)
    vratio = vert[:, block, :].mean(axis=(1, 2)) / (vert[:, mask, :].mean(axis=(1, 2)) + 1e-6)
    lap = (4 * gray[:, 1:-1, 1:-1] - gray[:, 2:, 1:-1] - gray[:, :-2, 1:-1]
           - gray[:, 1:-1, 2:] - gray[:, 1:-1, :-2])
    return np.column_stack((average, contrast, dark, np.log1p(10000 * lap.var(axis=(1, 2))), hratio, vratio))
