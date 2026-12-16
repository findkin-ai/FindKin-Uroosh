"""Source-group audit and development-only five-condition CPU timing pilot."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import random
import subprocess
import sys
import tarfile
from time import perf_counter, process_time
import ctypes
from ctypes import wintypes

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
sys.path.insert(0, str(ROOT))
from scripts.quality_study_data import ARCHIVE_SHA, CATEGORIES, digest, perceptual_hash

SEED = 42
BATCH = 32
MODELS = ("Texture CNN", "Lightweight residual CNN", "MobileNetV3-Small", "ResNet18", "Statistical baseline")
SIDES = (96, 128)
PILOT_TRAIN = 300
PILOT_VALIDATION = 75
EPOCHS = 2


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def split_sources(plan, out):
    archive = ROOT / plan["dataset"]["archive"]
    if digest(archive) != ARCHIVE_SHA:
        raise ValueError("Unexpected Flowers archive digest")
    previous = {row["archive_member"]
                for file in plan["dataset"]["exclude_sources_from"]
                for row in json.loads((ROOT / file).read_bytes())}
    rows, corrupt = [], []
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = PurePosixPath(member.name)
            if not member.isfile() or len(name.parts) != 3 or name.parts[1] not in CATEGORIES or name.suffix.lower() != ".jpg":
                continue
            raw = tar.extractfile(member).read()
            try:
                with Image.open(BytesIO(raw)) as opened:
                    corrected = ImageOps.exif_transpose(opened).convert("RGB")
                    crops = [ImageOps.fit(corrected, (side, side), Image.Resampling.LANCZOS) for side in SIDES]
                rows.append({"name": member.name, "category": name.parts[1],
                             "flickr": name.stem.split("_")[0], "raw_hash": sha256(raw).hexdigest(),
                             "rgb_hash": sha256(crops[-1].tobytes()).hexdigest(),
                             "dhash": tuple(perceptual_hash(frame) for frame in crops)})
            except OSError:
                corrupt.append(member.name)
    if {row["name"] for row in rows}.intersection(previous) != previous:
        raise ValueError("A previous source could not be fingerprinted")

    parents = list(range(len(rows)))

    def find(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    fingerprints = {}
    for i, row in enumerate(rows):
        for key in ("flickr", "raw_hash", "rgb_hash"):
            identifier = (key, row[key])
            first = fingerprints.setdefault(identifier, i)
            parents[find(i)] = find(first)
    hashes = [r["dhash"] for r in rows]
    for i, (lo, hi) in enumerate(hashes):
        for j in range(i):
            x, y = hashes[j]
            if (lo ^ x).bit_count() <= 4 or (hi ^ y).bit_count() <= 4:
                parents[find(i)] = find(j)
    components = {}
    for i, row in enumerate(rows):
        components.setdefault(find(i), []).append(row)
    eligible = {category: [] for category in CATEGORIES}
    excluded = 0
    for group in components.values():
        names = sorted(r["name"] for r in group)
        if previous.intersection(names):
            excluded += len(names)
            continue
        exemplar = min(group, key=lambda row: row["name"])
        record = {**exemplar, "group": sha256("\n".join(names).encode()).hexdigest(),
                  "group_size": len(group)}
        eligible[record["category"]].append(record)
    quotas = plan["dataset"]["allocated_originals"]
    roles = {key: [] for key in quotas}
    rng = random.Random(plan["dataset"]["partition_seed"])
    for kind, candidates in eligible.items():
        candidates.sort(key=lambda row: row["name"])
        rng.shuffle(candidates)
        offset = 0
        for role, total in quotas.items():
            count = total // len(CATEGORIES)
            taken = candidates[offset:offset + count]
            if len(taken) != count:
                raise ValueError(f"Only {len(candidates)} eligible groups for {kind}")
            roles[role].extend(taken)
            offset += count
    all_rows = [row for role in roles.values() for row in role]
    for key in ("group", "name", "flickr", "raw_hash", "rgb_hash"):
        if len({r[key] for r in all_rows}) != len(all_rows):
            raise ValueError(f"A source or group overlaps: {key}")
    save(out / "sealed-final-manifest.json", roles["final"])
    save(out / "development-manifest.json", {role: rows for role, rows in roles.items() if role != "final"})
    counts = {role: len(records) for role, records in roles.items()}
    save(out / "split-audit.json", {"archive_sha256": ARCHIVE_SHA, "archive_originals": len(rows) + len(corrupt),
                                    "corrupt_count": len(corrupt), "previous_originals": len(previous),
                                    "excluded_prior_linked_originals": excluded, "groups_in_archive": len(components),
                                    "eligible_groups_by_species": {k: len(v) for k, v in eligible.items()},
                                    "assigned_groups": counts, "overlap": 0,
                                    "final_manifest_sha256": digest(out / "sealed-final-manifest.json")})
    pilot = {}
    for role, limit in (("train", PILOT_TRAIN), ("selection", PILOT_VALIDATION)):
        for kind in CATEGORIES:
            pilot[role, kind] = [r["name"] for r in roles[role] if r["category"] == kind][:limit // len(CATEGORIES)]
    return archive, {role: [name for key, names in pilot.items() if key[0] == role for name in names]
                     for role in ("train", "selection")}


def make_variants(base, name, ranges):
    rng = random.Random(SEED ^ int(sha256(name.encode()).hexdigest()[:16], 16))
    blur = base.filter(ImageFilter.GaussianBlur(rng.uniform(*ranges["blur_radius_px"])))
    dim = ImageEnhance.Brightness(base).enhance(rng.uniform(*ranges["brightness_multiplier"]))
    with BytesIO() as stream:
        base.save(stream, format="JPEG", quality=rng.randint(*ranges["jpeg_quality"]), subsampling=2)
        stream.seek(0)
        with Image.open(stream) as encoded:
            jpeg = encoded.convert("RGB")
    w, h = base.size
    area = w * h * rng.uniform(*ranges["occluded_area_fraction"])
    aspect = rng.uniform(0.7, 1.4)
    box_w, box_h = round((area * aspect) ** 0.5), round((area / aspect) ** 0.5)
    x, y = rng.randint(0, w - box_w), rng.randint(0, h - box_h)
    occluded = base.copy()
    occluded.paste(tuple(rng.randint(0, 255) for _ in range(3)), (x, y, x + box_w, y + box_h))
    return np.stack([np.asarray(img) for img in (base, blur, dim, jpeg, occluded)])


def prepare(plan, out):
    started = perf_counter()
    archive, split = split_sources(plan, out)
    selected = {name for members in split.values() for name in members}
    variants = {}
    generation = perf_counter()
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if member.name not in selected:
                continue
            with Image.open(BytesIO(tar.extractfile(member).read())) as opened:
                rgb = ImageOps.exif_transpose(opened).convert("RGB")
                crop = ImageOps.fit(rgb, (128, 128), Image.Resampling.LANCZOS)
            variants[member.name] = make_variants(crop, member.name, plan["corruptions"]["development"])
    if variants.keys() != selected:
        raise ValueError("Pilot JPEG extraction incomplete")
    for role, names in split.items():
        np.save(out / f"{role}.npy", np.concatenate([variants[n] for n in names]))
    save(out / "pilot-cohort.json", {"source_counts": {k: len(v) for k, v in split.items()},
                                   "partition_audit_s": generation - started,
                                   "pilot_generation_s": perf_counter() - generation,
                                   "names": split})


class Memory(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (field, ctypes.c_size_t) for field in ("peak_rss", "rss", "peak_paged", "paged",
                                              "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]


def memory_mib():
    counters = Memory()
    counters.cb = ctypes.sizeof(counters)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),
                                                   ctypes.byref(counters), counters.cb):
        raise OSError("Could not measure Windows process memory")
    return counters.peak_rss / (1024 ** 2)


def train_model(name, out):
    from sklearn.metrics import accuracy_score, f1_score, log_loss
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import torch
    from torch import nn
    from scripts.quality_followup_data import statistics
    from scripts.quality_followup_models import TextureCNN, make_parts, transform
    import os

    class ResidualBlock(nn.Module):
        def __init__(self, channels, width, stride):
            super().__init__()
            self.block = nn.Sequential(nn.Conv2d(channels, width, 3, stride, 1, bias=False),
                                       nn.BatchNorm2d(width), nn.ReLU(),
                                       nn.Conv2d(width, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width))
            self.skip = nn.Identity() if channels == width and stride == 1 else nn.Sequential(
                nn.Conv2d(channels, width, 1, stride, bias=False), nn.BatchNorm2d(width))

        def forward(self, x):
            return torch.relu(self.block(x) + self.skip(x))

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    x, v = (np.load(out / f"{role}.npy") for role in ("train", "selection"))
    y, w = (np.tile(np.arange(5), len(a) // 5) for a in (x, v))

    def score(labels, probabilities):
        labels_hat = probabilities.argmax(axis=1)
        return {"loss": log_loss(labels, probabilities), "accuracy": accuracy_score(labels, labels_hat),
                "macro_f1": f1_score(labels, labels_hat, average="macro", zero_division=0)}

    start = perf_counter()
    cache_s = 0.0
    cache_cpu_s = 0.0
    epochs = []
    if name == "Statistical baseline":
        fit_start, fit_cpu = perf_counter(), process_time()
        baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        baseline.fit(statistics(x), y)
        fit_seconds, cpu_seconds = perf_counter() - fit_start, process_time() - fit_cpu
        evaluation = perf_counter()
        def predict(a):
            return baseline.predict_proba(statistics(a))
        train, validation = score(y, predict(x)), score(w, predict(v))
        epochs.append({"epoch": None, "train_s": fit_seconds, "evaluation_s": perf_counter()-evaluation,
                       "train_cpu_s": cpu_seconds, "train": train, "validation": validation})
        parameters = trainable = 35
        input_data = v
    else:
        if name == "Texture CNN":
            net = TextureCNN()
            net[-1] = nn.Linear(288, 5)
        elif name == "Lightweight residual CNN":
            net = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
                                ResidualBlock(16, 16, 1), ResidualBlock(16, 24, 2),
                                ResidualBlock(24, 40, 2), nn.AdaptiveAvgPool2d((3, 3)),
                                nn.Flatten(), nn.Dropout(0.0), nn.Linear(360, 5))
        else:
            parts = make_parts(name, ROOT / "outputs/quality-study/sources")
            torch.manual_seed(SEED)
            net = nn.Sequential(parts[0], parts[1], nn.Linear(parts[2], 5))
        frozen = name in ("MobileNetV3-Small", "ResNet18")
        x, v = transform(x, 128, frozen), transform(v, 128, frozen)
        input_data = v
        trainable_net = net[-1] if frozen else net

        @torch.inference_mode()
        def predict(tensor):
            return net(tensor).softmax(dim=1).numpy()

        @torch.no_grad()
        def embed(tensor):
            return torch.cat([net[1](net[0](batch)) for batch in tensor.split(BATCH)])

        if frozen:
            stage, cpu = perf_counter(), process_time()
            x, v = embed(x), embed(v)
            cache_s, cache_cpu_s = perf_counter() - stage, process_time() - cpu

        @torch.inference_mode()
        def predict_stage(tensor):
            return np.concatenate([trainable_net(b).softmax(dim=1).numpy() for b in tensor.split(BATCH)])

        optimizer = torch.optim.AdamW(trainable_net.parameters(), lr=.003 if frozen else .001, weight_decay=.0001)
        criterion = nn.CrossEntropyLoss()
        g = torch.Generator().manual_seed(SEED)
        target = torch.from_numpy(y)
        best, chosen = -1, None
        for epoch in range(1, EPOCHS + 1):
            trainable_net.train()
            phase, phase_cpu = perf_counter(), process_time()
            for indices in torch.randperm(len(y), generator=g).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(trainable_net(x[indices]), target[indices])
                loss.backward()
                optimizer.step()
            fit_seconds, cpu_seconds = perf_counter() - phase, process_time() - phase_cpu
            trainable_net.eval()
            evaluation = perf_counter()
            train, validation = score(y, predict_stage(x)), score(w, predict_stage(v))
            epochs.append({"epoch": epoch, "train_s": fit_seconds, "train_cpu_s": cpu_seconds,
                           "evaluation_s": perf_counter()-evaluation, "train": train, "validation": validation})
            if validation["macro_f1"] > best:
                best = validation["macro_f1"]
                chosen = {key: val.clone() for key, val in trainable_net.state_dict().items()}
        trainable_net.load_state_dict(chosen)
        net.eval()
        parameters = sum(p.numel() for p in net.parameters())
        trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    for i in range(15):
        predict(input_data[i:i+1])
    inference = []
    for i in range(80):
        t0 = perf_counter()
        predict(input_data[i:i+1])
        inference.append((perf_counter() - t0) * 1000)
    for row in epochs:
        cores = row["train_cpu_s"] / row["train_s"]
        row["effective_cpu_cores"] = cores
        row["host_cpu_utilization_pct"] = 100 * cores / os.cpu_count()
    save(out / f"model-{MODELS.index(name)}.json", {"model": name, "parameters": parameters,
         "trainable_parameters": trainable, "feature_cache_s": cache_s, "cache_cpu_s": cache_cpu_s,
         "wall_s": perf_counter()-start, "peak_working_set_mib": memory_mib(), "epochs": epochs,
         "inference_median_ms": float(np.median(inference)), "inference_p95_ms": float(np.percentile(inference, 95))})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(WORK / "runs"):
        parser.error("Output must be under the study's runs directory")
    if args.model:
        train_model(args.model, out)
        return
    out.mkdir(parents=True)
    plan = json.loads((WORK / "protocol.proposed.json").read_bytes())
    plan["dataset"]["allocated_originals"] = plan["dataset"]["target_originals"]
    save(out / "configuration.json", {"protocol": plan, "runner_sha256": digest(Path(__file__)),
         "seed": SEED, "pilot": {"train_originals": PILOT_TRAIN, "validation_originals": PILOT_VALIDATION},
         "batch": BATCH, "threads": 4, "epochs": EPOCHS})
    prepare(plan, out)
    print("Source-group audit completed. Training/selection variants generated.", flush=True)
    for model in MODELS:
        t0 = perf_counter()
        subprocess.run([sys.executable, "-B", __file__, str(out), "--model", model], check=True)
        print(model, "wall seconds including child startup", round(perf_counter() - t0, 2), flush=True)


if __name__ == "__main__":
    main()
