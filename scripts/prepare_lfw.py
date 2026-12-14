"""Audit the funneled LFW release and freeze a FindKin-specific held-out split."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random

from PIL import Image


ARCHIVE_SHA256 = "b47c8422c8cded889dc5a13418c4bc2abbda121092b3533a83306f90d900100a"


def inspect(path):
    raw = path.read_bytes()
    with Image.open(BytesIO(raw)) as image:
        rgb = image.convert("RGB")
        size = rgb.size
        pixel_digest = sha256(f"{size}:".encode() + rgb.tobytes()).hexdigest()
        small = rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        values = tuple(small.getdata())
    dhash = sum(int(values[i] > values[i + 1]) << (i - i // 9)
                for i in range(72) if i % 9 != 8)
    return path, size, sha256(raw).hexdigest(), pixel_digest, dhash, values


def audit(root, *, excluded_identities=()):
    excluded_identities = set(excluded_identities)
    paths = sorted(path for path in root.glob("*/*.jpg") if path.parent.name not in excluded_identities)
    if not paths:
        raise ValueError("Expected the extracted lfw_funneled identity directories")
    groups = defaultdict(list)
    raw_counts = Counter()
    dimensions = Counter()
    corrupt = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        def safe(path):
            try:
                return inspect(path)
            except (OSError, ValueError):
                return None
        for row in pool.map(safe, paths):
            if row is None:
                corrupt += 1
                continue
            path, size, _, digest, _, _ = row
            raw_counts[path.parent.name] += 1
            dimensions[f"{size[0]}x{size[1]}"] += 1
            groups[digest].append(row)

    unique = []
    conflicts = 0
    duplicates = 0
    for rows in groups.values():
        duplicates += len(rows) - 1
        if len({row[0].parent.name for row in rows}) > 1:
            conflicts += len(rows)
        else:
            unique.append(rows[0])
    # Four 16-bit blocks guarantee a shared block for Hamming distance <= 3.
    bands = defaultdict(list)
    excluded = set()
    near_pairs = Counter()
    for i, (path, _, _, _, code, gray) in enumerate(unique):
        keys = [(j, (code >> (16 * j)) & 65535) for j in range(4)]
        candidates = {other for key in keys for other in bands[key]}
        for other in candidates:
            other_path, _, _, _, other_code, other_gray = unique[other]
            if ((other_code ^ code).bit_count() <= 3
                    and sum(abs(a - b) for a, b in zip(gray, other_gray)) <= 72 * 5):
                same = path.parent == other_path.parent
                near_pairs["same_identity" if same else "different_identity"] += 1
                excluded.add(i)
                if not same:
                    excluded.add(other)
        for key in keys:
            bands[key].append(i)
    eligible = defaultdict(list)
    for i, row in enumerate(unique):
        path, _, hash_bytes, _, _, _ = row
        if i not in excluded:
            eligible[path.parent.name].append((path.relative_to(root).as_posix(), hash_bytes))
    counts = Counter(map(len, eligible.values()))
    result = {
        "images": len(paths), "identities": len(raw_counts), "dimensions": dict(dimensions),
        "corrupt_images": corrupt, "raw_images_per_identity_histogram": dict(sorted(Counter(raw_counts.values()).items())),
        "exact_decoded_extra_images": duplicates, "conflicting_exact_images_excluded": conflicts,
        "near_duplicate_candidate_pairs": dict(near_pairs), "near_duplicate_images_excluded": len(excluded),
        "retained_images": sum(map(len, eligible.values())), "retained_identities": len(eligible),
        "retained_images_per_identity_histogram": dict(sorted(counts.items())),
        "identities_with_at_least": {str(n): sum(v for k,v in counts.items() if k >= n)
                                     for n in (1,3,4,5,6,8,10,12,15,20)},
    }
    return eligible, result


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(obj, handle, indent=2)
        handle.write("\n")


def build(eligible, audit_result, plan, output):
    rng = random.Random(plan["seed"])
    identities = sorted(eligible)
    rng.shuffle(identities)
    labels = {name: i + 1 for i, name in enumerate(sorted(identities))}
    records = []
    for group in plan["groups"]:
        roles = group["roles"]
        if group["count"] < 1 or any(n < 1 for n in roles.values()):
            raise ValueError("Split quotas must be positive")
        minimum = sum(roles.values())
        selected = [name for name in identities if len(eligible[name]) >= minimum][:group["count"]]
        if len(selected) != group["count"]:
            raise ValueError(f"Cannot meet count for roles {list(roles)}")
        used = set(selected)
        identities = [name for name in identities if name not in used]
        for name in selected:
            paths = iter(rng.sample(eligible[name], minimum))
            for split, count in roles.items():
                for _ in range(count):
                    relative, digest = next(paths)
                    records.append({"path": relative, "image_sha256": digest,
                                    "identity": labels[name], "split": split,
                                    "domain": "unknown" if split.endswith("unknown") else "known"})
    locked = output.with_suffix(".locked.json")
    if output.exists() or locked.exists():
        raise FileExistsError("Choose a fresh split output")
    locked_records = [row for row in records if row["split"] == "shifted_test_locked"]
    write_json(locked, {"records": locked_records, "transform": plan["locked_transform"]})
    manifest = {
        "dataset": "LFW", "schema_version": 2, "protocol": "heldout_identity",
        "locked": True, "shift_manifest": locked.name,
        "shift_manifest_sha256": sha256(locked.read_bytes()).hexdigest(),
        "archive_sha256": ARCHIVE_SHA256, "plan": plan, "audit": audit_result,
        "split_counts": dict(Counter(row["split"] for row in records)),
        "records": [row for row in records if row["split"] != "shifted_test_locked"],
    }
    write_json(output, manifest)
    print("Frozen split", manifest["split_counts"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.plan) != bool(args.output):
        parser.error("Provide both a split plan and output, or use audit mode")
    eligible, result = audit(args.root)
    print(json.dumps(result, indent=2), flush=True)
    if args.audit_output:
        write_json(args.audit_output, result)
    if args.plan:
        build(eligible, result, json.loads(args.plan.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
