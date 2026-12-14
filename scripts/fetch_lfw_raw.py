"""Fetch the scikit-learn-pinned LFW funneled archive without making resized copies."""
import argparse
from hashlib import sha256
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from scripts.prepare_lfw import ARCHIVE_SHA256


SOURCE = "https://ndownloader.figshare.com/files/5976015"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/lfw"))
    args = parser.parse_args()
    target = args.output / "lfw_funneled"
    if target.is_dir():
        print(f"Using existing LFW source: {target}")
        return
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".download-", dir=args.output) as temporary:
        staging = Path(temporary)
        archive = staging / "lfw-funneled.tgz"
        digest = sha256()
        with urlopen(SOURCE, timeout=90) as response, archive.open("xb") as output:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != ARCHIVE_SHA256:
            raise ValueError("LFW archive checksum mismatch")
        with tarfile.open(archive) as source:
            members = source.getmembers()
            if any(not (item.isfile() or item.isdir()) for item in members):
                raise ValueError("Unexpected special member in LFW archive")
            source.extractall(staging, members=members, filter="data")
        (staging / "lfw_funneled").rename(target)
    print(f"LFW originals available at {target}")


if __name__ == "__main__":
    main()
