"""Download ARMBench segmentation (CC BY 4.0) from Hugging Face. Interrupted downloads resume."""

import argparse
import hashlib
import subprocess
from pathlib import Path

REVISION = "4444a1cc2c592afc3eea2b7da63aff11328e9aea"
BASE = f"https://huggingface.co/datasets/amazon/armbench-segmentation/resolve/{REVISION}"
FILES = {
    "tiny": (
        "archive/armbench-segmentation-tiny.tar.gz",
        1_564_893,
        "30f2539a2c8ae32ae25000ee9025657e2c49529cf9e513196597f9a94e7ca0d7",
    ),
    "baseline": (
        "baseline/latest.pt",
        351_086_890,
        "8ffa64e398e0cce6d9f0b352e62dde7f42de75f7dfd8f58c64ab4e3f65ffadd7",
    ),
    "full": (
        "archive/armbench-segmentation-0.1.tar.gz",
        19_814_367_023,
        "ba09e89c7967ad42213b0077b0da1a2267d96ba1943dc439116b23a107b80b41",
    ),
}


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name: str, root: Path) -> Path:
    remote, size, digest = FILES[name]
    target = root / Path(remote).name
    root.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.stat().st_size < size:
        cmd = [
            "curl",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            "20",
            "--retry-all-errors",
        ]
        subprocess.run([*cmd, "--continue-at", "-", "--output", str(target), f"{BASE}/{remote}"], check=True)
    if sha256(target) != digest:
        raise SystemExit(f"{target} does not match the published checksum")
    print(f"{target}: ok", flush=True)
    return target


def extract(archive: Path, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xzf", str(archive), "-C", str(root)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=list(FILES), help=f"any of {', '.join(FILES)}")
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()
    for name in args.names:
        path = fetch(name, args.root / "archive")
        if name != "baseline":
            extract(path, args.root / f"armbench-{name}")
