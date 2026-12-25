"""Download the UR10e arm model from MuJoCo Menagerie (BSD licence, 35 MB) into data/robot."""

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

COMMIT = "0b8773ab17a2472e819ac366cd9f73d4df352435"
MODEL = "universal_robots_ur10e"
LISTING = f"https://api.github.com/repos/google-deepmind/mujoco_menagerie/git/trees/{COMMIT}?recursive=1"
FILES = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{COMMIT}"
OUT = Path("data/robot")


def fetch(entry: dict[str, Any]) -> int:
    target = OUT / entry["path"]
    if not target.exists() or target.stat().st_size != entry["size"]:
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{FILES}/{entry['path']}", timeout=60) as response:
            content = response.read()
        if len(content) != entry["size"]:
            raise OSError(f"{entry['path']}: {len(content)} bytes instead of {entry['size']}")
        target.write_bytes(content)
    return entry["size"]


if __name__ == "__main__":
    with urllib.request.urlopen(LISTING, timeout=60) as response:
        tree = json.load(response)["tree"]
    wanted = [e for e in tree if e["type"] == "blob" and e["path"].startswith(f"{MODEL}/")]
    with ThreadPoolExecutor(8) as pool:
        total = sum(pool.map(fetch, wanted))
    print(f"{len(wanted)} files, {total / 1e6:.0f} MB in {OUT / MODEL}")
