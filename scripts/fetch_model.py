"""Download the trained RF-DETR Medium for small pictures (142 MB) to where the other scripts look for it."""

import shutil
import urllib.request
from pathlib import Path

from fetch_data import sha256

URL = (
    "https://github.com/alina0607/warehouse-tote-picking/releases/download/"
    "rfdetr-medium-432x432/rfdetr-medium-432x432.pth"
)
SHA256 = "b69091dec217e8718bb949aabbde3aabda001431cae5f7fcefe8344d79e3b5a4"
OUT = Path("runs/medium-full/checkpoint_best_total.pth")


if __name__ == "__main__":
    if OUT.exists():
        if sha256(OUT) != SHA256:
            raise SystemExit(f"{OUT} is a different model, perhaps your own. Move it away first.")
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        part = OUT.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=60) as response, part.open("wb") as f:
            shutil.copyfileobj(response, f)
        if sha256(part) != SHA256:
            raise SystemExit(f"{part} does not match the published checksum")
        part.rename(OUT)
    print(f"{OUT}: ok")
