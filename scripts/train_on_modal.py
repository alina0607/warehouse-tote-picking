"""Run train_segmentation.py on a rented GPU at modal.com. Checkpoints are kept in a Modal volume.

modal run scripts/train_on_modal.py --run medium-full --options "--size medium --epochs 5 --batch 8"
"""

import shlex
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
STORE = Path("/store")  # the volume: data/ holds the packed pictures, runs/ the results
WORK = Path("/work")
GPU = "A10"
CORES = 8

app = modal.App("warehouse-tote-picking")
volume = modal.Volume.from_name("warehouse-tote-picking", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .uv_pip_install(
        "rfdetr[train]==1.14.0",
        "torch==2.16.0",
        "torchvision==0.29.2",
        "supervision==0.34.2",
        "pycocotools==2.0.11",
    )
    .env({"PYTHONPATH": str(WORK / "src"), "PYTHONUNBUFFERED": "1"})
    .workdir(str(WORK))
)
if modal.is_local():
    image = image.add_local_dir(ROOT / "src", str(WORK / "src"), ignore=["**/__pycache__"]).add_local_file(
        ROOT / "scripts/train_segmentation.py", str(WORK / "scripts/train_segmentation.py")
    )


def unpack(subset: Path) -> None:
    """Copy the data to the local disk: reading single pictures from the volume is slow."""
    subset.mkdir(parents=True, exist_ok=True)
    packed = STORE / "data" / subset.name

    def extract(archive: Path) -> None:
        with tarfile.open(archive) as tar:
            tar.extractall(subset, filter="data")

    with ThreadPoolExecutor(CORES) as pool:
        list(pool.map(extract, sorted(packed.glob("images-*.tar"))))
    for split in ("train", "val"):
        (subset / f"{split}.json").write_bytes((packed / f"{split}.json").read_bytes())


def gpu_memory() -> int:
    """Memory in use on the GPU, in MB."""
    query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.run(query, capture_output=True, text=True, check=True).stdout)


@app.function(
    image=image,
    gpu=GPU,
    cpu=CORES,
    memory=32 * 1024,
    timeout=24 * 60 * 60,
    volumes={str(STORE): volume},
    retries=modal.Retries(max_retries=2, initial_delay=10.0),
    single_use_containers=True,
)
def train(run: str, options: str) -> None:
    start = time.time()
    unpack(WORK / "data/coco/mix-object-tote")
    print(f"data ready after {time.time() - start:.0f} s")

    out = STORE / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    (WORK / "runs").symlink_to(STORE / "runs")
    # A retry after a lost machine continues from the last finished epoch.
    resume = ["--resume"] if (out / "last.ckpt").exists() else []
    command = ["python", "scripts/train_segmentation.py", run, *shlex.split(options), *resume]
    training = subprocess.Popen(command)

    metrics, seen, saved, peak = out / "metrics.csv", "", 0.0, 0
    while training.poll() is None:
        time.sleep(5)
        peak = max(peak, gpu_memory())
        lines = metrics.read_text().splitlines() if metrics.exists() else []
        progress = ",".join(lines[-1].split(",")[:2]) if len(lines) > 1 else ""
        if progress != seen:
            print(f"{time.time() - start:.0f} s, epoch and step {progress}")
            seen = progress
        checkpoint = out / "last.ckpt"
        if checkpoint.exists() and checkpoint.stat().st_mtime > saved:
            saved = checkpoint.stat().st_mtime
            volume.commit()
    volume.commit()
    print(f"{(time.time() - start) / 60:.1f} min in total, at most {peak} MB of GPU memory")
    if training.returncode:
        raise RuntimeError(f"training stopped with code {training.returncode}")


@app.local_entrypoint()
def main(run: str, options: str = "") -> None:
    train.spawn(run, options).get()
