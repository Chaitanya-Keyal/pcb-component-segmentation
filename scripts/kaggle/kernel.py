"""Kaggle kernel: run the Exercise 1 trials listed in scripts/kaggle/jobs.txt on Kaggle's GPU.

Pushed by scripts/kaggle/push.sh. Unpacks the code dataset (a git archive of this repo),
links the GraphPCB dataset, builds the crops, runs each job line as arguments to
src.classification.train, and copies the new results to /kaggle/working/out. The built
data stays in /tmp, so the downloadable output holds only results.
"""

import pathlib
import shutil
import subprocess
import sys
import tarfile

INPUT = pathlib.Path("/kaggle/input")
REPO = pathlib.Path("/tmp/repo")
OUT = pathlib.Path("/kaggle/working/out")


def run(*args, check=True):
    print("$", *args, flush=True)
    return subprocess.run([sys.executable, *args], cwd=REPO, check=check)


archive = next(INPUT.rglob("repo.tar.gz"), None)
if archive:
    with tarfile.open(archive) as tar:
        tar.extractall(REPO, filter="data")
else:  # Kaggle unpacked the archive on upload
    shutil.copytree(next(INPUT.rglob("src/classification")).parents[1], REPO)
(REPO / "data" / "raw").mkdir(parents=True, exist_ok=True)
# Kaggle's mount path for datasets has changed over time, so find the folder instead.
graphpcb = next(
    p for depth in range(1, 5) for p in INPUT.glob("*/" * depth + "GraphPCB")
)
print("GraphPCB found at", graphpcb, flush=True)
(REPO / "data" / "raw" / "graphpcb").symlink_to(graphpcb.parent)
try:
    import pycocotools  # noqa: F401
except ImportError:
    run("-m", "pip", "install", "-q", "pycocotools")

run("-m", "scripts.build_annotations")
run("-m", "scripts.build_crops")
results = REPO / "results" / "classification"
before = {p.name for p in results.iterdir()}
for line in (REPO / "scripts" / "kaggle" / "jobs.txt").read_text().splitlines():
    if line.strip() and not line.startswith("#"):
        run("-u", "-m", "src.classification.train", *line.split(), check=False)

OUT.mkdir(parents=True)
shutil.copy(REPO / "classification_stats.json", OUT)
for run_dir in results.iterdir():
    if run_dir.name not in before:
        shutil.copytree(run_dir, OUT / "results" / run_dir.name)
        ckpt = REPO / "checkpoints" / "cls" / run_dir.name
        for name in ("best.pt", "probs.npz"):
            if (ckpt / name).exists():
                (OUT / "checkpoints" / run_dir.name).mkdir(parents=True, exist_ok=True)
                shutil.copy(ckpt / name, OUT / "checkpoints" / run_dir.name)
