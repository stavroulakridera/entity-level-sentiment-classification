"""Preflight and launch the unchanged reviewer GPU protocol on a workstation."""
import argparse
import csv
import hashlib
import importlib.metadata
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FROZEN = {
    "group_train.csv": (61760, "5eb1c2471ff2c9d9586cf367da2469b907d9d3c6"),
    "group_test.csv": (6865, "0d1ca35655e1af53a845b3510eb03d7f7fe372b6"),
}
LABELS = {"Negative", "Neutral", "Positive", "Irrelevant"}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def audit_split(directory, expected=FROZEN):
    cohorts = []
    for name, (count, digest) in expected.items():
        path = directory / name
        payload = path.read_bytes()
        header = f"blob {len(payload)}\0".encode()
        if hashlib.sha1(header + payload).hexdigest() != digest:
            raise RuntimeError(f"Frozen input hash mismatch: {path}")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"Tweet_ID", "Entity", "Tweet", "Sentiment"}.issubset(reader.fieldnames or []):
                raise RuntimeError(f"Missing columns: {path}")
            rows = list(reader)
        if len(rows) != count or {row["Sentiment"] for row in rows} != LABELS:
            raise RuntimeError(f"Unexpected row count or labels: {path}")
        cohorts.append(({r["Tweet_ID"] for r in rows}, {r["Tweet"] for r in rows}))
    if cohorts[0][0] & cohorts[1][0] or cohorts[0][1] & cohorts[1][1]:
        raise RuntimeError("Frozen training/test Tweet IDs or exact texts overlap.")
    print("Frozen input integrity and external separation: PASS", flush=True)


def check_packages():
    requirements = ROOT / "environment/requirements-reviewer-gpu.txt"
    for line in requirements.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, want = line.split("==", 1)
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"Missing dependency: {name}=={want}") from exc
        if actual.split("+", 1)[0] != want:
            raise RuntimeError(f"{name}: expected {want}, found {actual}")
        print(f"{name}=={actual}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persistent-root", required=True, type=Path,
                        help="Durable writable storage, not a temporary runtime disk")
    parser.add_argument("--model", choices=("all", "bert", "roberta"), default="all")
    parser.add_argument("--check-only", action="store_true", help="Preflight without training")
    parser.add_argument("--prune-completed-checkpoints", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", choices=(42,52,62,72,82))
    args = parser.parse_args()
    print("Source commit:", git("rev-parse", "HEAD"), flush=True)
    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked source changes detected. Use a clean checkout.")
    audit_split(ROOT / "data/group_disjoint")
    check_packages()
    import torch
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"CUDA GPU: {props.name}; VRAM: {props.total_memory / 2**30:.1f} GiB")
    elif torch.backends.mps.is_available():
        print("Apple MPS available; hardware differences must be reported.")
    else:
        raise RuntimeError("No compatible GPU detected; no training was started.")
    output = args.persistent_root.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    if output == Path("/tmp") or Path("/tmp") in output.parents or (
        Path("/content") in output.parents and Path("/content/drive") not in output.parents
    ):
        raise RuntimeError("Temporary output path rejected. Select durable storage.")
    # Check actual write access without leaving an extra artifact.
    import tempfile
    with tempfile.NamedTemporaryFile(dir=output):
        pass
    free = shutil.disk_usage(output).free / 2**30
    print(f"Output root: {output}; free disk: {free:.1f} GiB", flush=True)
    if free < 15:
        print("WARNING: Less than 15 GiB free; checkpoints may exhaust storage.", flush=True)
    if args.check_only:
        print("Preflight passed; no training was started.", flush=True)
        return
    command = [sys.executable, "-u", str(ROOT / "src/robustness/run_reviewer_gpu.py"),
               "--persistent-root", str(output), "--model", args.model]
    if args.seeds:
        command.extend(["--seeds", *map(str, args.seeds)])
    if args.prune_completed_checkpoints:
        command.append("--prune-completed-checkpoints")
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
