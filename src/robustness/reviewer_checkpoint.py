"""Opt-in resumable Trainer checkpoints; training/evaluation cadence stays unchanged."""
import hashlib
import json
import os
from pathlib import Path
from transformers import TrainerCallback
import torch
import transformers

def checkpoint_root(default):
    root = os.environ.get("REVIEWER_CHECKPOINT_ROOT")
    return str(Path(root) / Path(default).name) if root else default

class PeriodicCheckpoint(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        interval = int(os.environ.get("REVIEWER_CHECKPOINT_STEPS", "500"))
        if interval > 0 and state.global_step > 0 and state.global_step % interval == 0:
            control.should_save = True
        return control

def complete_checkpoint(path):
    return (path.is_dir() and (path / "trainer_state.json").is_file()
            and (path / "optimizer.pt").is_file()
            and (path / "scheduler.pt").is_file()
            and (path / "rng_state.pth").is_file()
            and ((path / "model.safetensors").is_file() or (path / "pytorch_model.bin").is_file()))

def prepare_resume(trainer, directory, source, data_paths, identity):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    metadata = dict(identity=identity, torch=str(torch.__version__),
                    transformers=transformers.__version__,
                    source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                    data_sha256={str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in data_paths})
    manifest = path / "resume_manifest.json"
    existing = list(path.glob("checkpoint-*"))
    if manifest.exists():
        if json.loads(manifest.read_text()) != metadata:
            raise RuntimeError(f"Checkpoint provenance mismatch: {path}; use a fresh checkpoint root.")
    elif existing:
        raise RuntimeError(f"Existing checkpoints have no resume manifest: {path}.")
    else:
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(metadata, indent=2))
        tmp.replace(manifest)
    if not existing:
        return None
    if os.environ.get("REVIEWER_RESUME") != "1":
        raise RuntimeError(f"Checkpoints already exist in {path}; set REVIEWER_RESUME=1 or use a fresh root.")
    for candidate in sorted(existing, key=lambda x: int(x.name.split("-")[-1]), reverse=True):
        if not complete_checkpoint(candidate):
            continue
        try:
            state = json.loads((candidate / "trainer_state.json").read_text())
        except (OSError, ValueError):
            continue
        best = state.get("best_model_checkpoint")
        if best and not (Path(best) / "model.safetensors").is_file() and not (Path(best) / "pytorch_model.bin").is_file():
            continue
        print("Resuming full Trainer state from", candidate, flush=True)
        return str(candidate)
    raise RuntimeError(f"No complete resumable checkpoint in {path}; inspect or use a fresh root.")
