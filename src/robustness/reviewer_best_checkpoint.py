"""Fail-closed restoration of the dev-selected Transformer checkpoint.

The pinned Transformers 5.17 BERT run reported LayerNorm gamma/beta versus
weight/bias mismatches when restoring the best checkpoint. Never evaluate
on the external test set after a partial restoration.
"""
from pathlib import Path
import math
import os
import json
import shutil
import hashlib


def normalize_checkpoint_keys(state, expected):
    """Allow only the observed LayerNorm naming aliases; reject any mismatch."""
    normalized = {}
    for key, tensor in state.items():
        dest = key
        if key not in expected:
            for old, new in ((".LayerNorm.gamma", ".LayerNorm.weight"),
                             (".LayerNorm.beta", ".LayerNorm.bias")):
                if key.endswith(old) and key[:-len(old)] + new in expected:
                    dest = key[:-len(old)] + new
                    break
        if dest in normalized:
            raise RuntimeError(f"Duplicate checkpoint tensor: {dest}")
        normalized[dest] = tensor
    missing = set(expected) - set(normalized)
    unexpected = set(normalized) - set(expected)
    if missing or unexpected:
        raise RuntimeError(f"Non-exact checkpoint keys; missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    for key, tensor in normalized.items():
        if tensor.shape != expected[key].shape:
            raise RuntimeError(f"Checkpoint tensor shape mismatch: {key}")
    return normalized


def restore_exact(model, checkpoint):
    from safetensors.torch import load_file

    path = Path(checkpoint) / "model.safetensors"
    if not path.is_file():
        raise RuntimeError(f"Expected unsharded safetensors checkpoint: {path}")
    state = load_file(str(path), device="cpu")
    normalized = normalize_checkpoint_keys(state, model.state_dict())
    model.load_state_dict(normalized, strict=True)
    print(f"Strict checkpoint restoration: {path}; {len(normalized)} tensors; "
          f"{len(set(state) - set(normalized))} naming aliases", flush=True)


def restore_verified_best(trainer):
    checkpoint = trainer.state.best_model_checkpoint
    best = trainer.state.best_metric
    if not checkpoint or best is None or not math.isfinite(float(best)):
        raise RuntimeError("Trainer did not record a valid development-selected checkpoint")
    dev_scores = [float(entry["eval_macro_f1"]) for entry in trainer.state.log_history
                  if "eval_macro_f1" in entry]
    if not dev_scores or not math.isclose(max(dev_scores), float(best), abs_tol=1e-8, rel_tol=0):
        raise RuntimeError("Recorded best metric is not the highest logged development macro-F1")
    restore_exact(trainer.model, checkpoint)
    observed = float(trainer.evaluate()["eval_macro_f1"])
    if not math.isclose(observed, float(best), abs_tol=1e-6, rel_tol=0):
        raise RuntimeError(f"Restored checkpoint development macro-F1 mismatch: {observed} vs {best}")
    archive = os.environ.get("REVIEWER_VERIFIED_BEST_DIR")
    if archive:
        folder = Path(archive)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "verified_best.safetensors"
        temporary = target.with_suffix(".tmp")
        shutil.copy2(Path(checkpoint) / "model.safetensors", temporary)
        temporary.replace(target)
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        (folder / "verified_best.json").write_text(json.dumps({
            "checkpoint": Path(checkpoint).name, "dev_macro_f1": observed,
            "recorded_best_macro_f1": float(best), "sha256": digest}, indent=2) + "\n")
    print(f"VERIFIED_BEST_CHECKPOINT {checkpoint}: development macro-F1={observed:.10f}", flush=True)
