"""Controlled overlap-removal experiment for BERT-base and RoBERTa-base.

Reviewer 1 robustness extension. The original 1,000-row evaluation cohort is
held fixed. For each selected Transformer we compare:
  1) full cleaned training,
  2) Tweet-ID overlap purged training,
  3) five class-count-matched random-removal controls.

The model/training seed and internal split seed are fixed at 42 so that the
controlled contrast focuses on the training-corpus manipulation.

Examples:
    python src/robustness/reviewer1_controlled_overlap_transformers.py --model bert
    python src/robustness/reviewer1_controlled_overlap_transformers.py --model roberta
    python src/robustness/reviewer1_controlled_overlap_transformers.py --model all
"""
from pathlib import Path
import argparse
import os
import json
import shutil
from reviewer_checkpoint import checkpoint_root, PeriodicCheckpoint, prepare_resume
from reviewer_best_checkpoint import restore_exact, restore_verified_best
import gc
import random
import time

import numpy as np
import pandas as pd
import torch

from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score, matthews_corrcoef
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

ROOT = Path(__file__).resolve().parents[2]
BASE_OUT = Path(os.environ.get("REVIEWER_CONTROLLED_OUTPUT", str(ROOT / "results" / "reviewer1"))).resolve()
BASE_OUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "bert": ("bert-base-uncased", "BERT-base"),
    "roberta": ("roberta-base", "RoBERTa-base"),
}
MODEL_SEED = 42
SPLIT_SEED = 42
CONTROL_SEEDS = (42, 52, 62, 72, 82)
MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 20261214

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=("bert", "roberta", "all"), default="all")
args = parser.parse_args()
selected = tuple(MODELS) if args.model == "all" else (args.model,)

train = pd.read_csv(ROOT / "data/processed/entity_tweet_train.csv")
test = pd.read_csv(ROOT / "data/processed/entity_tweet_validation.csv")

required = {"Tweet_ID", "Entity", "Sentiment", "Tweet", "Entity_Tweet"}
for name, frame in (("train", train), ("test", test)):
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{name} missing columns: {sorted(missing)}")

assert len(train) == 68625
assert len(test) == 1000
assert test["Tweet_ID"].is_unique
assert train["Tweet"].is_unique
assert not set(train["Tweet"].astype(str)) & set(test["Tweet"].astype(str))

shared_mask = train["Tweet_ID"].isin(test["Tweet_ID"])
removed = train.loc[shared_mask].copy()
purged = train.loc[~shared_mask].copy()
assert len(removed) == 5070
assert removed["Tweet_ID"].nunique() == 985
assert len(purged) == 63555
assert not set(purged["Tweet_ID"]) & set(test["Tweet_ID"])

label_encoder = LabelEncoder()
label_encoder.fit(train["Sentiment"].astype(str))
num_classes = len(label_encoder.classes_)
true_labels = test["Sentiment"].astype(str).to_numpy()
test_encoded = label_encoder.transform(true_labels)

def make_control(seed):
    rng = np.random.default_rng(seed)
    drop = []
    removed_counts = removed["Sentiment"].value_counts().sort_index()
    for label, n in removed_counts.items():
        pool = purged.index[purged["Sentiment"] == label].to_numpy()
        drop.extend(rng.choice(pool, size=int(n), replace=False))
    control = train.drop(index=drop).copy()
    assert len(control) == len(purged)
    assert control["Sentiment"].value_counts().sort_index().equals(
        purged["Sentiment"].value_counts().sort_index()
    )
    assert int(control["Tweet_ID"].isin(test["Tweet_ID"]).sum()) == len(removed)
    return control

conditions = [
    ("full", 42, train),
    ("purged", 42, purged),
]
conditions += [
    ("matched_random_removal", seed, make_control(seed))
    for seed in CONTROL_SEEDS
]

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    pred = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, pred),
        "macro_f1": f1_score(labels, pred, average="macro", zero_division=0),
    }

def make_dataset(frame, labels, tokenizer):
    ds = Dataset.from_dict({
        "text": frame["Entity_Tweet"].astype(str).tolist(),
        "label": labels.tolist(),
    })
    ds = ds.map(
        lambda batch: tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        ),
        batched=True,
    )
    ds = ds.remove_columns(["text"])
    ds.set_format("torch")
    return ds

def clear_memory():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def run_one(model_key, model_name, display_name, condition, removal_seed, frame):
    out = BASE_OUT / f"controlled_overlap_{model_key}"
    checkpoints = Path(checkpoint_root(str(out))) / "checkpoints" / f"{condition}_{removal_seed}"
    out.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 78)
    print(f"{display_name}: {condition} / removal seed {removal_seed}")
    print("=" * 78)

    y_all = label_encoder.transform(frame["Sentiment"].astype(str))
    idx = np.arange(len(frame))
    fit_idx, dev_idx = train_test_split(
        idx,
        test_size=0.10,
        random_state=SPLIT_SEED,
        stratify=y_all,
    )

    fit_df = frame.iloc[fit_idx].reset_index(drop=True)
    dev_df = frame.iloc[dev_idx].reset_index(drop=True)
    y_fit = y_all[fit_idx]
    y_dev = y_all[dev_idx]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    fit_ds = make_dataset(fit_df, y_fit, tokenizer)
    dev_ds = make_dataset(dev_df, y_dev, tokenizer)
    test_ds = make_dataset(test.reset_index(drop=True), test_encoded, tokenizer)

    random.seed(MODEL_SEED)
    np.random.seed(MODEL_SEED)
    torch.manual_seed(MODEL_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(MODEL_SEED)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_classes
    )

    training_args = TrainingArguments(
        output_dir=str(checkpoints),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=3,
        seed=MODEL_SEED,
        data_seed=MODEL_SEED,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=fit_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[PeriodicCheckpoint()],
    )

    start = time.perf_counter()
    resume = prepare_resume(trainer, checkpoints, __file__,
        [ROOT / 'data/processed/entity_tweet_train.csv', ROOT / 'data/processed/entity_tweet_validation.csv'],
        dict(model=model_name, condition=condition, removal_seed=removal_seed, seed=MODEL_SEED, split_seed=SPLIT_SEED, epochs=EPOCHS, batch=BATCH_SIZE, max_length=MAX_LENGTH, lr=LEARNING_RATE, protocol='legacy_concat'))
    if resume:
        restore_exact(trainer.model, resume)
    trainer.train(resume_from_checkpoint=resume)
    # Require exact dev-selected restoration before the external test.
    # Retain hashes and a model per condition if archival is enabled.
    archive_root = os.environ.get("REVIEWER_CONTROLLED_VERIFIED_DIR")
    previous_archive = os.environ.pop("REVIEWER_VERIFIED_BEST_DIR", None)
    if archive_root:
        os.environ["REVIEWER_VERIFIED_BEST_DIR"] = str(
            Path(archive_root) / model_key / f"{condition}_{removal_seed}"
        )
    try:
        restore_verified_best(trainer)
    finally:
        os.environ.pop("REVIEWER_VERIFIED_BEST_DIR", None)
        if previous_archive is not None:
            os.environ["REVIEWER_VERIFIED_BEST_DIR"] = previous_archive
    training_seconds = time.perf_counter() - start

    output = trainer.predict(test_ds)
    pred_idx = np.argmax(output.predictions, axis=-1)
    predictions = label_encoder.inverse_transform(pred_idx)

    row = {
        "model": display_name,
        "verified_best_checkpoint": True,
        "condition": condition,
        "removal_seed": removal_seed,
        "model_seed": MODEL_SEED,
        "train_n": len(frame),
        "internal_fit_n": len(fit_df),
        "internal_dev_n": len(dev_df),
        "test_n": len(test),
        "shared_train_eval_tweet_ids": len(set(frame["Tweet_ID"]) & set(test["Tweet_ID"])),
        "accuracy": accuracy_score(true_labels, predictions),
        "macro_f1": f1_score(true_labels, predictions, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(true_labels, predictions),
        "mcc": matthews_corrcoef(true_labels, predictions),
        "training_seconds": training_seconds,
    }

    pred = pd.DataFrame({
        "model": display_name,
        "condition": condition,
        "removal_seed": removal_seed,
        "model_seed": MODEL_SEED,
        "test_row": np.arange(len(test)),
        "tweet_id": test["Tweet_ID"].to_numpy(),
        "true": true_labels,
        "prediction": predictions,
    })

    print(pd.DataFrame([row]).to_string(index=False))

    del trainer, model, output, fit_ds, dev_ds, test_ds, tokenizer
    clear_memory()
    return row, pred

def bootstrap_for_model(model_key, display_name, predictions):
    labels = list(label_encoder.classes_)
    label_to_int = {x: i for i, x in enumerate(labels)}
    y = np.array([label_to_int[x] for x in true_labels], dtype=int)

    def arr(condition, seed):
        z = predictions[
            (predictions["condition"] == condition)
            & (predictions["removal_seed"] == seed)
        ].sort_values("test_row")
        if len(z) != len(test):
            raise RuntimeError(f"Missing rows for {condition}/{seed}")
        return np.array([label_to_int[x] for x in z["prediction"]], dtype=int)

    purged_pred = arr("purged", 42)
    controls = [arr("matched_random_removal", s) for s in CONTROL_SEEDS]

    def mf1(a, b):
        return f1_score(
            a, b, labels=np.arange(len(labels)),
            average="macro", zero_division=0
        )

    observed = np.mean([mf1(y, p) for p in controls]) - mf1(y, purged_pred)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    values = np.empty(BOOTSTRAP_N, dtype=float)
    for i in range(BOOTSTRAP_N):
        ix = rng.integers(0, len(y), size=len(y))
        values[i] = (
            np.mean([mf1(y[ix], p[ix]) for p in controls])
            - mf1(y[ix], purged_pred[ix])
        )

    return pd.DataFrame([{
        "model": display_name,
        "contrast": "matched_control_mean_minus_purged",
        "delta_macro_f1": observed,
        "ci_low": float(np.quantile(values, 0.025)),
        "ci_high": float(np.quantile(values, 0.975)),
        "bootstrap_n": BOOTSTRAP_N,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "model_seed": MODEL_SEED,
    }])

for model_key in selected:
    model_name, display_name = MODELS[model_key]
    out = BASE_OUT / f"controlled_overlap_{model_key}"
    out.mkdir(parents=True, exist_ok=True)

    rows, preds = [], []
    for condition, removal_seed, frame in conditions:
        # Persist completed conditions separately; no partial condition enters the summary.
        unit = out / "completed" / f"{condition}_{removal_seed}"
        unit.mkdir(parents=True, exist_ok=True)
        record = unit / "result.json"
        predfile = unit / "predictions.csv"
        if record.exists() and predfile.exists() and os.environ.get("REVIEWER_RESUME") == "1":
            row = json.loads(record.read_text())
            pred = pd.read_csv(predfile)
            if (len(pred) != len(test) or not np.array_equal(pred["tweet_id"].to_numpy(), test["Tweet_ID"].to_numpy())
                    or not np.array_equal(pred["true"].astype(str).to_numpy(), true_labels)
                    or row["condition"] != condition or row["removal_seed"] != removal_seed
                    or row.get("verified_best_checkpoint") is not True):
                raise RuntimeError(f"Invalid cached condition {unit}")
        else:
            row, pred = run_one(model_key, model_name, display_name, condition, removal_seed, frame)
            pred.to_csv(predfile, index=False)
            temp = record.with_suffix(".tmp")
            temp.write_text(json.dumps(row, default=lambda x: x.item()))
            temp.replace(record)
        rows.append(row)
        preds.append(pred)
        if os.environ.get('REVIEWER_PRUNE_COMPLETED') == '1':
            own_checkpoint = Path(checkpoint_root(str(out))) / 'checkpoints' / f'{condition}_{removal_seed}'
            if own_checkpoint.is_dir():
                shutil.rmtree(own_checkpoint)

    metrics = pd.DataFrame(rows)
    predictions = pd.concat(preds, ignore_index=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    predictions.to_csv(out / "predictions.csv", index=False)

    summary = (
        metrics.groupby("condition")[
            ["accuracy", "macro_f1", "balanced_accuracy", "mcc"]
        ].agg(["mean", "std", "count"])
    )
    summary.to_csv(out / "summary.csv")

    bootstrap = bootstrap_for_model(model_key, display_name, predictions)
    bootstrap.to_csv(out / "paired_bootstrap.csv", index=False)

    print("\n" + display_name + " CONTROLLED-OVERLAP SUMMARY")
    print(metrics[[
        "condition", "removal_seed", "macro_f1",
        "accuracy", "balanced_accuracy", "mcc"
    ]].to_string(index=False))
    print("\nPAIRED BOOTSTRAP")
    print(bootstrap.to_string(index=False))
    print("\nOutputs:", out)

print("\nReviewer 1 controlled Transformer experiments complete.")
