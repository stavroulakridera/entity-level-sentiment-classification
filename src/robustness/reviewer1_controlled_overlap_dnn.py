"""Controlled overlap-removal experiment for the primary DNN.

This is a Reviewer 1 robustness extension. It uses the same fixed 1,000-row
evaluation cohort as the primary benchmark and compares:
  1) full cleaned training,
  2) Tweet-ID overlap purged training,
  3) five class-count-matched random-removal controls.

To isolate the training-corpus manipulation, the neural training seed and
internal split seed are fixed at 42 in every condition.

Run from repository root:
    python src/robustness/reviewer1_controlled_overlap_dnn.py
"""
from pathlib import Path
import gc
import random
import time

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score, matthews_corrcoef
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "reviewer1" / "controlled_overlap_dnn"
OUT.mkdir(parents=True, exist_ok=True)

MODEL_SEED = 42
SPLIT_SEED = 42
CONTROL_SEEDS = (42, 52, 62, 72, 82)
MAX_FEATURES = 10000
BATCH_SIZE = 128
EPOCHS = 15
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 20261214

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
    # Every genuinely overlap-related row remains in the matched control.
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

def build_model():
    model = Sequential([
        Input(shape=(MAX_FEATURES,)),
        Dense(256, activation="relu"),
        Dropout(0.5),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

def evaluate_condition(condition, removal_seed, frame):
    print("\n" + "=" * 78)
    print(f"DNN CONTROLLED OVERLAP: {condition} / removal seed {removal_seed}")
    print("=" * 78)

    y_all = label_encoder.transform(frame["Sentiment"].astype(str))
    idx = np.arange(len(frame))
    train_idx, dev_idx = train_test_split(
        idx,
        test_size=0.10,
        random_state=SPLIT_SEED,
        stratify=y_all,
    )

    fit_text = frame.iloc[train_idx]["Entity_Tweet"].astype(str)
    dev_text = frame.iloc[dev_idx]["Entity_Tweet"].astype(str)
    eval_text = test["Entity_Tweet"].astype(str)

    tfidf = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 1),
        min_df=2,
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_fit = tfidf.fit_transform(fit_text).toarray().astype(np.float32)
    X_dev = tfidf.transform(dev_text).toarray().astype(np.float32)
    X_eval = tfidf.transform(eval_text).toarray().astype(np.float32)

    y_fit = y_all[train_idx]
    y_dev = y_all[dev_idx]

    tf.keras.backend.clear_session()
    gc.collect()
    random.seed(MODEL_SEED)
    np.random.seed(MODEL_SEED)
    tf.random.set_seed(MODEL_SEED)

    model = build_model()
    early = EarlyStopping(
        monitor="val_loss", patience=2, restore_best_weights=True
    )

    start = time.perf_counter()
    history = model.fit(
        X_fit, y_fit,
        validation_data=(X_dev, y_dev),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early],
        verbose=1,
    )
    train_seconds = time.perf_counter() - start

    probabilities = model.predict(X_eval, batch_size=BATCH_SIZE, verbose=0)
    pred_idx = np.argmax(probabilities, axis=1)
    predictions = label_encoder.inverse_transform(pred_idx)

    row = {
        "model": "DNN",
        "condition": condition,
        "removal_seed": removal_seed,
        "model_seed": MODEL_SEED,
        "train_n": len(frame),
        "internal_fit_n": len(train_idx),
        "internal_dev_n": len(dev_idx),
        "test_n": len(test),
        "shared_train_eval_tweet_ids": len(set(frame["Tweet_ID"]) & set(test["Tweet_ID"])),
        "accuracy": accuracy_score(true_labels, predictions),
        "macro_f1": f1_score(true_labels, predictions, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(true_labels, predictions),
        "mcc": matthews_corrcoef(true_labels, predictions),
        "epochs_run": len(history.history["loss"]),
        "training_seconds": train_seconds,
    }

    pred = pd.DataFrame({
        "condition": condition,
        "removal_seed": removal_seed,
        "model_seed": MODEL_SEED,
        "test_row": np.arange(len(test)),
        "tweet_id": test["Tweet_ID"].to_numpy(),
        "true": true_labels,
        "prediction": predictions,
    })

    print(pd.DataFrame([row]).to_string(index=False))

    del model, probabilities, X_fit, X_dev, X_eval, tfidf
    tf.keras.backend.clear_session()
    gc.collect()
    return row, pred

rows, prediction_frames = [], []
for condition, removal_seed, frame in conditions:
    row, pred = evaluate_condition(condition, removal_seed, frame)
    rows.append(row)
    prediction_frames.append(pred)

metrics = pd.DataFrame(rows)
predictions = pd.concat(prediction_frames, ignore_index=True)
metrics.to_csv(OUT / "metrics.csv", index=False)
predictions.to_csv(OUT / "predictions.csv", index=False)

summary = (
    metrics.groupby("condition")[["accuracy", "macro_f1", "balanced_accuracy", "mcc"]]
    .agg(["mean", "std", "count"])
)
summary.to_csv(OUT / "summary.csv")

# Paired bootstrap: mean of five matched-control Macro-F1 values minus purged.
labels = list(label_encoder.classes_)
label_to_int = {x: i for i, x in enumerate(labels)}
y = np.array([label_to_int[x] for x in true_labels], dtype=int)

def pred_array(condition, seed):
    z = predictions[
        (predictions["condition"] == condition)
        & (predictions["removal_seed"] == seed)
    ].sort_values("test_row")
    if len(z) != len(test):
        raise RuntimeError(f"Missing prediction rows for {condition}/{seed}")
    return np.array([label_to_int[x] for x in z["prediction"]], dtype=int)

purged_pred = pred_array("purged", 42)
control_preds = [
    pred_array("matched_random_removal", seed) for seed in CONTROL_SEEDS
]

def macro_f1_int(y_true, y_pred):
    return f1_score(
        y_true, y_pred, labels=np.arange(len(labels)),
        average="macro", zero_division=0
    )

observed = (
    np.mean([macro_f1_int(y, p) for p in control_preds])
    - macro_f1_int(y, purged_pred)
)

rng = np.random.default_rng(BOOTSTRAP_SEED)
boot = np.empty(BOOTSTRAP_N, dtype=float)
for i in range(BOOTSTRAP_N):
    ix = rng.integers(0, len(y), size=len(y))
    boot[i] = (
        np.mean([macro_f1_int(y[ix], p[ix]) for p in control_preds])
        - macro_f1_int(y[ix], purged_pred[ix])
    )

bootstrap = pd.DataFrame([{
    "model": "DNN",
    "contrast": "matched_control_mean_minus_purged",
    "delta_macro_f1": observed,
    "ci_low": float(np.quantile(boot, 0.025)),
    "ci_high": float(np.quantile(boot, 0.975)),
    "bootstrap_n": BOOTSTRAP_N,
    "bootstrap_seed": BOOTSTRAP_SEED,
    "model_seed": MODEL_SEED,
}])
bootstrap.to_csv(OUT / "paired_bootstrap.csv", index=False)

print("\nFINAL CONTROLLED DNN SUMMARY")
print(metrics[[
    "condition", "removal_seed", "macro_f1",
    "accuracy", "balanced_accuracy", "mcc"
]].to_string(index=False))
print("\nPAIRED BOOTSTRAP")
print(bootstrap.to_string(index=False))
print("\nOutputs:", OUT)
