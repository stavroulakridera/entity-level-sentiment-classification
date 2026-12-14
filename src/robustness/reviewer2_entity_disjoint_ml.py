"""Reviewer 2 entity-disjoint evaluation for conventional ML.

Five entity-disjoint folds are created from the cleaned training corpus with
StratifiedGroupKFold, grouping by Entity. Exact tweet texts are unique in this
corpus, so the resulting folds are also free of exact text overlap.

Each conventional classifier is evaluated with Tweet-only and Entity+Tweet
inputs using the manuscript hyperparameters. An entity-only LR and a majority
baseline are included as reference points.

Run from repository root:
    python src/robustness/reviewer2_entity_disjoint_ml.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score, matthews_corrcoef
)
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "reviewer2" / "entity_disjoint_ml"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "data/processed/clean_train.csv")
required = {"Tweet_ID", "Entity", "Sentiment", "Tweet"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")
if df["Tweet"].duplicated().any():
    raise RuntimeError("Expected globally unique exact tweet texts in clean_train.csv")

df["Entity_Tweet"] = (
    df["Entity"].astype(str).str.strip()
    + " [SEP] "
    + df["Tweet"].astype(str).str.strip()
)

MODELS = {
    "MNB": lambda: MultinomialNB(),
    "LR": lambda: LogisticRegression(
        solver="lbfgs", max_iter=1000, random_state=42
    ),
    "Linear SVM": lambda: LinearSVC(
        C=1.0, random_state=42, max_iter=5000
    ),
    "SGD": lambda: SGDClassifier(
        loss="modified_huber", max_iter=1000, tol=1e-3, random_state=42
    ),
    "RF": lambda: RandomForestClassifier(
        n_estimators=100, max_depth=30, random_state=42, n_jobs=-1
    ),
}
INPUTS = {
    "Tweet-only": "Tweet",
    "Entity+Tweet": "Entity_Tweet",
}
LABELS = sorted(df["Sentiment"].unique())

def score(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }

splitter = StratifiedGroupKFold(
    n_splits=5, shuffle=True, random_state=42
)

rows = []
assignments = []

for fold, (train_idx, test_idx) in enumerate(
    splitter.split(df, y=df["Sentiment"], groups=df["Entity"]), start=1
):
    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    train_entities = set(train["Entity"].astype(str))
    test_entities = set(test["Entity"].astype(str))
    shared_entities = train_entities & test_entities
    exact_overlap = set(train["Tweet"].astype(str)) & set(test["Tweet"].astype(str))
    if shared_entities:
        raise RuntimeError(f"Entity overlap in fold {fold}: {shared_entities}")
    if exact_overlap:
        raise RuntimeError(f"Exact text overlap in fold {fold}: {len(exact_overlap)}")

    assignments.append(pd.DataFrame({
        "fold": fold,
        "row_index": test.index.to_numpy(),
        "Tweet_ID": test["Tweet_ID"].to_numpy(),
        "Entity": test["Entity"].to_numpy(),
        "Sentiment": test["Sentiment"].to_numpy(),
    }))

    print("\n" + "=" * 78)
    print(
        f"FOLD {fold}: {len(train)} train / {len(test)} test; "
        f"{len(train_entities)} train entities / {len(test_entities)} test entities"
    )
    print("Test entities:", sorted(test_entities))
    print("=" * 78)

    for input_name, column in INPUTS.items():
        vec = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 1),
            min_df=2,
            sublinear_tf=True,
            dtype=np.float32,
        )
        X_train = vec.fit_transform(train[column].astype(str))
        X_test = vec.transform(test[column].astype(str))

        for model_name, factory in MODELS.items():
            model = factory()
            model.fit(X_train, train["Sentiment"])
            pred = model.predict(X_test)
            row = {
                "fold": fold,
                "model": model_name,
                "input": input_name,
                "train_n": len(train),
                "test_n": len(test),
                "train_entities": len(train_entities),
                "test_entities": len(test_entities),
                "shared_entities": len(shared_entities),
                "exact_text_overlap": len(exact_overlap),
                **score(test["Sentiment"], pred),
            }
            rows.append(row)
            print(
                f"{model_name:10s} {input_name:12s} "
                f"Macro-F1={row['macro_f1']:.4f}"
            )

    # Entity-only reference; unseen test entities are all handled as unknown.
    enc = OneHotEncoder(handle_unknown="ignore")
    X_train_entity = enc.fit_transform(train[["Entity"]])
    X_test_entity = enc.transform(test[["Entity"]])
    entity_lr = LogisticRegression(
        solver="lbfgs", C=1.0, max_iter=1000, random_state=42
    )
    entity_lr.fit(X_train_entity, train["Sentiment"])
    pred = entity_lr.predict(X_test_entity)
    rows.append({
        "fold": fold,
        "model": "Entity-only LR",
        "input": "Entity-only",
        "train_n": len(train),
        "test_n": len(test),
        "train_entities": len(train_entities),
        "test_entities": len(test_entities),
        "shared_entities": 0,
        "exact_text_overlap": 0,
        **score(test["Sentiment"], pred),
    })

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train_entity, train["Sentiment"])
    pred = dummy.predict(X_test_entity)
    rows.append({
        "fold": fold,
        "model": "Majority baseline",
        "input": "Reference",
        "train_n": len(train),
        "test_n": len(test),
        "train_entities": len(train_entities),
        "test_entities": len(test_entities),
        "shared_entities": 0,
        "exact_text_overlap": 0,
        **score(test["Sentiment"], pred),
    })

metrics = pd.DataFrame(rows)
metrics.to_csv(OUT / "fold_metrics.csv", index=False)
pd.concat(assignments, ignore_index=True).to_csv(
    OUT / "fold_assignments.csv", index=False
)

summary = (
    metrics.groupby(["model", "input"])[
        ["accuracy", "macro_f1", "balanced_accuracy", "mcc"]
    ]
    .agg(["mean", "std", "min", "max"])
)
summary.to_csv(OUT / "summary.csv")

# Paired entity-conditioning deltas across the same five entity folds.
paired_rows = []
for model_name in MODELS:
    a = metrics[
        (metrics["model"] == model_name) & (metrics["input"] == "Tweet-only")
    ].sort_values("fold")
    b = metrics[
        (metrics["model"] == model_name) & (metrics["input"] == "Entity+Tweet")
    ].sort_values("fold")
    if len(a) != 5 or len(b) != 5:
        raise RuntimeError("Missing paired fold results")
    delta = b["macro_f1"].to_numpy() - a["macro_f1"].to_numpy()
    try:
        stat, p = wilcoxon(delta, alternative="two-sided", method="auto")
    except ValueError:
        stat, p = np.nan, np.nan
    paired_rows.append({
        "model": model_name,
        "mean_delta_macro_f1": float(delta.mean()),
        "std_delta_macro_f1": float(delta.std(ddof=1)),
        "min_delta": float(delta.min()),
        "max_delta": float(delta.max()),
        "wilcoxon_stat": stat,
        "wilcoxon_p": p,
        "folds": 5,
    })

paired = pd.DataFrame(paired_rows)
paired.to_csv(OUT / "entity_conditioning_paired_folds.csv", index=False)

print("\nENTITY-DISJOINT SUMMARY")
print(
    metrics.groupby(["model", "input"])["macro_f1"]
    .agg(["mean", "std", "min", "max"])
    .round(4)
    .to_string()
)
print("\nENTITY-CONDITIONING PAIRED FOLD DELTAS")
print(paired.round(6).to_string(index=False))
print("\nOutputs:", OUT)
