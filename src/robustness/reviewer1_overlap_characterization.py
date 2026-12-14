"""Reviewer 1 overlap characterization.

Creates a similarity-bin breakdown and representative shared-Tweet-ID
training/evaluation pairs without modifying any input data.

Run from repository root:
    python src/robustness/reviewer1_overlap_characterization.py
"""
from pathlib import Path
from difflib import SequenceMatcher
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "reviewer1"
OUT.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(ROOT / "data/processed/entity_tweet_train.csv")
test = pd.read_csv(ROOT / "data/processed/entity_tweet_validation.csv")

required = {"Tweet_ID", "Entity", "Sentiment", "Tweet"}
for name, frame in (("train", train), ("test", test)):
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{name} missing columns: {sorted(missing)}")

shared_ids = set(train["Tweet_ID"]) & set(test["Tweet_ID"])
if not shared_ids:
    raise RuntimeError("No shared Tweet_IDs found")

tr = train[train["Tweet_ID"].isin(shared_ids)].copy()
te = test[test["Tweet_ID"].isin(shared_ids)].copy()

pairs = tr.merge(
    te,
    on="Tweet_ID",
    suffixes=("_train", "_eval"),
    how="inner",
    validate="many_to_many",
)

def normalize(text):
    return str(text).strip().lower()

def similarity(a, b):
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()

pairs["similarity"] = [
    similarity(a, b)
    for a, b in zip(pairs["Tweet_train"], pairs["Tweet_eval"])
]
pairs["same_entity"] = (
    pairs["Entity_train"].astype(str) == pairs["Entity_eval"].astype(str)
)
pairs["same_label"] = (
    pairs["Sentiment_train"].astype(str) == pairs["Sentiment_eval"].astype(str)
)
pairs["exact_text"] = (
    pairs["Tweet_train"].astype(str).str.strip()
    == pairs["Tweet_eval"].astype(str).str.strip()
)

bins = [-np.inf, 0.50, 0.70, 0.80, 0.90, np.inf]
labels = ["<0.50", "0.50-<0.70", "0.70-<0.80", "0.80-<0.90", ">=0.90"]
pairs["similarity_bin"] = pd.cut(
    pairs["similarity"], bins=bins, labels=labels, right=False
)

summary = (
    pairs["similarity_bin"]
    .value_counts(sort=False)
    .rename("pairs")
    .to_frame()
)
summary["percent"] = 100 * summary["pairs"] / len(pairs)
summary = summary.reset_index()

overview = pd.DataFrame([{
    "train_rows": len(train),
    "evaluation_rows": len(test),
    "shared_tweet_ids": len(shared_ids),
    "evaluation_shared_id_rate_percent": 100 * test["Tweet_ID"].isin(shared_ids).mean(),
    "pair_count": len(pairs),
    "mean_similarity": pairs["similarity"].mean(),
    "median_similarity": pairs["similarity"].median(),
    "similarity_ge_0_70_percent": 100 * (pairs["similarity"] >= 0.70).mean(),
    "similarity_ge_0_80_percent": 100 * (pairs["similarity"] >= 0.80).mean(),
    "similarity_ge_0_90_percent": 100 * (pairs["similarity"] >= 0.90).mean(),
    "same_entity_percent": 100 * pairs["same_entity"].mean(),
    "same_label_percent": 100 * pairs["same_label"].mean(),
    "exact_text_pairs": int(pairs["exact_text"].sum()),
}])

# Deterministic representative examples: select pairs nearest to the median
# similarity within each bin. These are inspection aids, not a new metric.
examples = []
for label in labels:
    block = pairs[pairs["similarity_bin"].astype(str) == label].copy()
    if block.empty:
        continue
    target = block["similarity"].median()
    block["distance_to_bin_median"] = (block["similarity"] - target).abs()
    chosen = block.sort_values(
        ["distance_to_bin_median", "Tweet_ID"]
    ).head(3)
    examples.append(chosen)

examples = pd.concat(examples, ignore_index=True) if examples else pairs.head(0)

keep = [
    "Tweet_ID",
    "Entity_train", "Entity_eval",
    "Sentiment_train", "Sentiment_eval",
    "Tweet_train", "Tweet_eval",
    "similarity", "similarity_bin",
    "same_entity", "same_label", "exact_text",
]
examples = examples[keep]

overview.to_csv(OUT / "overlap_overview.csv", index=False)
summary.to_csv(OUT / "overlap_similarity_bins.csv", index=False)
examples.to_csv(OUT / "overlap_representative_examples.csv", index=False)

print("\nOVERLAP OVERVIEW")
print(overview.to_string(index=False))
print("\nSIMILARITY BINS")
print(summary.to_string(index=False))
print("\nRepresentative examples saved locally:")
print(OUT / "overlap_representative_examples.csv")
print("\nNo causal category (e.g. retweet/near-duplicate) is inferred automatically;")
print("the examples are intended for manual interpretation in the revision.")
