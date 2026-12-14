"""Reviewer 2 dataset-quality diagnostics and human annotation sample.

Outputs exact duplicate/conflict counts from the raw training data, entity
overlap diagnostics, and a deterministic 200-item stratified sample from the
frozen group-disjoint test set for independent human re-annotation.
"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "reviewer2" / "dataset_diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

cols = ["Tweet_ID", "Entity", "Sentiment", "Tweet"]
raw = pd.read_csv(ROOT / "data/raw/twitter_training.csv", names=cols)
raw = raw.dropna(subset=["Tweet"]).copy()
raw["Tweet"] = raw["Tweet"].astype(str).str.strip()
raw = raw[raw["Tweet"] != ""].copy()

# Exact-text duplicate structure before the current keep-first deduplication.
g = raw.groupby("Tweet", sort=False, dropna=False)
group_summary = g.agg(
    rows=("Tweet", "size"),
    unique_entities=("Entity", "nunique"),
    unique_labels=("Sentiment", "nunique"),
    unique_entity_label_pairs=("Entity", lambda s: 0),
).reset_index()

# Compute unique (Entity, Sentiment) pairs per text explicitly.
pairs = (
    raw[["Tweet", "Entity", "Sentiment"]]
    .drop_duplicates()
    .groupby("Tweet")
    .size()
    .rename("unique_entity_label_pairs")
)
group_summary = group_summary.drop(columns=["unique_entity_label_pairs"]).merge(
    pairs, on="Tweet", how="left"
)

duplicates = group_summary[group_summary["rows"] > 1].copy()
label_conflicts = duplicates[duplicates["unique_labels"] > 1].copy()
entity_conflicts = duplicates[duplicates["unique_entities"] > 1].copy()
entity_label_conflicts = duplicates[
    duplicates["unique_entity_label_pairs"] > 1
].copy()

# Rows discarded by keep='first' overall and within conflict groups.
duplicate_rows_removed = int((duplicates["rows"] - 1).sum())
label_conflict_rows_removed = int((label_conflicts["rows"] - 1).sum())
entity_label_conflict_rows_removed = int(
    (entity_label_conflicts["rows"] - 1).sum()
)

# Export all conflicting annotations for transparent inspection.
conflict_texts = set(entity_label_conflicts["Tweet"])
conflict_rows = raw[raw["Tweet"].isin(conflict_texts)].copy()
conflict_rows = conflict_rows.sort_values(["Tweet", "Tweet_ID", "Entity", "Sentiment"])
conflict_rows.to_csv(OUT / "conflicting_duplicate_annotations.csv", index=False)

# Frozen group-disjoint entity overlap.
gtrain = pd.read_csv(ROOT / "data/group_disjoint/group_train.csv")
gtest = pd.read_csv(ROOT / "data/group_disjoint/group_test.csv")
train_entities = set(gtrain["Entity"].astype(str))
test_entities = set(gtest["Entity"].astype(str))

# Primary cleaned train/test entity overlap.
ctrain = pd.read_csv(ROOT / "data/processed/clean_train.csv")
ctest = pd.read_csv(ROOT / "data/processed/clean_validation.csv")
primary_train_entities = set(ctrain["Entity"].astype(str))
primary_test_entities = set(ctest["Entity"].astype(str))

summary = pd.DataFrame([{
    "raw_nonempty_training_rows": len(raw),
    "unique_exact_tweet_texts": raw["Tweet"].nunique(),
    "duplicate_text_groups": len(duplicates),
    "duplicate_rows_removed_by_keep_first": duplicate_rows_removed,
    "duplicate_text_groups_with_label_conflict": len(label_conflicts),
    "rows_removed_within_label_conflict_groups": label_conflict_rows_removed,
    "duplicate_text_groups_with_entity_conflict": len(entity_conflicts),
    "duplicate_text_groups_with_entity_or_label_pair_conflict": len(entity_label_conflicts),
    "rows_removed_within_entity_or_label_pair_conflict_groups": entity_label_conflict_rows_removed,
    "primary_train_entities": len(primary_train_entities),
    "primary_eval_entities": len(primary_test_entities),
    "primary_shared_entities": len(primary_train_entities & primary_test_entities),
    "group_train_entities": len(train_entities),
    "group_test_entities": len(test_entities),
    "group_shared_entities": len(train_entities & test_entities),
}])
summary.to_csv(OUT / "dataset_quality_summary.csv", index=False)

# Deterministic 200-item human re-annotation sheet: 50 per class from frozen
# group-disjoint test set. Original labels are hidden in a separate key so
# annotators can label blindly.
labels = ["Negative", "Neutral", "Positive", "Irrelevant"]
parts = []
for i, label in enumerate(labels):
    block = gtest[gtest["Sentiment"] == label].sample(
        n=50, random_state=20261214 + i
    )
    parts.append(block)
sample = pd.concat(parts, ignore_index=True).sample(
    frac=1.0, random_state=20261214
).reset_index(drop=True)
sample.insert(0, "Item_ID", np.arange(1, len(sample) + 1))

key = sample[["Item_ID", "Tweet_ID", "Entity", "Sentiment"]].copy()
key = key.rename(columns={"Sentiment": "Original_Label"})
key.to_csv(OUT / "human_reannotation_key.csv", index=False)

sheet = sample[["Item_ID", "Tweet_ID", "Entity", "Tweet"]].copy()
sheet["Annotator_1_Label"] = ""
sheet["Annotator_2_Label"] = ""
sheet["Adjudicated_Label"] = ""
sheet["Notes"] = ""
sheet.to_csv(OUT / "human_reannotation_200.csv", index=False)

print("\nDATASET QUALITY SUMMARY")
print(summary.to_string(index=False))
print("\nHuman re-annotation sample class counts (hidden key):")
print(key["Original_Label"].value_counts().to_string())
print("\nOutputs:", OUT)
