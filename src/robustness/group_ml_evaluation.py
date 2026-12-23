"""Five-classifier group-disjoint evaluation and deduplication sensitivity.

Run from repository root. No data are changed; metrics and predictions are local.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (42, 52, 62, 72, 82)
LABELS = ["Irrelevant", "Negative", "Neutral", "Positive"]
COLS = ["Tweet_ID", "Entity", "Sentiment", "Tweet"]
MODELS = {
    "MNB": lambda s: MultinomialNB(),
    "LR": lambda s: LogisticRegression(solver="lbfgs", max_iter=1000, random_state=s),
    "Linear SVM": lambda s: LinearSVC(C=1., max_iter=5000, random_state=s),
    "SGD": lambda s: SGDClassifier(loss="modified_huber", max_iter=1000, tol=1e-3, random_state=s),
    "RF": lambda s: RandomForestClassifier(n_estimators=100, max_depth=30, random_state=s, n_jobs=4),
}
INPUTS = ("Tweet-only", "Entity+Tweet")


def text(df, representation):
    if representation == "Tweet-only":
        return df.Tweet.astype(str)
    return df.Entity.astype(str).str.strip() + " [SEP] " + df.Tweet.astype(str).str.strip()


def alternative_corpus(raw, test):
    raw = raw.dropna(subset=["Tweet"]).copy()
    raw["Tweet"] = raw.Tweet.astype(str).str.strip()
    raw = raw[raw.Tweet != ""]
    original = raw.drop_duplicates("Tweet", keep="first")
    alt = raw.drop_duplicates(["Tweet", "Entity"], keep="first")
    conflicts = raw.groupby(["Tweet", "Entity"]).Sentiment.nunique()
    conflicts = conflicts[conflicts > 1]
    diagnostic = {
        "pair_conflicts": len(conflicts),
        "distinct_texts": conflicts.index.get_level_values(0).nunique(),
    }
    return (original[~original.Tweet.isin(test.Tweet)].reset_index(drop=True),
            alt[~alt.Tweet.isin(test.Tweet)].reset_index(drop=True), diagnostic)


def check_group(a, b):
    if set(a.Tweet_ID) & set(b.Tweet_ID) or set(a.Tweet) & set(b.Tweet):
        raise ValueError("Group-disjoint train/test overlap")


def evaluate(a, b, protocol, partition, representation, repeat):
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 1),
                                 min_df=2, sublinear_tf=True, dtype=np.float32)
    X = vectorizer.fit_transform(text(a, representation))
    Y = vectorizer.transform(text(b, representation))
    for name, factory in MODELS.items():
        seeds = SEEDS if repeat and name not in ("MNB", "LR") else (42,)
        for seed in seeds:
            model = factory(seed)
            model.fit(X, a.Sentiment)
            pred = model.predict(Y)
            keys = dict(protocol=protocol, partition=partition, model=name,
                        input=representation, training_seed=seed)
            score = dict(**keys, n_train=len(a), n_test=len(b),
                         accuracy=accuracy_score(b.Sentiment, pred),
                         macro_f1=f1_score(b.Sentiment, pred, labels=LABELS, average="macro", zero_division=0),
                         balanced_accuracy=balanced_accuracy_score(b.Sentiment, pred),
                         mcc=matthews_corrcoef(b.Sentiment, pred))
            predictions = pd.DataFrame(dict(**keys, test_row=np.arange(len(b)),
                                           Tweet_ID=b.Tweet_ID, true=b.Sentiment, prediction=pred))
            print(protocol, partition, name, representation, seed, score["macro_f1"], flush=True)
            yield score, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = args.repo.resolve()
    out = args.out or root / "results/group_ml"
    out.mkdir(parents=True, exist_ok=True)
    paths = {k: root / "data" / v for k, v in {
        "train": "processed/clean_train.csv", "test": "processed/clean_validation.csv",
        "raw": "raw/twitter_training.csv", "group_train": "group_disjoint/group_train.csv",
        "group_test": "group_disjoint/group_test.csv"}.items()}
    train, test, gt, ge = [pd.read_csv(paths[k])[COLS] for k in ("train", "test", "group_train", "group_test")]
    assert (len(train), len(test), len(gt), len(ge)) == (68625, 1000, 61760, 6865)
    check_group(gt, ge)
    pd.testing.assert_frame_equal(train[train.Tweet_ID.isin(ge.Tweet_ID)].reset_index(drop=True), ge.reset_index(drop=True))
    pd.testing.assert_frame_equal(train[~train.Tweet_ID.isin(ge.Tweet_ID)].reset_index(drop=True), gt.reset_index(drop=True))
    raw = pd.read_csv(paths["raw"], names=COLS)
    original, alternative, diagnostics = alternative_corpus(raw, test)
    pd.testing.assert_frame_equal(original[COLS], train.reset_index(drop=True))
    alt_group = alternative[~alternative.Tweet_ID.isin(ge.Tweet_ID) & ~alternative.Tweet.isin(ge.Tweet)].reset_index(drop=True)
    check_group(alt_group, ge)
    assert (len(alternative), len(alt_group)) == (69603, 62593)
    diagnostics.update(alternative_clean_train=len(alternative), alternative_group_train=len(alt_group), original_clean_train=len(train))
    pd.DataFrame([diagnostics]).to_csv(out / "dedup_diagnostics.csv", index=False)
    folds = {42: (gt, ge)}
    for seed in SEEDS[1:]:
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=.1, random_state=seed).split(train, groups=train.Tweet_ID))
        folds[seed] = (train.iloc[a], train.iloc[b])
    records, predictions = [], []

    def run(a, b, protocol, partition, rep, repeat=False):
        for metric, pred in evaluate(a, b, protocol, partition, rep, repeat):
            records.append(metric)
            predictions.append(pred)
            pd.DataFrame(records).to_csv(out / "metrics.csv", index=False)

    for partition, (a, b) in folds.items():
        check_group(a, b)
        for rep in INPUTS:
            run(a, b, "group_disjoint", partition, rep, repeat=True)
    for rep in INPUTS:
        run(train, test, "primary", 42, rep)
    run(alternative, test, "dedup_entity_text_primary", 42, "Entity+Tweet")
    run(alt_group, ge, "dedup_entity_text_group", 42, "Entity+Tweet")
    metrics = pd.DataFrame(records)
    assert len(metrics) == 190
    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv.gz", index=False)
    gm = metrics[metrics.protocol == "group_disjoint"]
    keys = ["model", "input", "partition"]
    cols = ["accuracy", "macro_f1", "balanced_accuracy", "mcc"]
    by_partition = gm.groupby(keys)[cols].agg(["mean", "std", "min", "max", "count"])
    by_partition.to_csv(out / "group_partition_summary.csv")
    pm = gm.groupby(keys)[cols].mean().reset_index()
    pm.groupby(["model", "input"]).macro_f1.agg(["mean", "std", "min", "max"]).to_csv(out / "repeated_group_summary.csv")
    paired = pm.pivot(index=["model", "partition"], columns="input", values="macro_f1")
    paired["delta"] = paired["Entity+Tweet"] - paired["Tweet-only"]
    paired.to_csv(out / "entity_conditioning_differences.csv")
    seed42 = metrics[(metrics.partition == 42) & (metrics.training_seed == 42) & (metrics.input == "Entity+Tweet")]
    dedup = seed42.pivot(index="model", columns="protocol", values="macro_f1")
    dedup["delta_primary"] = dedup["dedup_entity_text_primary"] - dedup["primary"]
    dedup["delta_group"] = dedup["dedup_entity_text_group"] - dedup["group_disjoint"]
    dedup.to_csv(out / "dedup_sensitivity.csv")
    manifest = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    sklearn=sklearn.__version__, scipy=scipy.__version__, seeds=list(SEEDS),
                    sha256={k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in paths.items()})
    (out / "provenance.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
