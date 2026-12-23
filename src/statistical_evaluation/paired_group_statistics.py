"""Tweet-ID cluster bootstrap and paired accuracy sign permutations.

Consumes group_ml_evaluation and frozen neural/Qwen prediction files. The
bootstrap is conditional on fitted models, averaging scores across training
seeds rather than pooling repeated predictions as independent observations.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = (42, 52, 62, 72, 82)
LABELS = ["Irrelevant", "Negative", "Neutral", "Positive"]
ENC = {label: i for i, label in enumerate(LABELS)}


def aligned(frame, reference, id_col, actual_col, pred_col):
    if not np.array_equal(frame[id_col].to_numpy(), reference.Tweet_ID.to_numpy()):
        raise ValueError("Tweet-ID order mismatch")
    if not np.array_equal(frame[actual_col].to_numpy(), reference.Sentiment.to_numpy()):
        raise ValueError("Reference label mismatch")
    for col in ("Entity", "Tweet"):
        if col in frame and col in reference and not np.array_equal(frame[col].to_numpy(), reference[col].to_numpy()):
            raise ValueError(f"{col} row identity mismatch")
    if not frame[pred_col].isin(LABELS).all():
        raise ValueError("Invalid prediction in paired analysis")
    return frame[pred_col].map(ENC).to_numpy()


def load_ml(frame, reference, model, representation):
    runs = []
    seeds = (42,) if model in ("MNB", "LR") else SEEDS
    for seed in seeds:
        q = frame[(frame.model == model) & (frame.input == representation) & (frame.training_seed == seed)].sort_values("test_row")
        if not np.array_equal(q.test_row.to_numpy(), np.arange(len(reference))):
            raise ValueError("Invalid prediction row identities")
        runs.append(aligned(q, reference, "Tweet_ID", "true", "prediction"))
    return np.array(runs)


def cluster_metrics(reference, models, bootstrap_n=2000):
    """Return conditional point estimates, common bootstrap draws and cluster IDs."""
    ids = reference.Tweet_ID.to_numpy()
    y = reference.Sentiment.map(ENC).to_numpy()
    groups, ix = np.unique(ids, return_inverse=True)
    names = list(models)
    # Broadcast deterministic predictions only for tensor shape; this does not
    # assign them extra independent weight.
    counts = np.zeros((len(groups), len(names), 5, 4, 4), dtype=np.int64)
    for j, name in enumerate(names):
        predictions = np.asarray(models[name])
        if predictions.shape == (1, len(y)):
            predictions = np.repeat(predictions, 5, axis=0)
        if predictions.shape != (5, len(y)):
            raise ValueError("Expected one deterministic or five stochastic runs")
        for i, pred in enumerate(predictions):
            np.add.at(counts[:, j, i], (ix, y, pred), 1)

    def scores(c):
        tp = np.diagonal(c, axis1=-2, axis2=-1)
        den = c.sum(-2) + c.sum(-1)
        mf1 = np.divide(2 * tp, den, out=np.zeros_like(den, dtype=float), where=den != 0).mean(-1).mean(-1)
        acc = (tp.sum(-1) / c.sum(axis=(-2, -1))).mean(-1)
        return np.stack([mf1, acc], axis=-1)

    point = scores(counts.sum(0))
    rng = np.random.default_rng(20261222)
    flat = counts.reshape(len(groups), -1)
    draws = []
    for i in range(0, bootstrap_n, 50):
        size = min(50, bootstrap_n-i)
        w = np.array([np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups)) for _ in range(size)], dtype=float)
        draws.append(scores((w @ flat).reshape(size, len(names), 5, 4, 4)))
    return point, np.concatenate(draws), ix, y


def holm(values):
    result = np.empty(len(values))
    prev = 0.
    for rank, i in enumerate(np.argsort(values)):
        prev = max(prev, (len(values)-rank)*values[i])
        result[i] = min(1., prev)
    return result


def frozen_comparison(reference, models, bootstrap_n=2000, permutations=20000):
    names = list(models)
    point, draws, ix, y = cluster_metrics(reference, models, bootstrap_n)
    metrics = ["macro_f1", "accuracy"]
    ci, pairs = [], []
    for i, name in enumerate(names):
        for k, metric in enumerate(metrics):
            lo, hi = np.quantile(draws[:, i, k], [.025, .975])
            ci.append(dict(model=name, metric=metric, estimate=point[i, k], lo=lo, hi=hi))
    correct = np.array([(pred == y).mean(0) for pred in models.values()])
    rng = np.random.default_rng(20261222)
    for i, j in itertools.combinations(range(len(names)), 2):
        agg = np.bincount(ix, weights=correct[i]-correct[j])
        observed = abs(agg.sum())
        extreme = 0
        for start in range(0, permutations, 500):
            signs = rng.choice([-1, 1], size=(min(500, permutations-start), len(agg)))
            extreme += (np.abs(signs @ agg) >= observed-1e-10).sum()
        p = (extreme+1)/(permutations+1)
        for k, metric in enumerate(metrics):
            lo, hi = np.quantile(draws[:, i, k]-draws[:, j, k], [.025, .975])
            pairs.append(dict(model_a=names[i], model_b=names[j], metric=metric,
                              estimate=point[i,k]-point[j,k], lo=lo, hi=hi,
                              p_cluster_signflip=p if k == 1 else np.nan))
    pairs = pd.DataFrame(pairs)
    mask = pairs.metric == "accuracy"
    pairs.loc[mask, "p_holm"] = holm(pairs.loc[mask, "p_cluster_signflip"].to_numpy())
    return pd.DataFrame(ci), pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ml", type=Path, default=Path("results/group_ml/predictions.csv.gz"))
    p.add_argument("--tables", type=Path, default=Path("results/tables"))
    p.add_argument("--out", type=Path, default=Path("results/group_statistics"))
    p.add_argument("--group-test", type=Path, default=Path("data/group_disjoint/group_test.csv"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    all_ml = pd.read_csv(args.ml)
    all_ml = all_ml[all_ml.protocol == "group_disjoint"]
    rows = []
    for partition in SEEDS:
        frame = all_ml[all_ml.partition == partition]
        reference = frame[(frame.model == "MNB") & (frame.input == "Tweet-only") & (frame.training_seed == 42)].sort_values("test_row")
        reference = reference.rename(columns={"true": "Sentiment"})
        if len(reference) == 0:
            raise ValueError("Missing partition")
        models = {}
        for name in ("MNB", "LR", "Linear SVM", "SGD", "RF"):
            for rep in ("Tweet-only", "Entity+Tweet"):
                models[(name, rep)] = load_ml(frame, reference, name, rep)
        point, draws, _, _ = cluster_metrics(reference, models)
        for j, name in enumerate(("MNB", "LR", "Linear SVM", "SGD", "RF")):
            i = 2*j
            lo, hi = np.quantile(draws[:, i+1, 0]-draws[:, i, 0], [.025, .975])
            rows.append(dict(partition=partition, model=name, tweet_only=point[i,0], entity_tweet=point[i+1,0],
                             delta=point[i+1,0]-point[i,0], ci_low=lo, ci_high=hi, resamples=2000))
    pd.DataFrame(rows).to_csv(args.out / "entity_conditioning_cluster_intervals.csv", index=False)

    reference = pd.read_csv(args.group_test)
    if len(reference) != 6865 or reference.Tweet_ID.nunique() != 1227:
        raise ValueError("Unexpected frozen test population")
    models = {}
    for model, stem in [("DNN","dnn"),("1D CNN","cnn")]:
        frame = pd.read_csv(args.tables / f"group_{stem}_entity_groupaware_5seeds_predictions.csv")
        if set(frame.Seed) != set(SEEDS):
            raise ValueError(f"{model}: expected all five seeds")
        models[model] = np.array([aligned(frame[frame.Seed == seed],reference,"Tweet_ID","True_Label","Predicted_Label") for seed in SEEDS])
    models["Linear SVM"] = load_ml(all_ml[all_ml.partition == 42],reference,"Linear SVM","Entity+Tweet")
    qwen = pd.read_csv(args.tables / "group_qwen_few_shot_predictions.csv")
    models["Qwen2.5 3B Few-shot"] = np.array([aligned(qwen,reference,"Tweet_ID","True_Label","Predicted_Label")])
    ci, pairs = frozen_comparison(reference, models)
    ci.to_csv(args.out / "frozen_model_cluster_ci.csv", index=False)
    pairs.to_csv(args.out / "frozen_model_cluster_pairs.csv", index=False)


if __name__ == "__main__":
    main()
