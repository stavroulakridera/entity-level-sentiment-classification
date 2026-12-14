"""Paired entity-conditioning statistics across matched five-seed runs.

Input directory must contain the historical 5-seed result CSVs for Tweet-only
and Entity+Tweet configurations. The workflow for Reviewer 2 extracts these
files directly from the pre-cleanup Git commit so no manuscript values are
reconstructed by hand.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

MODELS = ["dnn", "cnn", "lstm", "gru", "bilstm", "bert", "roberta"]

p = argparse.ArgumentParser()
p.add_argument("--input-dir", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

rows = []
all_deltas = []

for model in MODELS:
    tweet = pd.read_csv(args.input_dir / f"{model}_tweet_only_5seeds_results.csv")
    entity = pd.read_csv(args.input_dir / f"{model}_entity_5seeds_results.csv")
    if "Seed" not in tweet or "Seed" not in entity:
        raise ValueError(f"Missing Seed column for {model}")
    if "Macro F1" not in tweet or "Macro F1" not in entity:
        raise ValueError(f"Missing Macro F1 column for {model}")
    m = tweet[["Seed", "Macro F1"]].merge(
        entity[["Seed", "Macro F1"]], on="Seed",
        suffixes=("_tweet", "_entity"), validate="one_to_one"
    ).sort_values("Seed")
    if len(m) != 5:
        raise ValueError(f"Expected 5 matched seeds for {model}, got {len(m)}")
    delta = m["Macro F1_entity"].to_numpy() - m["Macro F1_tweet"].to_numpy()
    t = ttest_rel(m["Macro F1_entity"], m["Macro F1_tweet"])
    try:
        w = wilcoxon(delta, alternative="two-sided", method="auto")
        w_stat, w_p = float(w.statistic), float(w.pvalue)
    except ValueError:
        w_stat, w_p = np.nan, np.nan
    sd = float(delta.std(ddof=1))
    dz = float(delta.mean() / sd) if sd > 0 else np.nan
    rows.append({
        "model": model,
        "n_seeds": len(m),
        "tweet_macro_f1_mean": float(m["Macro F1_tweet"].mean()),
        "entity_macro_f1_mean": float(m["Macro F1_entity"].mean()),
        "mean_delta_macro_f1": float(delta.mean()),
        "std_delta_macro_f1": sd,
        "min_delta": float(delta.min()),
        "max_delta": float(delta.max()),
        "paired_t_stat": float(t.statistic),
        "paired_t_p": float(t.pvalue),
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": w_p,
        "cohen_dz": dz,
    })
    m["model"] = model
    m["delta_macro_f1"] = delta
    all_deltas.append(m)

def holm(pvals):
    pvals = np.asarray(pvals, dtype=float)
    out = np.full_like(pvals, np.nan)
    valid = np.where(np.isfinite(pvals))[0]
    if len(valid) == 0:
        return out
    order = valid[np.argsort(pvals[valid])]
    running = 0.0
    m = len(order)
    for rank, idx in enumerate(order):
        adjusted = (m - rank) * pvals[idx]
        running = max(running, adjusted)
        out[idx] = min(running, 1.0)
    return out

res = pd.DataFrame(rows)
res["paired_t_p_holm"] = holm(res["paired_t_p"].to_numpy())
res["wilcoxon_p_holm"] = holm(res["wilcoxon_p"].to_numpy())
res["paired_t_significant_holm_0.05"] = res["paired_t_p_holm"] < 0.05
res["wilcoxon_significant_holm_0.05"] = res["wilcoxon_p_holm"] < 0.05

res.to_csv(args.out / "entity_conditioning_paired_tests.csv", index=False)
pd.concat(all_deltas, ignore_index=True).to_csv(
    args.out / "entity_conditioning_seed_deltas.csv", index=False
)

print("\nPAIRED ENTITY-CONDITIONING TESTS")
print(res.round(6).to_string(index=False))
print("\nOutputs:", args.out)
