"""Generate manuscript figures from local experimental output CSVs.

No training, predictions, or numerical results are embedded. Missing or
incomplete inputs raise errors; existing outputs are not used as substitutes.
Run from the repository root, after executing the relevant experiments.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEEDS = {42, 52, 62, 72, 82}
ML = ("MNB", "LR", "Linear SVM", "SGD", "RF")
CONTROL = ("MNB", "LR", "Linear SVM", "SGD", "DNN", "BERT-base", "RoBERTa-base")
GROUP = ML + ("DNN", "1D CNN", "BERT-base", "RoBERTa-base", "Qwen2.5 3B Few-shot")
LABELS = ("Negative", "Neutral", "Positive", "Irrelevant")
BLUE, TEAL, ORANGE = "#335B88", "#2A8F87", "#CA8B45"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.axisbelow": True})


def read(path, columns):
    df = pd.read_csv(path)
    missing = set(columns) - set(df.columns)
    if df.empty or missing:
        raise ValueError(f"{path}: empty or missing columns {sorted(missing)}")
    return df


def check_scores(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Invalid classification scores")
    return values


def save(fig, out, stem):
    path = out / (stem + ".pdf")
    fig.savefig(path, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)
    print(path)


def similarity(results, out):
    d = read(results / "reviewer1/overlap_similarity_bins.csv", ["similarity_bin", "pairs", "percent"])
    labels = ["<0.50", "0.50-<0.70", "0.70-<0.80", "0.80-<0.90", ">=0.90"]
    d = d.set_index("similarity_bin").reindex(labels)
    if d.pairs.isna().any() or d.pairs.sum() <= 0 or not np.allclose(d.percent, 100*d.pairs/d.pairs.sum()):
        raise ValueError("Invalid similarity-bin counts or percentages")
    fig, ax = plt.subplots(figsize=(6.1, 3.25))
    bars = ax.bar(range(len(d)), d.percent, color=BLUE, width=.66)
    ax.bar_label(bars, labels=[f"{v:.2f}%" for v in d.percent], padding=3)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlabel("Textual similarity")
    ax.set_ylabel("Training–evaluation pairs (%)")
    ax.set_ylim(0, d.percent.max()*1.23)
    ax.grid(axis="y", alpha=.2)
    save(fig, out, "tweet_similarity_distribution")


def controlled_data(results):
    paths = [results/"controlled_overlap"] + [results/"reviewer1"/f"controlled_overlap_{x}" for x in ("dnn","bert","roberta")]
    runs, intervals = [], []
    for p in paths:
        d = read(p/"metrics.csv", ["model","condition","macro_f1"])
        d = d[d.condition.isin(["full","purged","matched_random_removal"])].copy()
        d["control_seed"] = d["removal_seed"] if "removal_seed" in d else d["seed"]
        runs.append(d)
        ci = read(p/"paired_bootstrap.csv", ["model","contrast","ci_low","ci_high"])
        ci = ci[ci.contrast.eq("matched_control_mean_minus_purged")].copy()
        ci["effect"] = ci["delta_macro_f1"] if "delta_macro_f1" in ci else ci["delta"]
        intervals.append(ci)
    runs, intervals = pd.concat(runs, ignore_index=True), pd.concat(intervals, ignore_index=True)
    records = []
    for model in CONTROL:
        d = runs[runs.model.eq(model)]
        scores = {}
        for condition, seeds in (("full",{42}),("purged",{42}),("matched_random_removal",SEEDS)):
            q = d[d.condition.eq(condition)]
            if set(q.control_seed) != seeds or len(q) != len(seeds):
                raise ValueError(f"{model}: incomplete or duplicate {condition} runs")
            scores[condition] = check_scores(q.macro_f1)
        full, purged, matched = scores["full"][0], scores["purged"][0], scores["matched_random_removal"]
        ci = intervals[intervals.model.eq(model)]
        if len(ci) != 1:
            raise ValueError(f"{model}: expected one paired interval")
        row = ci.iloc[0]
        if not np.isclose(row.effect, matched.mean()-purged, atol=1e-8) or not np.isfinite([row.ci_low,row.ci_high]).all() or row.ci_low > row.ci_high:
            raise ValueError(f"{model}: effects/intervals do not match metrics")
        records.append(dict(model=model, full=full, purged=purged, matched=matched.mean(),
                            sd=matched.std(ddof=1), effect=row.effect, lo=row.ci_low, hi=row.ci_high))
    return pd.DataFrame(records)


def controlled(results, out):
    d = controlled_data(results)
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(6.1, 3.95))
    for k, shift, label, color in [("full",-.24,"Full training",BLUE),("purged",0,"Overlap removal",ORANGE),("matched",.24,"Matched random removal",TEAL)]:
        ax.barh(y+shift, d[k], height=.21, color=color, label=label,
                xerr=d.sd if k=="matched" else None, error_kw={"capsize":2,"elinewidth":.8})
    ax.set_yticks(y, d.model)
    ax.invert_yaxis()
    ax.set_xlim(0,1.04)
    ax.set_xlabel("Macro-F1")
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1.01), ncol=3, frameon=False, fontsize=8)
    save(fig,out,"controlled_overlap_performance")
    fig, ax = plt.subplots(figsize=(6.1,3.8))
    ax.hlines(y,d.lo,d.hi,color=BLUE,lw=1.5)
    ax.scatter(d.effect,y,color=BLUE,s=28,zorder=3)
    ax.axvline(0,color="gray",lw=.8,ls="--")
    ax.set_yticks(y,d.model)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Macro-F1 difference (95% CI)")
    ax.grid(axis="x",alpha=.2)
    save(fig,out,"controlled_overlap_effects")


def macro_from_table(path, seeds=None):
    cols = ["Macro F1"] + (["Seed"] if seeds else [])
    d = read(path,cols)
    if seeds is not None:
        if set(d.Seed) != seeds or len(d) != len(seeds):
            raise ValueError(f"{path}: expected complete five-seed results")
    elif len(d) != 1:
        raise ValueError(f"{path}: expected one result")
    return check_scores(d["Macro F1"]).mean()


def group_comparison(results, out):
    tables = results/"tables"
    stems = ("naive_bayes_entity","logistic_regression_entity","linear_svm_entity","sgd_entity","random_forest_entity")
    original = [macro_from_table(tables/f"{x}_results.csv") for x in stems]
    original += [macro_from_table(tables/f"{x}_entity_5seeds_results.csv", SEEDS) for x in ("dnn","cnn","bert","roberta")]
    original += [macro_from_table(tables/"qwen_few_shot_results.csv")]
    d = read(results/"group_ml/metrics.csv", ["protocol","partition","model","input","training_seed","macro_f1"])
    d = d[(d.protocol=="group_disjoint") & (d.partition==42) & (d.input=="Entity+Tweet")]
    group = []
    for model in ML:
        q = d[d.model.eq(model)]
        seeds = {42} if model in ("MNB","LR") else SEEDS
        if set(q.training_seed)!=seeds or len(q)!=len(seeds):
            raise ValueError(f"{model}: incomplete frozen group-disjoint runs")
        group.append(check_scores(q.macro_f1).mean())
    group += [macro_from_table(tables/f"group_{x}_entity_groupaware_5seeds_results.csv",SEEDS) for x in ("dnn","cnn")]
    group += [macro_from_table(tables/f"group_{x}_entity_5seeds_results.csv",SEEDS) for x in ("bert","roberta")]
    group += [macro_from_table(tables/"group_qwen_few_shot_results.csv")]
    y = np.arange(len(GROUP))
    fig, ax = plt.subplots(figsize=(7.1,4.7))
    for values, shift, color, label in [(original,-.17,BLUE,"Original benchmark"),(group,.17,TEAL,"Group-disjoint")]:
        bars = ax.barh(y+shift,values,height=.30,color=color,label=label)
        ax.bar_label(bars,labels=[f"{v:.4f}" for v in values],padding=2,fontsize=8)
    ax.set_yticks(y,GROUP)
    ax.invert_yaxis()
    ax.set_xlim(0,1.10)
    ax.set_xticks(np.arange(0,1.01,.2))
    ax.set_xlabel("Macro-F1")
    ax.grid(axis="x",alpha=.2)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    save(fig,out,"group_disjoint_comparison")


def entity_conditioning(results, out):
    group = read(results/"group_ml/entity_conditioning_differences.csv",["model","partition","Tweet-only","Entity+Tweet","delta"])
    if not np.allclose(group.delta,group["Entity+Tweet"]-group["Tweet-only"]):
        raise ValueError("Incorrect group-disjoint differences")
    folds = read(results/"reviewer2/entity_disjoint_ml/fold_metrics.csv",["model","fold","input","macro_f1"])
    folds = folds[folds.model.isin(ML)].pivot(index=["model","fold"],columns="input",values="macro_f1").reset_index()
    folds["delta"] = folds["Entity+Tweet"]-folds["Tweet-only"]
    fig, ax = plt.subplots(figsize=(6.5,3.5))
    for i,model in enumerate(ML):
        for d, key, shift, color, label in [(group,"partition",-.16,BLUE,"Tweet-ID group-disjoint"),(folds,"fold",.16,TEAL,"Entity-disjoint")]:
            q = d[d.model.eq(model)]
            if len(q)!=5 or q[key].nunique()!=5 or not np.isfinite(q.delta).all():
                raise ValueError(f"{model}: expected five distinct partitions/folds")
            v = q.delta.to_numpy()
            ax.hlines(i+shift,v.min(),v.max(),color=color,lw=1)
            ax.scatter(v,np.full(5,i+shift),s=18,facecolors="white",edgecolors=color,zorder=3)
            ax.scatter(v.mean(),i+shift,s=44,marker="D",color=color,label=label if i==0 else None,zorder=4)
    ax.set_yticks(np.arange(len(ML)),ML)
    ax.invert_yaxis()
    ax.axvline(0,color="gray",ls="--",lw=.8)
    ax.set_xlabel("Macro-F1 difference (Entity+Tweet minus Tweet-only)")
    ax.grid(axis="x",alpha=.2)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False,fontsize=8)
    save(fig,out,"entity_conditioning_comparison")


def confusion_matrices(results, out):
    df = read(results/"derived/confusion_counts.csv",["Protocol","Model","Condition","Seed","Actual","Predicted","Count"])
    configurations = [("Linear SVM","Linear SVM"),("DNN","DNN"),("BERT","BERT-base"),("Qwen2.5 3B / Few-shot","Qwen2.5 3B Few-shot")]
    df = df[(df.Protocol=="standard") & (df.Condition=="Entity+Tweet")]
    fig, axes = plt.subplots(2,2,figsize=(7.2,6.6),layout="constrained")
    show_invalid = df.loc[df.Model.isin([x[0] for x in configurations]) & df.Predicted.eq("__INVALID__"),"Count"].sum()>0
    cols = list(LABELS) + (["__INVALID__"] if show_invalid else [])
    for ax,(model,title) in zip(axes.flat,configurations):
        d = df[df.Model.eq(model)]
        seeds = d.Seed.unique()
        if len(seeds)!=(5 if model in ("DNN","BERT") else 1):
            raise ValueError(f"{model}: incorrect number of runs")
        if model in ("DNN","BERT") and {int(x) for x in seeds}!=SEEDS:
            raise ValueError(f"{model}: incorrect training seeds")
        matrices = []
        for seed in seeds:
            m = d[d.Seed.eq(seed)].pivot(index="Actual",columns="Predicted",values="Count").reindex(index=LABELS,columns=cols).to_numpy(float)
            if np.isnan(m).any() or m.sum()!=1000 or (m<0).any():
                raise ValueError(f"{model}: invalid confusion counts")
            matrices.append(m)
        counts = np.mean(matrices,axis=0)
        proportions = np.divide(counts,counts.sum(1,keepdims=True),out=np.zeros_like(counts),where=counts.sum(1,keepdims=True)>0)
        im = ax.imshow(proportions,vmin=0,vmax=1,cmap="Blues",aspect="equal")
        for i,j in np.ndindex(counts.shape):
            label = f"{counts[i,j]:.1f}" if len(seeds)>1 else f"{counts[i,j]:.0f}"
            ax.text(j,i,label,ha="center",va="center",color="white" if proportions[i,j]>.57 else "#202020",fontsize=8)
        ax.set_xticks(range(len(cols)),["Invalid" if x=="__INVALID__" else x for x in cols],rotation=35,ha="right")
        ax.set_yticks(range(len(LABELS)),LABELS)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(title)
    fig.colorbar(im,ax=axes.ravel().tolist(),label="Proportion of actual class",shrink=.8)
    save(fig,out,"classification_confusion_matrices")


def bootstrap(results, out):
    d = read(results/"group_statistics/frozen_model_cluster_ci.csv",["model","metric","estimate","lo","hi"])
    names = ["Linear SVM","DNN","1D CNN","Qwen2.5 3B Few-shot"]
    d = d[d.metric=="macro_f1"].set_index("model").reindex(names)
    if d[["estimate","lo","hi"]].isna().any().any() or not ((d.lo<=d.estimate)&(d.estimate<=d.hi)).all():
        raise ValueError("Incomplete or invalid cluster-bootstrap intervals")
    fig, ax = plt.subplots(figsize=(6.5,2.7))
    y = np.arange(len(d))
    ax.hlines(y,d.lo,d.hi,color=BLUE,lw=1.5)
    ax.scatter(d.estimate,y,color=BLUE,s=30,zorder=3)
    ax.set_yticks(y,names)
    ax.invert_yaxis()
    ax.set_xlabel("Macro-F1 (95% cluster-bootstrap CI)")
    ax.grid(axis="x",alpha=.2)
    save(fig,out,"group_disjoint_bootstrap_intervals")


FIGURES = {"similarity":similarity,"controlled":controlled,"group":group_comparison,
           "entity":entity_conditioning,"confusion":confusion_matrices,"bootstrap":bootstrap}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--out",type=Path,default=None)
    parser.add_argument("--figure",action="append",choices=FIGURES,help="Repeat to select specific figures; default: all")
    args = parser.parse_args()
    out = args.out or args.results/"figures"
    out.mkdir(parents=True,exist_ok=True)
    for name in args.figure or FIGURES:
        FIGURES[name](args.results,out)


if __name__=="__main__":
    main()
