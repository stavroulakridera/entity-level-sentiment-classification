"""Tweet-ID cluster bootstrap for historical group-disjoint predictions.

Resamples whole Tweet-ID groups with replacement, preserving within-group
dependence. Reports per-model Macro-F1 CIs and paired model differences.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score

p=argparse.ArgumentParser()
p.add_argument("--input-dir",type=Path,required=True)
p.add_argument("--out",type=Path,required=True)
p.add_argument("--n-bootstrap",type=int,default=2000)
p.add_argument("--seed",type=int,default=20261214)
args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)

files={
 "Linear SVM":"group_linear_svm_entity_predictions.csv",
 "DNN":"group_dnn_entity_predictions.csv",
 "1D CNN":"group_cnn_entity_predictions.csv",
 "Qwen2.5 3B Few-shot":"group_qwen_few_shot_predictions.csv",
}
frames={}
for name,fn in files.items():
    df=pd.read_csv(args.input_dir/fn)
    need={"Tweet_ID","True_Label","Predicted_Label"}
    if not need.issubset(df.columns): raise ValueError(f"{fn}: missing {need-set(df.columns)}")
    df=df[["Tweet_ID","True_Label","Predicted_Label"]].copy()
    df["Tweet_ID"]=df["Tweet_ID"].astype(str)
    frames[name]=df

base=next(iter(frames.values()))
for name,df in frames.items():
    if len(df)!=len(base): raise ValueError(f"row count mismatch: {name}")
    if not np.array_equal(df["Tweet_ID"].to_numpy(),base["Tweet_ID"].to_numpy()):
        raise ValueError(f"Tweet_ID row alignment mismatch: {name}")
    if not np.array_equal(df["True_Label"].to_numpy(),base["True_Label"].to_numpy()):
        raise ValueError(f"true-label mismatch: {name}")

groups=base["Tweet_ID"].unique()
rows_by_group={g:np.flatnonzero(base["Tweet_ID"].to_numpy()==g) for g in groups}
labels=sorted(base["True_Label"].unique())
rng=np.random.default_rng(args.seed)

point=[]
for name,df in frames.items():
    point.append({
      "model":name,
      "n_rows":len(df),
      "n_groups":len(groups),
      "accuracy":accuracy_score(df.True_Label,df.Predicted_Label),
      "macro_f1":f1_score(df.True_Label,df.Predicted_Label,labels=labels,average="macro",zero_division=0),
    })
point=pd.DataFrame(point)

boot={name:np.empty(args.n_bootstrap) for name in frames}
accboot={name:np.empty(args.n_bootstrap) for name in frames}
for b in range(args.n_bootstrap):
    sampled=rng.choice(groups,size=len(groups),replace=True)
    ix=np.concatenate([rows_by_group[g] for g in sampled])
    for name,df in frames.items():
        y=df.True_Label.to_numpy()[ix]; pr=df.Predicted_Label.to_numpy()[ix]
        boot[name][b]=f1_score(y,pr,labels=labels,average="macro",zero_division=0)
        accboot[name][b]=accuracy_score(y,pr)

ci=[]
for _,r in point.iterrows():
    v=boot[r.model]
    ci.append({**r.to_dict(),
      "macro_f1_ci_low":float(np.quantile(v,.025)),
      "macro_f1_ci_high":float(np.quantile(v,.975)),
      "bootstrap_n":args.n_bootstrap,"bootstrap_seed":args.seed})
pd.DataFrame(ci).to_csv(args.out/"cluster_bootstrap_model_cis.csv",index=False)

names=list(frames)
pairs=[]
for i in range(len(names)):
    for j in range(i+1,len(names)):
        a,b=names[i],names[j]
        d=boot[a]-boot[b]; da=accboot[a]-accboot[b]
        pairs.append({
          "model_a":a,"model_b":b,
          "delta_macro_f1":float(point.loc[point.model==a,"macro_f1"].iloc[0]-point.loc[point.model==b,"macro_f1"].iloc[0]),
          "delta_macro_f1_ci_low":float(np.quantile(d,.025)),
          "delta_macro_f1_ci_high":float(np.quantile(d,.975)),
          "delta_accuracy":float(point.loc[point.model==a,"accuracy"].iloc[0]-point.loc[point.model==b,"accuracy"].iloc[0]),
          "delta_accuracy_ci_low":float(np.quantile(da,.025)),
          "delta_accuracy_ci_high":float(np.quantile(da,.975)),
          "bootstrap_n":args.n_bootstrap,
        })
pd.DataFrame(pairs).to_csv(args.out/"cluster_bootstrap_pairwise_differences.csv",index=False)
point.to_csv(args.out/"point_estimates.csv",index=False)
print(pd.DataFrame(ci).round(5).to_string(index=False))
print("\nPAIRWISE")
print(pd.DataFrame(pairs).round(5).to_string(index=False))
