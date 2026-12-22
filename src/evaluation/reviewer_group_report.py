"""Strict five-seed group-disjoint report; never modifies historical outputs."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (42, 52, 62, 72, 82)
LABELS = ('Negative', 'Neutral', 'Positive', 'Irrelevant')
KEYS = ['Tweet_ID', 'Entity', 'Tweet', 'True_Label']
FILES = {
    'DNN': 'group_dnn_entity_groupaware_5seeds_predictions.csv',
    'CNN': 'group_cnn_entity_groupaware_5seeds_predictions.csv',
    'BERT': 'group_bert_entity_5seeds_predictions.csv',
    'RoBERTa': 'group_roberta_entity_5seeds_predictions.csv',
}
METRICS = ['Accuracy', 'Macro_F1', 'Macro_Precision', 'Macro_Recall', 'Balanced_Accuracy', 'MCC']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_reference(path):
    ref = pd.read_csv(path, dtype={'Tweet_ID': 'string'}).rename(columns={'Sentiment': 'True_Label'})
    if len(ref) != 6865 or ref[KEYS].isna().any().any() or set(ref.True_Label) != set(LABELS):
        raise ValueError('Unexpected frozen test cohort')
    return ref[KEYS]


def load_predictions(path, ref):
    df = pd.read_csv(path, dtype={'Tweet_ID': 'string'})
    if not set(KEYS + ['Seed', 'Predicted_Label']).issubset(df.columns):
        raise ValueError(f'{path}: missing required columns')
    if len(df) != len(ref) * len(SEEDS) or set(df.Seed) != set(SEEDS):
        raise ValueError(f'{path}: incomplete or unexpected seeds')
    runs = []
    for seed in SEEDS:
        sub = df.loc[df.Seed == seed].reset_index(drop=True)
        pd.testing.assert_frame_equal(sub[KEYS], ref.reset_index(drop=True), check_dtype=False)
        if not sub.Predicted_Label.isin(LABELS).all():
            raise ValueError(f'{path}: invalid supervised prediction, seed {seed}')
        runs.append(sub.Predicted_Label.to_numpy())
    return np.array(runs)


def summarize(model, y, runs):
    rows, classes = [], []
    for seed, pred in zip(SEEDS, runs):
        p, r, f, support = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
        rows.append(dict(Model=model, Seed=seed, N=len(y), Accuracy=accuracy_score(y,pred),
                         Macro_F1=f1_score(y,pred,labels=LABELS,average='macro',zero_division=0),
                         Macro_Precision=p.mean(), Macro_Recall=r.mean(),
                         Balanced_Accuracy=balanced_accuracy_score(y,pred), MCC=matthews_corrcoef(y,pred)))
        classes.extend(dict(Model=model, Seed=seed, Label=label, Precision=p[i], Recall=r[i], F1=f[i], Support=int(support[i]))
                       for i,label in enumerate(LABELS))
    return rows, classes


def confusion_by_cluster(y, runs, group_index, n_groups):
    # shape: group x seed x true class x predicted class
    encode = {label:i for i,label in enumerate(LABELS)}
    yi = np.array([encode[v] for v in y])
    counts = np.zeros((n_groups, len(runs), 4, 4), dtype=np.int64)
    for i, pred in enumerate(runs):
        pi = np.array([encode[v] for v in pred])
        np.add.at(counts[:,i], (group_index,yi,pi), 1)
    return counts


def metrics_from_counts(c):
    tp = np.diagonal(c, axis1=-2, axis2=-1)
    denom = c.sum(axis=-1) + c.sum(axis=-2)
    f = np.divide(2*tp, denom, out=np.zeros_like(denom,dtype=float), where=denom != 0).mean(axis=-1)
    acc = tp.sum(axis=-1)/c.sum(axis=(-2,-1))
    return f.mean(axis=-1), acc.mean(axis=-1)


def cluster_bootstrap(ref, models, iterations=2000, seed=20261214):
    # Same resampled Tweet-ID groups across all models AND all five fixed seeds.
    # Interval is conditional on fitted models, not a population of training seeds.
    if iterations < 1:
        raise ValueError('iterations must be positive')
    groups, ix = np.unique(ref.Tweet_ID.astype(str), return_inverse=True)
    n = len(groups)
    names = list(models)
    cube = np.stack([confusion_by_cluster(ref.True_Label, models[m], ix, n) for m in names],axis=1)
    flat = cube.reshape(n,-1).astype(float)
    rng = np.random.default_rng(seed)
    values = np.empty((iterations,len(names),2))
    for start in range(0,iterations,64):
        stop = min(start+64,iterations)
        weights = np.array([np.bincount(rng.integers(0,n,size=n),minlength=n) for _ in range(stop-start)],dtype=float)
        counts = (weights @ flat).reshape(stop-start,len(names),len(SEEDS),4,4)
        values[start:stop,:,0], values[start:stop,:,1] = metrics_from_counts(counts)
    point_f,point_a = metrics_from_counts(cube.sum(axis=0))
    point = np.stack([point_f,point_a],axis=-1)
    def ci(a):
        return tuple(np.quantile(a,[.025,.975]))
    rows,pairs = [],[]
    for i,m in enumerate(names):
        for k,metric in enumerate(('Macro_F1','Accuracy')):
            lo,hi=ci(values[:,i,k])
            rows.append(dict(Model=m,Metric=metric,Estimate=point[i,k],CI_low=lo,CI_high=hi,N_groups=n,Iterations=iterations,Bootstrap_seed=seed))
    for i,j in itertools.combinations(range(len(names)),2):
        for k,metric in enumerate(('Macro_F1','Accuracy')):
            lo,hi=ci(values[:,i,k]-values[:,j,k])
            pairs.append(dict(Model_A=names[i],Model_B=names[j],Metric=metric,Delta=point[i,k]-point[j,k],CI_low=lo,CI_high=hi,N_groups=n,Iterations=iterations,Bootstrap_seed=seed))
    return rows,pairs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--neural-dir',type=Path,default=ROOT/'results/tables')
    p.add_argument('--transformer-dir',type=Path,required=True,help='Persistent GPU commit / tables directory, NOT last single-seed files')
    p.add_argument('--out',type=Path,required=True,help='New report directory, must not already exist')
    p.add_argument('--models',nargs='+',choices=list(FILES),default=list(FILES))
    p.add_argument('--n-bootstrap',type=int,default=2000)
    args=p.parse_args()
    if len(set(args.models)) != len(args.models):
        p.error('model names must be distinct')
    if args.n_bootstrap < 2000:
        p.error('manuscript reports require at least 2000 resamples')
    if args.out.exists():
        p.error('choose a new output directory; historical reports are not overwritten')
    ref_path=ROOT/'data/group_disjoint/group_test.csv'
    ref=read_reference(ref_path)
    models,per_seed,per_class,inputs={},[],[],{}
    for model in args.models:
        path=(args.neural_dir if model in ('DNN','CNN') else args.transformer_dir)/FILES[model]
        if not path.is_file():
            p.error(f'missing complete prediction file: {path}')
        models[model]=load_predictions(path,ref)
        inputs[model]={'file':str(path.resolve()),'sha256':digest(path)}
        rows,classes=summarize(model,ref.True_Label,models[model]); per_seed.extend(rows);per_class.extend(classes)
    seeds=pd.DataFrame(per_seed)
    summary=seeds.groupby('Model',sort=False)[METRICS].agg(['mean','std']);summary.columns=['_'.join(c) for c in summary.columns]
    ci,pairs=cluster_bootstrap(ref,models,args.n_bootstrap)
    args.out.mkdir(parents=True,exist_ok=False)
    seeds.to_csv(args.out/'per_seed.csv',index=False)
    pd.DataFrame(per_class).to_csv(args.out/'per_class_per_seed.csv',index=False)
    summary.to_csv(args.out/'five_seed_summary.csv')
    pd.DataFrame(ci).to_csv(args.out/'cluster_intervals.csv',index=False)
    pd.DataFrame(pairs,columns=['Model_A','Model_B','Metric','Delta','CI_low','CI_high','N_groups','Iterations','Bootstrap_seed']).to_csv(args.out/'paired_cluster_differences.csv',index=False)
    latex=pd.DataFrame({m:[f'{row[m+"_mean"]:.4f} $\\pm$ {row[m+"_std"]:.4f}' for _,row in summary.iterrows()] for m in METRICS},index=summary.index)
    # Explicit table construction avoids optional pandas Styler/Jinja dependencies.
    lines=[r'\begin{tabular}{lrrrrrr}',r'\hline', 'Model & Accuracy & Macro-F1 & Macro-P & Macro-R & Balanced Acc. & MCC '+r'\\',r'\hline']
    for model,row in latex.iterrows():
        lines.append(model+' & '+' & '.join(row.values)+' '+r'\\')
    lines += [r'\hline',r'\end{tabular}']
    (args.out/'five_seed_summary.tex').write_text('\n'.join(lines)+'\n')
    manifest={'models':args.models,'seeds':SEEDS,'test_rows':len(ref),'test_sha256':digest(ref_path),'inputs':inputs,'bootstrap_iterations':args.n_bootstrap,'bootstrap_seed':20261214,'interval_interpretation':'paired Tweet-ID cluster resampling; mean across five fixed fitted seeds; conditional percentile intervals; no multiplicity correction','complete_four_model_report':set(args.models)==set(FILES)}
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(summary.to_string());print('Saved strict five-seed report:',args.out)


if __name__=='__main__':
    main()
