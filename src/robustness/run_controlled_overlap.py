"""Controlled Tweet-ID overlap, group-disjoint stability and entity-only evaluation.

Uses the processed and frozen datasets without changing them.
Run from the repository root or specify --repo PATH. Outputs are local.
"""
import argparse, hashlib, json, platform, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, matthews_corrcoef
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder
from sklearn.dummy import DummyClassifier

p=argparse.ArgumentParser()
p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2],help='Repository root')
p.add_argument('--out',type=Path,help='Output directory (default: results/controlled_overlap under the repository root)')
args=p.parse_args()
root=args.repo.resolve(); out=(args.out or root/'results'/'controlled_overlap').resolve(); out.mkdir(parents=True,exist_ok=True)
paths={k:root/'data'/v for k,v in {'train':'processed/entity_tweet_train.csv','test':'processed/entity_tweet_validation.csv','group_train':'group_disjoint/group_train.csv','group_test':'group_disjoint/group_test.csv'}.items()}
d={k:pd.read_csv(v) for k,v in paths.items()}
train,test=d['train'],d['test']
labels=sorted(train.Sentiment.unique())
assert len(train)==68625 and len(test)==1000 and test.Tweet_ID.is_unique
assert train.Tweet.is_unique and not set(train.Tweet)&set(test.Tweet)
for x in d.values():
    expected=x.Entity.astype(str).str.strip()+' [SEP] '+x.Tweet.astype(str).str.strip()
    if 'Entity_Tweet' in x: assert (expected==x.Entity_Tweet).all()
    else: x['Entity_Tweet']=expected
shared=train.Tweet_ID.isin(test.Tweet_ID)
purged=train.loc[~shared]
removed=train.loc[shared]
assert len(purged)==63555 and len(removed)==5070
assert removed.Tweet_ID.nunique()==985
assert not set(purged.Tweet_ID)&set(test.Tweet_ID)
assert len(d['group_train'])==61760 and len(d['group_test'])==6865
assert not set(d['group_train'].Tweet_ID)&set(d['group_test'].Tweet_ID)
assert not set(d['group_train'].Tweet)&set(d['group_test'].Tweet)
print('Verified dataset sizes, Tweet-ID and exact-text checks',flush=True)
models={
 'Linear SVM':lambda:LinearSVC(C=1.,random_state=42,max_iter=5000),
 'LR':lambda:LogisticRegression(solver='lbfgs',max_iter=1000,random_state=42),
 'MNB':lambda:MultinomialNB(),
 'SGD':lambda:SGDClassifier(loss='modified_huber',max_iter=1000,tol=1e-3,random_state=42),
}
seeds=[42,52,62,72,82]
rows=[]; preds=[]; splits=[]
def metrics(y,p):
    return dict(accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,labels=labels,average='macro',zero_division=0),balanced_acc=balanced_accuracy_score(y,p),mcc=matthews_corrcoef(y,p))
def record(a,b,condition,seed,model,pred):
    row=dict(condition=condition,seed=seed,model=model,train_n=len(a),test_n=len(b),shared_ids=len(set(a.Tweet_ID)&set(b.Tweet_ID)),**metrics(b.Sentiment,pred))
    rows.append(row)
    preds.append(pd.DataFrame(dict(condition=condition,seed=seed,model=model,test_row=np.arange(len(b)),tweet_id=b.Tweet_ID.to_numpy(),true=b.Sentiment.to_numpy(),prediction=pred)))
    print(condition,seed,model,round(row['macro_f1'],6),flush=True)
def run(a,b,condition,seed):
    splits.append(dict(condition=condition,seed=seed,train_n=len(a),test_n=len(b),train_groups=a.Tweet_ID.nunique(),test_groups=b.Tweet_ID.nunique(),shared_ids=len(set(a.Tweet_ID)&set(b.Tweet_ID)),exact_text_overlap=len(set(a.Tweet)&set(b.Tweet)),**{'train_'+l:int((a.Sentiment==l).sum()) for l in labels}))
    v=TfidfVectorizer(max_features=10000,ngram_range=(1,1),min_df=2,sublinear_tf=True,dtype=np.float32)
    X=v.fit_transform(a.Entity_Tweet.astype(str)); Y=v.transform(b.Entity_Tweet.astype(str))
    for name,factory in models.items():
        m=factory();m.fit(X,a.Sentiment);record(a,b,condition,seed,name,m.predict(Y))
    # One-hot exact entity identity, not arbitrary entity text tokenization.
    v=OneHotEncoder(handle_unknown='ignore')
    X=v.fit_transform(a[['Entity']]);Y=v.transform(b[['Entity']])
    m=LogisticRegression(solver='lbfgs',C=1,max_iter=1000,random_state=42)
    m.fit(X,a.Sentiment);record(a,b,condition,seed,'Entity-only LR',m.predict(Y))
    dummy=DummyClassifier(strategy='most_frequent'); dummy.fit(X,a.Sentiment)
    record(a,b,condition,seed,'Majority baseline',dummy.predict(Y))
run(train,test,'full',42)
run(purged,test,'purged',42)
for seed in seeds:
    rng=np.random.default_rng(seed)
    # Controls remove only non-overlap records and exactly match removed class counts;
    # all shared IDs and rows are retained.
    drop=[]
    for label,n in removed.Sentiment.value_counts().sort_index().items():
        pool=purged.index[purged.Sentiment==label].to_numpy()
        drop.extend(rng.choice(pool,size=n,replace=False))
    control=train.drop(index=drop)
    assert len(control)==len(purged)
    assert control.Sentiment.value_counts().sort_index().equals(purged.Sentiment.value_counts().sort_index())
    assert control.Tweet_ID.isin(test.Tweet_ID).sum()==len(removed)
    run(control,test,'matched_random_removal',seed)
run(d['group_train'],d['group_test'],'frozen_group_disjoint',42)
# Preserve the frozen seed-42 cohort; use the integer Tweet IDs in the
# processed corpus for the four resampled cohorts.
for seed in seeds[1:]:
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.1,random_state=seed).split(train,groups=train.Tweet_ID))
    run(train.iloc[a],train.iloc[b],'additional_group_disjoint',seed)
# Save instance-level predictions (no text), aggregate scores and provenance locally.
r=pd.DataFrame(rows); r.to_csv(out/'metrics.csv',index=False)
pred=pd.concat(preds,ignore_index=True); pred.to_csv(out/'predictions.csv',index=False)
pd.DataFrame(splits).to_csv(out/'split_audit.csv',index=False)
r.groupby(['condition','model'])[['accuracy','macro_f1','balanced_acc','mcc']].agg(['mean','std','count']).to_csv(out/'summary.csv')
# Paired percentile bootstrap of Macro-F1 difference on same original test examples.
# Test IDs are unique; resample instance indices jointly. Mean over five fixed control fits.
rng=np.random.default_rng(20261206)
sample=rng.integers(0,len(test),size=(2000,len(test)))
y=np.searchsorted(labels,test.Sentiment.to_numpy())
def f1fast(t,p):
    cm=np.bincount(4*t+p,minlength=16).reshape(4,4)
    den=cm.sum(0)+cm.sum(1)
    return np.divide(2*cm.diagonal(),den,out=np.zeros(4),where=den>0).mean()
boot=[]
for model in models:
    q=pred[pred.model==model]
    def arr(c,s):
        z=q[(q.condition==c)&(q.seed==s)].sort_values('test_row')
        assert np.array_equal(z.tweet_id.to_numpy(),test.Tweet_ID.to_numpy())
        return np.searchsorted(labels,z.prediction.to_numpy())
    a=arr('full',42); b=arr('purged',42); cs=[arr('matched_random_removal',s) for s in seeds]
    for name,comp in [('full_minus_purged',[a]),('matched_control_mean_minus_purged',cs)]:
        delta=np.array([np.mean([f1fast(y[ix],k[ix]) for k in comp])-f1fast(y[ix],b[ix]) for ix in sample])
        boot.append(dict(model=model,contrast=name,delta=np.mean([f1fast(y,k) for k in comp])-f1fast(y,b),ci_low=np.quantile(delta,.025),ci_high=np.quantile(delta,.975),bootstrap_n=2000))
pd.DataFrame(boot).to_csv(out/'paired_bootstrap.csv',index=False)
audit=dict(repo_commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,sha256={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},removed_count=len(removed),removed_by_class=removed.Sentiment.value_counts().to_dict(),removed_groups=removed.Tweet_ID.nunique(),control_seeds=seeds,model_seed=42,bootstrap_seed=20261206)
(out/'provenance.json').write_text(json.dumps(audit,indent=2))
print('COMPLETE',flush=True)
