"""Optional controlled nine-configuration LLM rerun; historical outputs untouched."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import pandas as pd
import requests
from sklearn.metrics import accuracy_score, f1_score
if __package__:
    from .controlled_few_shot_comparison import MODELS, LABELS, normalize_label, inference
else:
    from controlled_few_shot_comparison import MODELS, LABELS, normalize_label, inference

ROOT=Path(__file__).resolve().parents[2]
STRATEGIES=('zero_shot','few_shot','reasoning')
INPUT=ROOT/'data/processed/clean_validation.csv'


def prompt_for(strategy, entity, tweet):
    return (ROOT/'prompts/qwen'/f'{strategy}.txt').read_text(encoding='utf-8').format(entity=entity,tweet=tweet)


def evaluate(alias,strategy,data,run_dir):
    rows=[]
    for i, item in data.iterrows():
        start=time.perf_counter()
        # Infrastructure errors abort the configuration rather than being scored as model errors.
        raw=inference(MODELS[alias],prompt_for(strategy,item.Entity,item.Tweet))
        label=normalize_label(raw)
        rows.append(dict(Tweet_ID=item.Tweet_ID,Entity=item.Entity,Tweet=item.Tweet,True_Label=item.Sentiment,Raw_Output=raw,Predicted_Label=label,Valid_Output=label is not None,Latency_s=time.perf_counter()-start))
    df=pd.DataFrame(rows)
    pred=df.Predicted_Label.fillna('__INVALID__')
    metrics=dict(Model=MODELS[alias],Strategy=strategy,N=len(df),Valid_Output_Rate=float(df.Valid_Output.mean()),Accuracy=accuracy_score(df.True_Label,pred),Macro_F1=f1_score(df.True_Label,pred,labels=LABELS,average='macro',zero_division=0),Temperature=0,Seed=42)
    df.to_csv(run_dir/'predictions.csv',index=False)
    (run_dir/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    (run_dir/'COMPLETE').write_text('complete\n')
    return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path,help='New directory for outputs')
    p.add_argument('--model',choices=['all',*MODELS],default='all')
    p.add_argument('--strategy',choices=['all',*STRATEGIES],default='all')
    p.add_argument('--limit',type=int,help='Pilot only, never a full result')
    a=p.parse_args()
    if a.out.exists(): p.error('Choose a new output directory')
    if a.limit is not None and not 1<=a.limit<=1000: p.error('limit must be 1..1000')
    data=pd.read_csv(INPUT,dtype={'Tweet_ID':'string'})
    if len(data)!=1000 or data[['Tweet_ID','Entity','Tweet','Sentiment']].isna().any().any() or set(data.Sentiment)!=set(LABELS):
        raise ValueError('Unexpected primary evaluation cohort')
    if a.limit is not None: data=data.head(a.limit)
    aliases=list(MODELS) if a.model=='all' else [a.model]
    strategies=STRATEGIES if a.strategy=='all' else (a.strategy,)
    tags=requests.get('http://localhost:11434/api/tags',timeout=15);tags.raise_for_status()
    installed={m['name']:m['digest'] for m in tags.json()['models']}
    if any(MODELS[m] not in installed for m in aliases): raise ValueError('Requested Ollama model(s) not installed')
    version=requests.get('http://localhost:11434/api/version',timeout=15);version.raise_for_status()
    a.out.mkdir(parents=True,exist_ok=False)
    manifest={'pilot':a.limit is not None,'n_rows':len(data),'temperature':0,'seed':42,'models':{MODELS[m]:installed[MODELS[m]] for m in aliases},'ollama':version.json(),'strategies':list(strategies),'input_sha256':hashlib.sha256(INPUT.read_bytes()).hexdigest(),'prompt_sha256':{s:hashlib.sha256((ROOT/'prompts/qwen'/f'{s}.txt').read_bytes()).hexdigest() for s in strategies}}
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    reports=[]
    for alias in aliases:
        for strategy in strategies:
            run_dir=a.out/f'{alias}_{strategy}';run_dir.mkdir()
            reports.append(evaluate(alias,strategy,data,run_dir))
    pd.DataFrame(reports).to_csv(a.out/'summary.csv',index=False)
    (a.out/'COMPLETE').write_text('complete\n')


if __name__=='__main__': main()
