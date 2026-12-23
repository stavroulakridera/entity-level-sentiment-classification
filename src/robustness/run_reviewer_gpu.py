"""Run each native-pair seed separately, retain validated results across sessions."""
import argparse
import os
import subprocess
import sys
import shutil
from pathlib import Path
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, matthews_corrcoef

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (42, 52, 62, 72, 82)
METRICS = ("Accuracy", "Macro F1", "Balanced Accuracy", "MCC")
KEYS = ["Tweet_ID", "Entity", "Tweet", "True_Label"]
LABELS = ["Negative", "Neutral", "Positive", "Irrelevant"]

def validate(directory, stem, seed, reference):
    results = pd.read_csv(directory / f"{stem}_results.csv")
    preds = pd.read_csv(directory / f"{stem}_predictions.csv", dtype={"Tweet_ID":"string"})
    assert len(results) == 1 and int(results.Seed.iloc[0]) == seed
    assert len(preds) == len(reference) == 6865 and set(preds.Seed) == {seed}
    pd.testing.assert_frame_equal(preds[KEYS].reset_index(drop=True), reference[KEYS].reset_index(drop=True), check_dtype=False)
    assert preds.Predicted_Label.isin(LABELS).all()
    y, p = preds.True_Label, preds.Predicted_Label
    measured = (accuracy_score(y,p), f1_score(y,p,labels=LABELS,average="macro"), balanced_accuracy_score(y,p), matthews_corrcoef(y,p))
    for metric, value in zip(METRICS,measured):
        if abs(float(results[metric].iloc[0])-value) > 1e-8:
            raise ValueError(f"{metric} mismatch: {directory}")
    return results,preds

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--persistent-root",type=Path,required=True)
    parser.add_argument("--model",choices=("bert","roberta","all"),default="all")
    parser.add_argument("--prune-completed-checkpoints", action="store_true", help="Remove only completed seed checkpoints after validating persisted results.")
    parser.add_argument('--seeds', type=int, nargs='+', choices=SEEDS, default=list(SEEDS))
    args=parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Seeds must be unique')
    seeds = sorted(args.seeds)
    if not (torch.cuda.is_available() or torch.backends.mps.is_available()):
        raise RuntimeError("No CUDA or MPS GPU detected. Refusing the long CPU run.")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=ROOT,text=True).strip():
        raise RuntimeError("Tracked source changes detected. Commit them first.")
    output=args.persistent_root.resolve()/commit
    output.mkdir(parents=True,exist_ok=True)
    reference=pd.read_csv(ROOT/"data/group_disjoint/group_test.csv",dtype={"Tweet_ID":"string"}).rename(columns={"Sentiment":"True_Label"})
    models=("bert","roberta") if args.model=="all" else (args.model,)
    for model in models:
        stem=f"group_{model}_entity_5seeds"
        results,preds=[],[]
        for seed in seeds:
            unit=output/model/f"seed_{seed}"
            unit.mkdir(parents=True,exist_ok=True)
            if not (unit/"COMPLETE").exists():
                env=dict(os.environ,REVIEWER_SEEDS=str(seed),REVIEWER_RESUME="1",REVIEWER_CHECKPOINT_ROOT=str(output/"checkpoints"),
                         REVIEWER_VERIFIED_BEST_DIR=str(unit))
                subprocess.run([sys.executable,str(ROOT/"src/robustness"/f"group_{model}_entity_5seeds.py")],cwd=ROOT,env=env,check=True)
                for suffix in ("results","predictions","summary"):
                    name=f"{stem}_{suffix}.csv"
                    shutil.copy2(ROOT/"results/tables"/name,unit/name)
                validate(unit,stem,seed,reference)
                (unit/"COMPLETE").write_text("validated\n")
            a,b=validate(unit,stem,seed,reference)
            results.append(a); preds.append(b)
            if args.prune_completed_checkpoints:
                own_checkpoint = output/"checkpoints"/f"group_{model}_checkpoints"/f"seed_{seed}"
                if own_checkpoint.is_dir():
                    shutil.rmtree(own_checkpoint)
        df=pd.concat(results,ignore_index=True)
        predictions=pd.concat(preds,ignore_index=True)
        summary=pd.DataFrame({"Metric":METRICS,"Mean":[df[m].mean() for m in METRICS],"Std":[df[m].std(ddof=1) for m in METRICS]})
        final=output/("tables" if tuple(seeds) == SEEDS else "partial_tables")
        final.mkdir(exist_ok=True)
        df.to_csv(final/f"{stem}_results.csv",index=False)
        predictions.to_csv(final/f"{stem}_predictions.csv",index=False)
        summary.to_csv(final/f"{stem}_summary.csv",index=False)
        print(model,commit,summary.to_string(index=False),flush=True)

if __name__=="__main__":
    main()
