"""Small synthetic fixtures for plotting only; not experimental results."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from src.visualization.generate_figures import (
    FIGURES, CONTROL, GROUP, ML, LABELS, SEEDS, controlled_data
)


def write(root, path, rows):
    p = root/path
    p.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(p,index=False)


class TestManuscriptFigures(unittest.TestCase):
    def test_all_figures(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root/"figures"
            out.mkdir()
            labels = ["<0.50","0.50-<0.70","0.70-<0.80","0.80-<0.90",">=0.90"]
            write(root,"reviewer1/overlap_similarity_bins.csv",
                  [{"similarity_bin":x,"pairs":1,"percent":20} for x in labels])
            for directory, models in [
                ("controlled_overlap",CONTROL[:4]),
                ("reviewer1/controlled_overlap_dnn",["DNN"]),
                ("reviewer1/controlled_overlap_bert",["BERT-base"]),
                ("reviewer1/controlled_overlap_roberta",["RoBERTa-base"])]:
                rows, intervals = [], []
                for model in models:
                    for condition, seeds, value in [("full",[42],.8),("purged",[42],.4),("matched_random_removal",SEEDS,.8)]:
                        rows += [dict(model=model,condition=condition,seed=seed,macro_f1=value) for seed in seeds]
                    intervals.append(dict(model=model,contrast="matched_control_mean_minus_purged",delta=.4,ci_low=.3,ci_high=.5))
                write(root,f"{directory}/metrics.csv",rows)
                write(root,f"{directory}/paired_bootstrap.csv",intervals)
            for x in ("naive_bayes_entity","logistic_regression_entity","linear_svm_entity","sgd_entity","random_forest_entity","qwen_few_shot","group_qwen_few_shot"):
                write(root,f"tables/{x}_results.csv",[{"Macro F1":.6}])
            for x in ("dnn","cnn","bert","roberta"):
                for stem in (f"{x}_entity_5seeds",f"group_{x}_entity{'_groupaware' if x in ('dnn','cnn') else ''}_5seeds"):
                    write(root,f"tables/{stem}_results.csv",[{"Seed":s,"Macro F1":.6} for s in SEEDS])
            group_rows = []
            paired = []
            folds = []
            for model in ML:
                for seed in ({42} if model in ("MNB","LR") else SEEDS):
                    group_rows.append(dict(protocol="group_disjoint",partition=42,model=model,input="Entity+Tweet",training_seed=seed,macro_f1=.5))
                for seed in SEEDS:
                    paired.append(dict(model=model,partition=seed,delta=.1,**{"Tweet-only":.4,"Entity+Tweet":.5}))
                for fold in range(1,6):
                    for rep,value in [("Tweet-only",.5),("Entity+Tweet",.4)]:
                        folds.append(dict(model=model,fold=fold,input=rep,macro_f1=value))
            write(root,"group_ml/metrics.csv",group_rows)
            write(root,"group_ml/entity_conditioning_differences.csv",paired)
            write(root,"reviewer2/entity_disjoint_ml/fold_metrics.csv",folds)
            confusion = []
            for model in ("Linear SVM","DNN","BERT","Qwen2.5 3B / Few-shot"):
                for seed in (SEEDS if model in ("DNN","BERT") else {"single"}):
                    for actual in LABELS:
                        for predicted in LABELS+("__INVALID__",):
                            confusion.append(dict(Protocol="standard",Model=model,Condition="Entity+Tweet",Seed=seed,
                                                  Actual=actual,Predicted=predicted,Count=250 if actual==predicted else 0))
            write(root,"derived/confusion_counts.csv",confusion)
            write(root,"group_statistics/frozen_model_cluster_ci.csv",[
                dict(model=x,metric="macro_f1",estimate=.5,lo=.4,hi=.6)
                for x in ("Linear SVM","DNN","1D CNN","Qwen2.5 3B Few-shot")])
            for render in FIGURES.values():
                render(root,out)
            self.assertEqual(len(list(out.glob("*.pdf"))),7)
            for p in out.glob("*.pdf"):
                self.assertGreater(p.stat().st_size,1000)
            # Refuse a missing or incomplete controlled Transformer output.
            (root/"reviewer1/controlled_overlap_bert/metrics.csv").unlink()
            with self.assertRaises(FileNotFoundError):
                controlled_data(root)
