import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.evaluation.reviewer_group_report import SEEDS, LABELS, load_predictions, summarize, cluster_bootstrap


class TestReviewerReport(unittest.TestCase):
    def setUp(self):
        self.ref=pd.DataFrame({'Tweet_ID':['1','1','2','3'],'Entity':['a','b','c','d'],'Tweet':['t','u','v','w'],'True_Label':LABELS})
        self.perfect=np.tile(LABELS,(5,1))
        self.bad=np.tile(np.roll(LABELS,1),(5,1))

    def test_strict_seeds_and_row_alignment(self):
        df=pd.concat([self.ref.assign(Seed=s,Predicted_Label=LABELS) for s in SEEDS])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'p.csv';df.to_csv(p,index=False)
            np.testing.assert_array_equal(load_predictions(p,self.ref),self.perfect)
            df.iloc[:-1].to_csv(p,index=False)
            with self.assertRaises(ValueError): load_predictions(p,self.ref)
            df.iloc[0,2]='wrong cohort';df.to_csv(p,index=False)
            with self.assertRaises(AssertionError): load_predictions(p,self.ref)

    def test_cluster_bootstrap_paired(self):
        rows,pairs=cluster_bootstrap(self.ref,{'perfect':self.perfect,'copy':self.perfect,'bad':self.bad},50,123)
        self.assertEqual(len(rows),6)
        self.assertEqual(len(pairs),6)
        self.assertEqual(rows[0]['N_groups'],3)
        for r in pairs[:2]:
            self.assertEqual((r['Delta'],r['CI_low'],r['CI_high']),(0,0,0))
        self.assertEqual(rows[0]['Estimate'],1)
        self.assertEqual(rows[4]['Estimate'],0)
        self.assertEqual(cluster_bootstrap(self.ref,{'perfect':self.perfect,'copy':self.perfect,'bad':self.bad},50,123),(rows,pairs))

    def test_metrics(self):
        rows,classes=summarize('DNN',self.ref.True_Label,self.perfect)
        self.assertEqual(len(rows),5)
        self.assertEqual(len(classes),20)
        self.assertTrue(all(r['Macro_F1']==1 for r in rows))


if __name__=='__main__': unittest.main()
