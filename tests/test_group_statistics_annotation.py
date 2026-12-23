import unittest
import numpy as np
import pandas as pd
from src.statistical_evaluation.paired_group_statistics import frozen_comparison, holm
from src.evaluation.human_annotation_agreement import agreement
from src.robustness.group_ml_evaluation import alternative_corpus


class TestGroupStatisticsAndAnnotation(unittest.TestCase):
    def test_paired_statistics(self):
        ref = pd.DataFrame({"Tweet_ID": [1, 1, 2, 2], "Sentiment": ["Irrelevant","Negative","Neutral","Positive"]})
        pred = np.arange(4)[None, :]
        ci, pairs = frozen_comparison(ref, {"a": np.repeat(pred,5,axis=0), "b": pred}, bootstrap_n=30, permutations=100)
        self.assertTrue(np.allclose(pairs.estimate, 0))
        self.assertTrue(np.allclose(pairs.lo, 0))
        self.assertEqual(pairs.loc[pairs.metric=="accuracy","p_holm"].iloc[0],1)
        np.testing.assert_allclose(holm([.03,.01,.04]), [.06,.03,.06])

    def test_annotation(self):
        labels = ["Negative","Neutral","Positive","Irrelevant"] * 50
        key = pd.DataFrame({"Item_ID": np.arange(200), "Original_Label": labels})
        sheet = pd.DataFrame({"Item_ID": np.arange(200), "Annotator_1_Label": labels, "Annotator_2_Label": labels})
        self.assertEqual(agreement(sheet,key)["cohens_kappa"],1.)
        sheet.loc[0,"Annotator_2_Label"] = ""
        with self.assertRaises(ValueError):
            agreement(sheet,key)

    def test_dedup(self):
        raw = pd.DataFrame({"Tweet_ID":[1,2,3,4], "Tweet":["a","a","a","b"],
                            "Entity":["X","Y","X","X"], "Sentiment":["Neutral","Negative","Positive","Negative"]})
        old, alt, diagnostic = alternative_corpus(raw, pd.DataFrame({"Tweet":["b"]}))
        self.assertEqual(len(old),1)
        self.assertEqual(len(alt),2)
        self.assertEqual(diagnostic["pair_conflicts"],1)
