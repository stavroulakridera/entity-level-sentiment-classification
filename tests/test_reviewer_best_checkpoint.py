import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robustness"))
from reviewer_best_checkpoint import normalize_checkpoint_keys, restore_verified_best


class TestReviewerBestCheckpoint(unittest.TestCase):
    def setUp(self):
        self.tensor = SimpleNamespace(shape=(768,))
        self.expected = {"bert.LayerNorm.weight": self.tensor, "bert.LayerNorm.bias": self.tensor}

    def test_exact_and_legacy_alias(self):
        self.assertEqual(normalize_checkpoint_keys(self.expected, self.expected), self.expected)
        self.assertEqual(normalize_checkpoint_keys({"bert.LayerNorm.gamma": self.tensor,
                         "bert.LayerNorm.beta": self.tensor}, self.expected), self.expected)

    def test_partial_collision_and_shape_rejected(self):
        for state in ({"bert.LayerNorm.gamma": self.tensor},
                      dict(self.expected, **{"bert.LayerNorm.gamma": self.tensor}),
                      dict(self.expected, **{"bert.LayerNorm.bias": SimpleNamespace(shape=(1,))}),
                      dict(self.expected, unexpected=self.tensor)):
            with self.assertRaises(RuntimeError):
                normalize_checkpoint_keys(state, self.expected)

    @patch("reviewer_best_checkpoint.restore_exact")
    def test_dev_verification(self, restore):
        trainer = SimpleNamespace(model=object(), state=SimpleNamespace(best_model_checkpoint="x",
                       best_metric=0.7, log_history=[{"eval_macro_f1":0.6},{"eval_macro_f1":0.7}]),
                       evaluate=lambda: {"eval_macro_f1":0.7})
        restore_verified_best(trainer)
        restore.assert_called_once_with(trainer.model, "x")
        trainer.evaluate = lambda: {"eval_macro_f1":0.6}
        with self.assertRaises(RuntimeError):
            restore_verified_best(trainer)


if __name__ == "__main__":
    unittest.main()
