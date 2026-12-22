import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import requests
from src.genai import reviewer_shared_prompt_grid as grid


class TestReviewerSharedGrid(unittest.TestCase):
    def test_strategies_render(self):
        for s in grid.STRATEGIES:
            prompt=grid.prompt_for(s,'ENTITY_TEST','TEXT_TEST')
            self.assertIn('ENTITY_TEST',prompt)
            self.assertIn('TEXT_TEST',prompt)
            self.assertNotIn('{tweet}',prompt)

    def test_invalid_is_error_and_network_failure_does_not_complete(self):
        data=pd.DataFrame({'Tweet_ID':['1','2'],'Entity':['a','b'],'Tweet':['t','u'],'Sentiment':['Positive','Neutral']})
        with tempfile.TemporaryDirectory() as d:
            directory=Path(d)
            with patch.object(grid,'inference',side_effect=['Positive','not a label']):
                result=grid.evaluate('llama','zero_shot',data,directory)
            self.assertEqual(result['Accuracy'],.5)
            self.assertEqual(result['Valid_Output_Rate'],.5)
            self.assertTrue((directory/'COMPLETE').exists())
        with tempfile.TemporaryDirectory() as d:
            directory=Path(d)
            with patch.object(grid,'inference',side_effect=requests.Timeout):
                with self.assertRaises(requests.Timeout): grid.evaluate('llama','few_shot',data,directory)
            self.assertFalse((directory/'COMPLETE').exists())


if __name__=='__main__': unittest.main()
