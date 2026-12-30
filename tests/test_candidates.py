"""Candidate parsing must preserve Grocery duplicates and reject malformed input."""
import json
from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils.utils import eval_list_columns


class CandidateTests(unittest.TestCase):
    def test_preserves_order_duplicates_and_other_columns(self):
        expected = [3, 2, 3] * 33
        frame = pd.DataFrame({"neg_items": [json.dumps(expected)], "title": ["1+2"]})
        result = eval_list_columns(frame)
        self.assertEqual(result["neg_items"][0], expected)
        self.assertEqual(result["title"][0], "1+2")
        self.assertEqual(eval_list_columns(result)["neg_items"][0], expected)

    def test_rejects_non_lists_invalid_ids_and_expressions(self):
        for value in ["[1] * 99", "null", "[]", "[1]", None, "1", "{}"] + [
            json.dumps([1] * 98 + [item]) for item in (0, -1, True, 1.1, "2", 2**63)
        ]:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "neg_items"):
                eval_list_columns(pd.DataFrame({"neg_items": [value]}))

    def test_training_rows_have_no_candidate_column(self):
        frame = pd.DataFrame({"item_id": [1, 2], "tag": ["A", "B"]})
        pd.testing.assert_frame_equal(eval_list_columns(frame.copy()), frame)
