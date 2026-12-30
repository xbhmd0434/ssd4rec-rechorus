"""Offline checks for the optional test diagnostics. No model or data downloads."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate
from paired_ci import matched_scores, paired_interval


class PairedTests(unittest.TestCase):
    def test_seed_average_precedes_resampling(self):
        np.testing.assert_allclose(paired_interval([[0.1, -0.2], [-0.1, 0.2]]), [0, 0, 0])
        np.testing.assert_allclose(paired_interval([[0.1, 0.1]]), [0.1, 0.1, 0.1])

    def test_only_matched_unique_users_and_candidates(self):
        ids = np.array([[1, 21, 22], [2, 31, 32]])
        scores = np.array([[0.5, 0.5], [1.0, 0.0]])
        values, = matched_scores([(ids, scores)])
        np.testing.assert_allclose(values, [1/np.log2(3), 1.0])
        with self.assertRaisesRegex(ValueError, "differ"):
            list(matched_scores([(ids, scores), (ids[::-1], scores)]))
        with self.assertRaisesRegex(ValueError, "one row"):
            list(matched_scores([(ids[[0, 0]], scores)]))


class SliceTests(unittest.TestCase):
    def setUp(self):
        self.dataset = SimpleNamespace(data={"position": [1, 5, 6, 50, 5, 6]},
                                       model=SimpleNamespace(history_max=50))
        self.ranks = np.array([1, 2, 3, 4, 10, 11])
        # Tied negatives, including repeated scores, must rank ahead of the positive.
        self.predictions = (np.arange(100) < self.ranks[:, None]).astype(float)

    def test_lengths_and_rank_bands_recover_overall_metrics(self):
        scores = evaluate.slice_scores(self.predictions, self.dataset, by_length=True, rank_bands=True)
        ndcg = (self.ranks <= 10) / np.log2(self.ranks + 1)
        self.assertEqual([scores["rows_L<=5"], scores["rows_L>5"]], [3, 3])
        self.assertAlmostEqual(scores["NDCG@10_L<=5"], ndcg[[0, 1, 4]].mean())
        self.assertAlmostEqual(scores["NDCG@10_L>5"], ndcg[[2, 3, 5]].mean())
        weighted = sum(scores["rows_" + s] * scores["NDCG@10_" + s] for s in ("L<=5", "L>5"))
        self.assertAlmostEqual(weighted / len(ndcg), ndcg.mean())
        bands = [scores[k] for k in evaluate.RANK_COLUMNS]
        self.assertEqual(bands, [1/6, 2/6, 2/6])
        self.assertAlmostEqual(sum(bands), (self.ranks <= 10).mean())

    def test_truncation_empty_group_and_unlimited_history(self):
        self.dataset.model.history_max = 5
        scores = evaluate.slice_scores(self.predictions, self.dataset, by_length=True, rank_bands=False)
        self.assertEqual(tuple(scores), evaluate.LENGTH_COLUMNS)
        self.assertEqual(scores["rows_L<=5"], 6)
        self.assertEqual(list(evaluate.slice_fields(evaluate.LENGTH_COLUMNS, [scores] * 3))[-2:], ["0", "NA"])
        self.dataset.model.history_max = 0
        scores = evaluate.slice_scores(self.predictions, self.dataset, by_length=True, rank_bands=False)
        self.assertEqual(scores["rows_L>5"], 3)

    def test_misaligned_rows_and_inconsistent_seed_counts_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "history length"):
            evaluate.slice_scores(self.predictions[:-1], self.dataset, by_length=True, rank_bands=False)
        with self.assertRaisesRegex(ValueError, "test counts"):
            list(evaluate.slice_fields(("rows_L>5",), [{"rows_L>5": 3}, {"rows_L>5": 4}]))

    def test_seed_mean_before_rounding(self):
        group = [{"rows_L>5": 7, "NDCG@10_L>5": x} for x in (0.2000004, 0.3000004, 0.4000014)]
        self.assertEqual(list(evaluate.slice_fields(evaluate.LENGTH_COLUMNS[2:], group)), ["7", "0.300001"])

    def test_cli_default_and_optional_columns(self):
        rows = [dict(dataset="grocery", method="ssd4rec", seed=str(seed), **{"NDCG@10": "0"})
                for seed in (2024, 2025, 2026)]

        def mock_eval(row, corpus, opts):
            scores = dict.fromkeys(evaluate.METRICS, 0.0)
            scores.update(evaluate.slice_scores(self.predictions, self.dataset,
                                                by_length=opts.by_length, rank_bands=opts.rank_bands))
            return self.dataset, scores, len(self.predictions)

        for flags in ([], ["--by-length"], ["--rank-bands"], ["--by-length", "--rank-bands"]):
            output = StringIO()
            with (
                patch.object(sys, "argv", ["evaluate.py", "--seed", "all", *flags]),
                patch.object(sys, "path", list(sys.path)),
                patch.dict(sys.modules, {"torch": MagicMock()}),
                patch.object(evaluate, "select", return_value=rows),
                patch.object(evaluate, "ensure_data"),
                patch.object(evaluate, "evaluate", side_effect=mock_eval) as run,
                redirect_stdout(output),
            ):
                evaluate.main()
            self.assertEqual(run.call_count, 3)
            header, *results = [line.split("\t") for line in output.getvalue().splitlines()]
            self.assertEqual(len(results), 4)
            self.assertEqual(results[-1][2:4], ["mean", "3 seeds"])
            self.assertIn("NDCG@10", header)
            self.assertEqual("rows_L>5" in header, "--by-length" in flags)
            self.assertEqual("rank_1" in header, "--rank-bands" in flags)
            if flags:
                self.assertTrue(all(len(row) == len(header) for row in results))
                self.assertEqual(results[-1][9:], results[0][9:])
            else:
                self.assertEqual(len(header), 9)
                self.assertEqual(len(results[-1]), 8)


if __name__ == "__main__":
    unittest.main()
