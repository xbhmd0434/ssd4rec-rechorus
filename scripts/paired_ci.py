"""Paired NDCG@10 intervals for Grocery, which has one test observation per user."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from evaluate import CONTROL, ROOT, ensure_data, predict, select
from summarize import SEEDS


def paired_interval(differences):
    """Keep both methods and every seed together in each user draw."""
    values = np.asarray(differences, dtype=float)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite per-seed, per-user NDCG differences")
    delta = values.mean(axis=0)
    rng = np.random.default_rng(20261224)
    draws = np.concatenate([rng.choice(delta, size=(50, len(delta))).mean(axis=1) for _ in range(200)])
    low, high = np.quantile(draws, [0.025, 0.975])
    return delta.mean(), low, high


def matched_scores(records):
    """Check target and every negative position before comparing two predictions."""
    reference = None
    for ids, predictions in records:
        if len(ids) != len(np.unique(ids[:, 0])):
            raise ValueError("Grocery requires exactly one row per user")
        if reference is None:
            reference = ids
        elif not np.array_equal(ids, reference):
            raise ValueError("User, target or negative candidates differ across runs")
        if predictions.shape != (len(ids), ids.shape[1] - 1) or not np.isfinite(predictions).all():
            raise ValueError("Invalid candidate scores")
        ranks = (predictions >= predictions[:, :1]).sum(axis=1)
        yield (ranks <= 10) / np.log2(1 + ranks)


def released(opts):
    import torch
    sys.path.insert(0, str(ROOT / "src"))
    torch.set_num_threads(2)
    ensure_data(opts.data_root, "grocery", opts.offline)
    corpus = None
    for seed in SEEDS:
        for method in ("tr-ssd4rec", CONTROL):
            row, = select("grocery", method, str(seed))
            corpus, dataset, _, predictions = predict(row, corpus, opts)
            data = dataset.data
            ids = np.column_stack((data["user_id"], data["item_id"], data["neg_items"]))
            yield ids, predictions


def from_runs(paths):
    configs = [json.loads((path / "config.json").read_bytes()) for path in paths]
    if any(c["dataset"] != "Grocery_and_Gourmet_Food" for c in configs) or (
        configs[0]["random_seed"] != configs[1]["random_seed"]
    ):
        raise ValueError("Local runs must use Grocery and the same training seed")
    for path in paths:
        with np.load(path / "test_predictions.npz", allow_pickle=False) as archive:
            ids = np.column_stack((archive["user_id"], archive["item_id"], archive["neg_items"]))
            yield ids, archive["predictions"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs=2, metavar=("LEFT", "RIGHT"),
                        help="Compare two local Grocery run directories (same seed), left minus right.")
    parser.add_argument("--weights", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--offline", action="store_true")
    parser.set_defaults(backend="torch", device="cpu", batch_size=None)
    opts = parser.parse_args()
    records = from_runs(opts.runs) if opts.runs else released(opts)
    scores = list(matched_scores(records))
    differences = [a - b for a, b in zip(scores[::2], scores[1::2])]
    estimate, low, high = paired_interval(differences)
    comparison = "left - right" if opts.runs else "dynamic - frozen"
    print(f"Grocery {comparison}, users={len(scores[0])}, paired runs={len(differences)}")
    print(f"NDCG@10 delta={estimate:+.6f}, paired bootstrap 95% CI=[{low:+.6f}, {high:+.6f}]")


if __name__ == "__main__":
    main()
