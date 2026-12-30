"""Evaluate trained state dictionaries on fixed test candidates. No training."""
import argparse
import csv
import importlib
from pathlib import Path
from statistics import mean
import sys

from artifacts import MANIFEST, checkpoint, checkpoint_name, ensure_data
from run_experiment import DATA, ROOT, settings
from summarize import METRICS

MODELS = ("gru4rec", "sasrec", "ssd4rec", "tr-ssd4rec")
CONTROL = "tr-ssd4rec-frozen"
LENGTH_COLUMNS = ("rows_L<=5", "NDCG@10_L<=5", "rows_L>5", "NDCG@10_L>5")
RANK_COLUMNS = ("rank_1", "rank_2-3", "rank_4-10")


def select(dataset, method, seed):
    """Use the public CSV for comparison only, never as a substitute for inference."""
    rows = []
    for name in ("test", "extensions"):
        with (ROOT / f"benchmarks/{name}.csv").open(encoding="utf-8", newline="") as stream:
            rows.extend(csv.DictReader(stream))
    selected = []
    for row in rows:
        ds, model, run = row["dataset"], row["method"], row["seed"]
        if model not in MODELS and not (method == model == CONTROL):
            continue
        if dataset not in ("all", ds):
            continue
        if method not in ("all", model) or seed not in ("all", run):
            continue
        key = checkpoint_name(ds, model, run)
        if key not in MANIFEST["published"]:
            raise ValueError(f"Missing checkpoint in manifest: {key}")
        selected.append(row)
    if not selected:
        raise SystemExit("No matching checkpoint available. Use --list to check coverage.")
    return selected


def slice_scores(predictions, dataset, *, by_length, rank_bands):
    """Aggregate the same test rows as CourseRunner, counting ties against the target."""
    import numpy as np

    ranks = (predictions >= predictions[:, :1]).sum(axis=1)
    scores = {}
    if by_length:
        # SequentialModel.Dataset drops empty histories, then keeps the last history_max events.
        lengths = np.asarray(dataset.data["position"], dtype=np.int64)
        if lengths.shape != ranks.shape or np.any(lengths < 1):
            raise ValueError("Expected one positive history length per prediction.")
        if dataset.model.history_max > 0:
            lengths = np.minimum(lengths, dataset.model.history_max)
        ndcg = (ranks <= 10) / np.log2(ranks + 1)
        for label, mask in (("L<=5", lengths <= 5), ("L>5", lengths > 5)):
            scores["rows_" + label] = int(mask.sum())
            scores["NDCG@10_" + label] = float(ndcg[mask].mean()) if mask.any() else None
    if rank_bands:
        for column, (low, high) in zip(RANK_COLUMNS, ((1, 1), (2, 3), (4, 10))):
            scores[column] = float(((ranks >= low) & (ranks <= high)).mean())
    return scores


def slice_fields(columns, group):
    """Average unrounded metrics across seeds, retaining the shared split size."""
    for column in columns:
        values = [scores[column] for scores in group]
        if column.startswith("rows_"):
            if len(set(values)) != 1:
                raise ValueError(f"Different test counts across seeds for {column}")
            yield str(values[0])
        else:
            yield "NA" if values[0] is None else f"{mean(values):.6f}"


def predict(row, corpus, opts):
    import torch
    from helpers.CourseRunner import CourseRunner
    from helpers.SeqReader import SeqReader

    ds, method, seed = row["dataset"], row["method"], int(row["seed"])
    path = checkpoint(opts.weights, ds, method, seed, opts.offline)
    ref = checkpoint(opts.weights, ds, "ssd4rec", seed, opts.offline) if method == CONTROL else None
    cfg = settings(ds, method, seed, opts.backend, "", reference=ref)
    name = cfg["model_name"]
    cls = getattr(importlib.import_module("models.sequential." + name), name)
    parser = argparse.ArgumentParser(add_help=False)
    SeqReader.parse_data_args(parser)
    CourseRunner.parse_runner_args(parser)
    cls.parse_model_args(parser)
    flags = []
    if ref is not None:
        flags = ["--repeat_reference", str(ref), "--repeat_reference_sha256", cfg["repeat_reference_sha256"]]
    args = parser.parse_args(flags)
    vars(args).update(cfg)
    args.device = torch.device(opts.device)
    args.train, args.buffer, args.max_train_batches = 0, 0, 0
    args.log_file = ""
    args.path = str(opts.data_root)
    if opts.batch_size:
        args.eval_batch_size = opts.batch_size
    elif opts.device == "cpu":
        args.eval_batch_size = min(args.eval_batch_size, 64)
    if corpus is None:
        corpus = SeqReader(args)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = cls(args, corpus)
    model.load_state_dict(state, strict=True)
    model.to(args.device).eval()
    dataset = cls.Dataset(model, corpus, "test")
    runner = CourseRunner(args)
    predictions = runner.predict(dataset)
    if predictions.shape != (len(dataset), 100):
        raise ValueError(f"Unexpected test matrix: {predictions.shape}")
    return corpus, dataset, runner, predictions


def evaluate(row, corpus, opts):
    corpus, dataset, runner, predictions = predict(row, corpus, opts)
    scores = runner.evaluate_method(predictions, [10, 20], ["NDCG", "HR"])
    by_length = getattr(opts, "by_length", False)
    rank_bands = getattr(opts, "rank_bands", False)
    if by_length or rank_bands:
        scores.update(slice_scores(predictions, dataset, by_length=by_length, rank_bands=rank_bands))
    return corpus, scores, len(dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*DATA, "all"], default="grocery")
    parser.add_argument("--method", choices=[*MODELS, CONTROL, "all"], default="all")
    parser.add_argument("--seed", choices=["2024", "2025", "2026", "all"], default="2024")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--backend", choices=["torch", "mamba2"], default="torch")
    parser.add_argument("--weights", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--by-length", action="store_true",
                        help="Report row counts and NDCG@10 for effective histories L<=5 and L>5.")
    parser.add_argument("--rank-bands", action="store_true",
                        help="Report fractions of all test rows ranked 1, 2-3 and 4-10 (sum to HR@10).")
    parser.add_argument("--offline", action="store_true", help="Do not download files.")
    parser.add_argument("--list", action="store_true", help="List released files, then exit.")
    opts = parser.parse_args()
    if opts.list:
        print("Published checkpoints:", len(MANIFEST["published"]))
        print(*MANIFEST["published"], sep="\n")
        return
    if opts.threads < 1 or (opts.batch_size is not None and opts.batch_size < 1):
        parser.error("Batch size and thread count must be positive.")
    if opts.backend == "mamba2" and opts.device != "cuda":
        parser.error("mamba2 requires --device cuda")
    rows = select(opts.dataset, opts.method, opts.seed)
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    torch.set_num_threads(opts.threads)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if opts.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available")
    prev, corpus, grouped = None, None, {}
    columns = (LENGTH_COLUMNS if opts.by_length else ()) + (RANK_COLUMNS if opts.rank_bands else ())
    print("dataset", "method", "seed", "rows", *METRICS, "delta_NDCG@10_vs_record", *columns, sep="\t")
    for row in rows:
        ds, method, seed = row["dataset"], row["method"], row["seed"]
        if ds != prev:
            ensure_data(opts.data_root, ds, opts.offline)
            prev, corpus = ds, None
        corpus, scores, size = evaluate(row, corpus, opts)
        grouped.setdefault((ds, method), []).append(scores)
        delta = scores["NDCG@10"] - float(row["NDCG@10"])
        print(ds, method, seed, size, *(f"{scores[k]:.6f}" for k in METRICS),
              f"{delta:+.8f}", *slice_fields(columns, [scores]), sep="\t", flush=True)
    for (ds, method), group in grouped.items():
        if len(group) == 3:
            print(ds, method, "mean", "3 seeds",
                  *(f"{mean(s[k] for s in group):.6f}" for k in METRICS),
                  *(["-"] if columns else []), *slice_fields(columns, group), sep="\t")


if __name__ == "__main__":
    main()
