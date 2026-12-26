"""Recompute the published three-seed comparisons using the standard library."""
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("NDCG@10", "HR@10", "NDCG@20", "HR@20")
SEEDS = [2024, 2025, 2026]


def read_runs(path, group):
    grouped = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["dataset"], row[group])
            grouped.setdefault(key, []).append(row)
    if not grouped:
        raise ValueError(f"No records in {path}")
    for key, rows in grouped.items():
        rows.sort(key=lambda row: int(row["seed"]))
        if [int(row["seed"]) for row in rows] != SEEDS:
            raise ValueError(f"Missing or duplicate seeds for {key}")
    return grouped


def summarize(path, group):
    runs = read_runs(path, group)
    test = group == "method"
    for dataset in sorted({ds for ds, _ in runs}):
        print(dataset, group, *METRICS, *(["epochs"] if test else []), sep="\t")
        for (ds, name), rows in runs.items():
            if ds != dataset:
                continue
            averages = [f"{mean(float(row[k]) for row in rows):.6f}" for k in METRICS]
            epochs = [sum(int(row["epochs"]) for row in rows)] if test else []
            print(ds, name, *averages, *epochs, sep="\t")
        if test:
            scores = [float(row["NDCG@10"]) for row in runs[dataset, "tr-ssd4rec"]]
            for ref in ("ssd4rec", "ssd4rec-continue", "tr-ssd4rec-frozen"):
                baseline = [float(row["NDCG@10"]) for row in runs[dataset, ref]]
                gain = 100 * (mean(scores) / mean(baseline) - 1)
                wins = sum(a > b for a, b in zip(scores, baseline))
                print(f"TR-SSD4Rec vs {ref}: NDCG@10 {gain:+.2f}%, wins {wins}/{len(SEEDS)}")
        print()


def extensions(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    print("Extension tests (one seed, 2024)")
    print("dataset", "method", *METRICS, sep="\t")
    for ds in ("beauty", "kuairand"):
        group = [r for r in rows if r["dataset"] == ds and r["seed"] == "2024"]
        scores = {r["method"]: float(r["NDCG@10"]) for r in group}
        if len(group) != 3 or set(scores) != {"ssd4rec", "tr-ssd4rec", "tr-ssd4rec-frozen"}:
            raise ValueError(f"Incomplete extension records: {ds}")
        for r in group:
            print(ds, r["method"], *(f"{float(r[k]):.6f}" for k in METRICS), sep="\t")
        print(f"TR-SSD4Rec vs ssd4rec: NDCG@10 {100*(scores['tr-ssd4rec']/scores['ssd4rec']-1):+.2f}%")
    print()


if __name__ == "__main__":
    print("Test results")
    summarize(ROOT / "benchmarks" / "test.csv", "method")
    extensions(ROOT / "benchmarks" / "extensions.csv")
    print("Validation only")
    summarize(ROOT / "benchmarks" / "validation.csv", "variant")
