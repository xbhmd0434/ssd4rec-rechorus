"""Preview or run the ReChorus comparisons reported in the course study."""
import argparse
import csv
import hashlib
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = {"grocery": "Grocery_and_Gourmet_Food", "ml1m": "ML_1MTOPK"}
MODELS = {"ssd4rec": "SSD4Rec", "gru4rec": "GRU4Rec", "sasrec": "SASRec",
          "continue": "SSD4Rec", "v1": "SSD4RecRepeat", "token": "SSD4RecRepeatToken"}


def summarize(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = ["NDCG@10", "HR@10", "NDCG@20", "HR@20"]
    for ds in DATA:
        print(ds, *keys, "epochs", sep="\t")
        by_method = {}
        for name in sorted({r["method"] for r in rows if r["dataset"] == ds}):
            runs = sorted((r for r in rows if (r["dataset"], r["method"]) == (ds, name)),
                          key=lambda r: int(r["seed"]))
            if [int(r["seed"]) for r in runs] != [2024, 2025, 2026]:
                raise ValueError(f"Unexpected seed coverage: {ds} {name}")
            by_method[name] = [float(r[keys[0]]) for r in runs]
            print(name, *(f"{statistics.mean(float(r[k]) for r in runs):.6f}" for k in keys),
                  sum(int(r["epochs"]) for r in runs), sep="\t")
        for ref in ("ssd4rec", "continue"):
            a, b = by_method["token"], by_method[ref]
            print(f"token vs {ref}: {100*(statistics.mean(a)/statistics.mean(b)-1):+.2f}%, "
                  f"wins {sum(i > j for i, j in zip(a,b))}/3")


def command(dataset, method, seed, backend, gpu, execute):
    ml = dataset == "ml1m"
    phase2 = method in ("continue", "v1", "token")
    out = ROOT / "results" / backend / dataset / str(seed)
    cfg = dict(model_name=MODELS[method], dataset=DATA[dataset], random_seed=seed,
               gpu=gpu, epoch=40 if phase2 else 200, early_stop=8 if phase2 else 10,
               batch_size=128, eval_batch_size=128, history_max=100 if ml else 50,
               emb_size=64, num_workers=0, lr=0.0003, dropout=0.2, l2=0,
               mode="final", output_dir=out / method)
    if method == "gru4rec":
        cfg.update(lr=0.001, hidden_size=100, dropout=0, l2=1e-6 if ml else 1e-4)
    elif method == "sasrec":
        cfg.update(num_heads=1, num_layers=1, l2=1e-6, lr=0.0003 if ml else 0.0001,
                   dropout=0.4 if ml else 0.2)
    else:
        cfg.update(num_layers=2 if ml else 1, norm_embedding=int(ml),
                   ssd_backend=backend, ssd_triton_precision="tf32x3")
    if phase2:
        checkpoint = out / "ssd4rec" / "best.pt"
        if not checkpoint.is_file() and execute:
            raise SystemExit("Run ssd4rec with this dataset, backend and seed first.")
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint.is_file() else "PREVIEW"
        cfg.update(warm_start=checkpoint, warm_start_sha256=digest)
        if method in ("v1", "token"):
            cfg.update(repeat_reference=checkpoint, repeat_reference_sha256=digest,
                       temporal_gate="dynamic", temporal_use_distance=0, recent_k=5)
        if method == "token":
            cfg.update(repeat_token_enable=1, repeat_gate_mode="token_plus_v1",
                       repeat_token_target="mask", window_mode="fixed", window_min_history=0)
    if execute and cfg["output_dir"].exists():
        raise SystemExit(f"Output exists. Review it before retrying: {cfg['output_dir']}")
    runner = "run_repeat_token.py" if phase2 else "run_course.py"
    return [sys.executable, "-B", str(ROOT / "src" / runner),
            *(x for k, v in cfg.items() for x in ("--"+k, str(v)))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATA, default="grocery")
    p.add_argument("--method", choices=MODELS, default="ssd4rec")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--backend", choices=("torch", "mamba2"), default="mamba2")
    p.add_argument("--gpu", default="0", help="Use an empty string with --backend torch for CPU.")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true", help="Run one training job. Default: preview only.")
    action.add_argument("--summary", action="store_true", help="Recompute metrics from the published CSV.")
    a = p.parse_args()
    if a.summary:
        return summarize(ROOT / "benchmarks" / "test.csv")
    cmd = command(a.dataset, a.method, a.seed, a.backend, a.gpu, a.run)
    print(shlex.join(cmd), flush=True)
    if a.run:
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
