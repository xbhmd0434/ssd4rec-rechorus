"""Preview or run one SSD4Rec baseline, continuation, ablation or validation study."""
import argparse
import hashlib
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = {"grocery": "Grocery_and_Gourmet_Food", "ml1m": "ML_1MTOPK",
        "beauty": "Beauty", "kuairand": "KuaiRand"}
EXTENSIONS = ("beauty", "kuairand")
BASELINES = {"gru4rec": "GRU4Rec", "sasrec": "SASRec", "ssd4rec": "SSD4Rec"}
# Each second-stage method starts from the same seed's SSD4Rec checkpoint.
FINETUNING = {
    "ssd4rec-continue": "SSD4Rec",
    "mlp-gate": "SSD4RecGated",
    "positive-gate": "TRSSD4Rec",
    "repeat-gate": "SSD4RecRepeat",
    "weighted-positive": "TRSSD4Rec",
    "tr-ssd4rec-frozen": "TRSSD4Rec",
    "tr-ssd4rec": "TRSSD4Rec",
}
MODELS = BASELINES | FINETUNING
# Accept the original report's short labels without exposing them as new runs.
ALIASES = {"continue": "ssd4rec-continue", "v1": "repeat-gate", "token": "tr-ssd4rec-frozen"}
# (window width, minimum history). k5_aux also changed the loss and is not a window comparison.
VALIDATION_WINDOWS = {"k3": (3, 0), "k5": (5, 0), "k7": (7, 0), "k5_t12": (5, 12)}


def canonical_method(value):
    return ALIASES.get(value, value)


def settings(dataset, method, seed, backend, gpu, execute=False, reference=None, *, validation_variant=None):
    ml = dataset == "ml1m"
    phase2 = method in FINETUNING
    out = ROOT / "results" / backend / dataset / str(seed)
    model = MODELS[method]
    cfg = dict(model_name=model, dataset=DATA[dataset], random_seed=seed,
               gpu=gpu, epoch=40 if phase2 else 200, early_stop=8 if phase2 else 10,
               batch_size=128, eval_batch_size=128, history_max=100 if ml else 50,
               emb_size=64, num_workers=0, lr=0.0003, dropout=0.2, l2=0,
               mode="final", output_dir=out / method)
    if validation_variant is not None:
        if not ml or method != "tr-ssd4rec-frozen" or validation_variant not in VALIDATION_WINDOWS:
            raise SystemExit("Window validation requires --dataset ml1m --method tr-ssd4rec-frozen "
                             "and --validation-variant k3, k5, k7 or k5_t12. k5_aux uses an auxiliary loss.")
        cfg.update(mode="tune", output_dir=out / "validation" / validation_variant)
    if execute and cfg["output_dir"].exists():
        raise SystemExit(f"Output exists. Review it before retrying: {cfg['output_dir']}")
    if method == "gru4rec":
        cfg.update(lr=0.001, hidden_size=100, dropout=0, l2=1e-6 if ml else 1e-4)
    elif method == "sasrec":
        cfg.update(num_heads=1, num_layers=1, l2=1e-6, lr=0.0003 if ml else 0.0001,
                   dropout=0.4 if ml else 0.2)
    else:
        cfg.update(num_layers=2 if ml else 1, norm_embedding=int(ml),
                   ssd_backend=backend, ssd_triton_precision="tf32x3")
    if dataset in EXTENSIONS:
        if method not in ("ssd4rec", "tr-ssd4rec", "tr-ssd4rec-frozen"):
            raise SystemExit("The extension study covers SSD4Rec and both TR variants.")
        kuai = dataset == "kuairand"
        cfg.update(emb_size=256, batch_size=1024, eval_batch_size=512, maskratio=0.2,
                   norm_embedding=int(kuai), num_layers=2 if kuai else 1,
                   lr=0.0003 if phase2 else 0.001, dropout=0.2 if kuai else 0.4)
    if phase2:
        checkpoint = reference or out / "ssd4rec" / "best.pt"
        if execute and not checkpoint.is_file():
            raise SystemExit("Run ssd4rec with this dataset, backend and seed first.")
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint.is_file() else "PREVIEW"
        cfg.update(warm_start=checkpoint, warm_start_sha256=digest)
        if model != "SSD4Rec":
            cfg.update(temporal_gate="dynamic", temporal_use_distance=0, recent_k=5)
        if method == "tr-ssd4rec":
            cfg.update(reference_mode="dynamic_detach")
        elif model in ("SSD4RecRepeat", "TRSSD4Rec"):
            cfg.update(reference_mode="frozen", repeat_reference=checkpoint, repeat_reference_sha256=digest)
        if model == "TRSSD4Rec":
            cfg.update(repeat_token_enable=int(method != "positive-gate"),
                       repeat_gate_mode="signed" if method in ("tr-ssd4rec", "tr-ssd4rec-frozen") else "positive",
                       repeat_token_target="mask", window_mode="fixed", window_min_history=0)
            if ml:
                # Match the recorded config. The fixed window uses recent_k, not this ratio.
                cfg["window_ratio"] = 0.1
            if validation_variant is not None:
                cfg["recent_k"], cfg["window_min_history"] = VALIDATION_WINDOWS[validation_variant]
                cfg["window_min_early"] = 1
    return cfg


def command(dataset, method, seed, backend, gpu, execute=False, *, validation_variant=None):
    cfg = settings(dataset, method, seed, backend, gpu, execute, validation_variant=validation_variant)
    runner = "finetune.py" if method in FINETUNING else "train.py"
    return [sys.executable, "-B", str(ROOT / "src" / runner),
            *(x for k, v in cfg.items() for x in ("--" + k, str(v)))]


def preflight_data(dataset):
    # The reader indexes all splits, including in tune mode. Never fetch or rebuild data here.
    folder = ROOT / "data" / DATA[dataset]
    missing = [name for name in ("train.csv", "dev.csv", "test.csv") if not (folder / name).is_file()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} in {folder}. "
                         f"Prepare data first: python scripts/artifacts.py --dataset {dataset}")
    from artifacts import ensure_data
    try:
        ensure_data(ROOT / "data", dataset, offline=True)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot verify {dataset} data: {exc}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATA, default="grocery")
    parser.add_argument("--method", type=canonical_method, choices=MODELS, default="ssd4rec")
    parser.add_argument("--validation-variant", choices=VALIDATION_WINDOWS,
                        help="Dev-only MovieLens window study with --dataset ml1m --method tr-ssd4rec-frozen. "
                             "Excludes the historical k5_aux auxiliary-loss experiment.")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--backend", choices=("torch", "mamba2"), default="mamba2")
    parser.add_argument("--gpu", default="0", help="Use an empty string with --backend torch for CPU.")
    parser.add_argument("--run", action="store_true", help="Start training. Default: preview only.")
    args = parser.parse_args()
    cmd = command(args.dataset, args.method, args.seed, args.backend, args.gpu, args.run,
                  validation_variant=args.validation_variant)
    if args.run:
        preflight_data(args.dataset)
    print(shlex.join(cmd), flush=True)
    if args.run:
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
