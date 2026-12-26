"""Preview or run one SSD4Rec baseline, continuation or ablation."""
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


def canonical_method(value):
    return ALIASES.get(value, value)


def settings(dataset, method, seed, backend, gpu, execute=False, reference=None):
    ml = dataset == "ml1m"
    phase2 = method in FINETUNING
    out = ROOT / "results" / backend / dataset / str(seed)
    model = MODELS[method]
    cfg = dict(model_name=model, dataset=DATA[dataset], random_seed=seed,
               gpu=gpu, epoch=40 if phase2 else 200, early_stop=8 if phase2 else 10,
               batch_size=128, eval_batch_size=128, history_max=100 if ml else 50,
               emb_size=64, num_workers=0, lr=0.0003, dropout=0.2, l2=0,
               mode="final", output_dir=out / method)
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
    return cfg


def command(dataset, method, seed, backend, gpu, execute=False):
    cfg = settings(dataset, method, seed, backend, gpu, execute)
    runner = "finetune.py" if method in FINETUNING else "train.py"
    return [sys.executable, "-B", str(ROOT / "src" / runner),
            *(x for k, v in cfg.items() for x in ("--" + k, str(v)))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATA, default="grocery")
    parser.add_argument("--method", type=canonical_method, choices=MODELS, default="ssd4rec")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--backend", choices=("torch", "mamba2"), default="mamba2")
    parser.add_argument("--gpu", default="0", help="Use an empty string with --backend torch for CPU.")
    parser.add_argument("--run", action="store_true", help="Start training. Default: preview only.")
    args = parser.parse_args()
    cmd = command(args.dataset, args.method, args.seed, args.backend, args.gpu, args.run)
    print(shlex.join(cmd), flush=True)
    if args.run:
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
