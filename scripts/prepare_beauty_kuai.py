"""Convert only the two pinned SSD4Rec .inter files to the course ranking protocol."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import random
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "Beauty": ("amazon-beauty/amazon-beauty.inter", "2e24b454c4b17675b4bb697ba17d60c1de3de2fd6ec98fbae3e980cbb8e2aa9a", (22363, 12101, 198502)),
    "KuaiRand": ("kuairand/kuairand.inter", "3ba4ff04a84e98e6cd803cee3a0c555d10dc9f645cc64dc1680e5ab3e6231b5a", (23951, 7111, 1134420)),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def core(u, i, minimum=5):
    """Alternate removal until both endpoint degrees satisfy the cut."""
    pos = np.arange(len(u))
    while True:
        old = len(pos)
        for x in (u, i):
            labels = x[pos]
            pos = pos[np.bincount(labels)[labels] >= minimum]
        if len(pos) == old:
            return pos


def negatives(rng, seen, n_items, count=99):
    if n_items - len(seen) < count:
        raise ValueError("Insufficient unobserved candidates")
    chosen = []
    used = set()
    while len(chosen) < count:
        item = rng.randint(1, n_items)
        if item not in seen and item not in used:
            chosen.append(item)
            used.add(item)
    return chosen


def build(name, src):
    rel, expected, sizes = SOURCES[name]
    raw = src / rel
    if digest(raw) != expected:
        raise ValueError(f"{name}: wrong source digest")
    df = pd.read_csv(raw, sep="\t", dtype=str, keep_default_na=False,
                     usecols=["user_id:token", "item_id:token", "timestamp:float"])
    u, i = [pd.factorize(df[c], sort=False)[0] for c in ("user_id:token", "item_id:token")]
    idx = core(u, i)
    u, i = [np.unique(x[idx], return_inverse=True)[1].ravel() + 1 for x in (u, i)]
    ts = pd.to_numeric(df["timestamp:float"].iloc[idx]).to_numpy()
    if not np.isfinite(ts).all() or not np.equal(ts, ts.astype(np.int64)).all():
        raise ValueError("Invalid timestamp")
    del df
    actual = tuple(map(int, (u.max(), i.max(), len(i))))
    if actual != sizes:
        raise ValueError(f"{name} 5-core statistics {actual} differ from paper {sizes}")
    # Use original file order within each tied timestamp, including at split boundaries.
    order = np.lexsort((idx, ts, u))
    u, i, ts = u[order], i[order], ts[order].astype(np.int64)
    ends = np.cumsum(np.bincount(u)[1:])
    if not (np.diff(np.r_[0, ends]) >= 5).all() or np.min(np.bincount(i)[1:]) < 5:
        raise ValueError("5-core invariant failed")
    frame = pd.DataFrame({"user_id": u, "item_id": i, "time": ts})
    ties = int(frame.duplicated(["user_id", "time"]).sum())
    repeated = int(frame.duplicated().sum())
    if name == "KuaiRand":
        # SeqReader joins on (user,item,time). Preserve all exposures, including
        # identical triples, using a reversible ordering key, never a model feature.
        ordinal = frame.groupby(["user_id", "time"], sort=False).cumcount().to_numpy()
        if ordinal.max() >= 1000 or ts.max() >= np.iinfo(np.int64).max // 1000:
            raise ValueError("Unsafe time key")
        frame["time"] = ts * 1000 + ordinal
    if frame.duplicated().any():
        raise ValueError("Ambiguous ReChorus user/item/time key")
    train_mask = np.ones(len(u), dtype=bool)
    train_mask[ends-2] = train_mask[ends-1] = False
    phases = {"train": frame.loc[train_mask].copy(), "dev": frame.iloc[ends-2].copy(),
              "test": frame.iloc[ends-1].copy()}
    rng = random.Random(2024)
    neg = {"dev": [], "test": []}
    start = 0
    for end in ends:
        seen = set(i[start:end].tolist())
        for phase in neg:
            neg[phase].append(negatives(rng, seen, actual[1]))
        start = end
    for phase in neg:
        phases[phase]["neg_items"] = neg[phase]
    stats = dict(dataset=name, source_file=rel, source_sha256=expected,
                 users=actual[0], items=actual[1], interactions=actual[2],
                 train_examples=int(train_mask.sum()-len(ends)),
                 tied_events=ties, repeated_triples=repeated,
                 time_key="timestamp*1000+per_user_tie_index" if name == "KuaiRand" else "timestamp",
                 policy="iterated 5-core, input order for time ties, last test, penultimate dev, rolling prefixes",
                 candidates="Python Random(2024), 99 uniform distinct negatives excluding all user positives, dev then test per user",
                 files={})
    return phases, stats


def prepare(src, data, name):
    data.mkdir(parents=True, exist_ok=True)
    manifest = data / "manifests" / f"{name}.json"
    manifest.parent.mkdir(exist_ok=True)
    if manifest.exists() or (data/name).exists():
        raise FileExistsError(f"Refusing to replace {name}")
    frames, stats = build(name, src)
    with tempfile.TemporaryDirectory(dir=data) as tmp:
        folder = Path(tmp) / name
        folder.mkdir()
        for phase, frame in frames.items():
            path = folder / f"{phase}.csv"
            frame.sort_values("time", kind="stable").to_csv(path, index=False, sep="\t", lineterminator="\n")
            stats["files"][path.name] = dict(sha256=digest(path), rows=len(frame))
        folder.rename(data/name)
        pending = Path(tmp) / manifest.name
        pending.write_bytes((json.dumps(stats, indent=2) + "\n").encode())
        os.replace(pending, manifest)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/ssd4rec_author_bdbfe519")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--only", choices=SOURCES)
    args = parser.parse_args()
    for dataset in ([args.only] if args.only else SOURCES):
        prepare(args.source, args.data, dataset)
