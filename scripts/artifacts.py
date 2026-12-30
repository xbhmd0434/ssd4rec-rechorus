"""Fetch pinned data or model parameters. Never replace a mismatched local file."""
import argparse
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import ssl
from tempfile import TemporaryDirectory
import time
import urllib.request
from zipfile import ZipFile

from run_experiment import DATA, ROOT, EXTENSIONS

MANIFEST = json.loads((ROOT / "benchmarks/assets.json").read_text(encoding="utf-8"))
DOWNLOAD = "https://github.com/xbhmd0434/ssd4rec-rechorus/releases/download/"
RELEASE = DOWNLOAD + MANIFEST["release"]
GROCERY = ("https://raw.githubusercontent.com/THUwangcy/ReChorus/"
           "c164ec4303cc20ddcfbd1b57de366a481811d1e5/data/Grocery_and_Gourmet_Food")
AUTHOR = ("https://raw.githubusercontent.com/ZhangYifeng1995/SSD4Rec/"
          "bdbfe5193f3a6697bb6ee0699ab43386d80c6198/dataset")
MOVIELENS = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
ML_SHA256 = "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"


def _verified_digest(path, expected, grocery=False):
    """Return the actual file digest, even when a pinned CRLF hash accepts LF."""
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != expected:
        if grocery:
            # The recorded Windows checkout used CRLF. GitHub serves the same TSV with LF.
            raw = path.read_bytes()
            if b"\r" not in raw and hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest() == expected:
                return hashlib.sha256(raw).hexdigest()
        raise ValueError(f"SHA-256 mismatch: {path}. Expected {expected}.")
    return expected


def verify(path, expected, grocery=False):
    _verified_digest(path, expected, grocery)
    return path


def fetch(path, url, expected, offline, grocery=False):
    if path.is_file():
        return verify(path, expected, grocery)
    if offline or not url:
        raise FileNotFoundError(f"Missing {path}. Expected SHA-256 {expected}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / path.name
        print(f"Downloading {path.name} ...", flush=True)
        context = ssl.create_default_context()
        try:
            import certifi
        except ImportError:
            pass
        else:
            context.load_verify_locations(certifi.where())
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=90, context=context) as response, temp.open("wb") as out:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        out.write(chunk)
                verify(temp, expected, grocery)
                break
            except (OSError, ValueError, IncompleteRead) as exc:
                if attempt == 2:
                    raise OSError(f"Cannot download {url}. Place it at {path} and retry. {exc}") from exc
                print(f"Retrying {path.name} ({attempt + 2}/3) ...", flush=True)
                time.sleep(2 ** attempt)
        if not path.exists():
            temp.rename(path)
    return verify(path, expected, grocery)


def checkpoint_name(ds, method, seed):
    # Preserve old cache names for the frozen controls.
    label = {"tr-ssd4rec": "tr-ssd4rec-dynamic", "tr-ssd4rec-frozen": "tr-ssd4rec"}.get(method, method)
    return f"{ds}-{label}-{seed}.pt"


def checkpoint(directory, ds, method, seed, offline=False):
    key = checkpoint_name(ds, method, seed)
    expected = MANIFEST["published"].get(key)
    if expected:
        release = DOWNLOAD + MANIFEST["dynamic_release"] if method == "tr-ssd4rec" else RELEASE
        return fetch(directory / key, f"{release}/{key}", expected, offline)
    raise ValueError(f"No matching experiment for {key}")


def _publish_new(pending, target):
    # Windows rename fails if the destination exists. POSIX rename would overwrite it.
    if os.name == "nt":
        pending.rename(target)
    else:
        target.hardlink_to(pending)


def _ensure_manifest(folder, digests, details=None):
    """Publish verified split hashes once, retaining richer source-preparation metadata."""
    target = folder.parent / "manifests" / (folder.name + ".json")

    def check(payload):
        try:
            record = json.loads(payload)
            recorded = {key: record["files"][key]["sha256"] for key in digests}
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Invalid dataset manifest: {target}") from exc
        if record.get("dataset", folder.name) != folder.name:
            raise ValueError(f"Dataset name mismatch in {target}")
        for name, sha in digests.items():
            if recorded[name] != sha:
                raise ValueError(f"Manifest SHA-256 mismatch for {name} in {target}")

    if not target.exists():
        if details is None:
            files = {name: {"sha256": sha} for name, sha in digests.items()}
            details = (json.dumps({"dataset": folder.name, "files": files}, indent=2) + "\n").encode()
        check(details)
        target.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            pending = Path(tmp) / target.name
            pending.write_bytes(details)
            # Atomically create without overwriting a concurrent writer's detailed manifest.
            try:
                _publish_new(pending, target)
            except FileExistsError:
                pass
    check(target.read_bytes())


def ensure_data(data, ds, offline=False, from_source=False):
    folder = data / DATA[ds]
    hashes = MANIFEST["splits"][ds]
    details = None
    if ds == "grocery":
        for split, sha in hashes.items():
            fetch(folder / (split + ".csv"), f"{GROCERY}/{split}.csv", sha, offline, grocery=True)
    elif ds in EXTENSIONS and not folder.exists() and not from_source:
        package = MANIFEST["packages"][ds]
        name = f"{ds}-splits.zip"
        archive = fetch(data / "raw" / name, f"{RELEASE}/{name}", package["sha256"], offline)
        with TemporaryDirectory(dir=data) as tmp, ZipFile(archive) as z:
            stage = Path(tmp) / DATA[ds]
            stage.mkdir()
            for split, sha in package["splits"].items():
                dest = stage / (split + ".csv")
                dest.write_bytes(z.read(dest.name))
                verify(dest, sha)
            stage.rename(folder)
    elif not folder.exists():
        data.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=data) as tmp:
            cache = Path(tmp)
            if ds == "ml1m":
                from prepare_datasets import prepare_ml1m
                source = fetch(data / "raw/ml-1m.zip", MOVIELENS, ML_SHA256, offline)
                prepare_ml1m(source, cache, cache / "manifests")
            else:
                from prepare_beauty_kuai import SOURCES, prepare
                rel, sha, _ = SOURCES[DATA[ds]]
                source = data / "ssd4rec_author_bdbfe519"
                fetch(source / rel, f"{AUTHOR}/{rel}", sha, offline)
                prepare(source, cache, DATA[ds])
            for split, sha in hashes.items():
                verify(cache / DATA[ds] / (split + ".csv"), sha)
            details = (cache / "manifests" / (DATA[ds] + ".json")).read_bytes()
            (cache / DATA[ds]).rename(folder)
    if ds in EXTENSIONS and not from_source:
        compact = MANIFEST["packages"][ds]["splits"]
        if hashlib.sha256((folder / "train.csv").read_bytes()).hexdigest() == compact["train"]:
            hashes = compact
    digests = {f"{split}.csv": _verified_digest(folder / f"{split}.csv", sha, grocery=ds == "grocery")
               for split, sha in hashes.items()}
    _ensure_manifest(folder, digests, details)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*DATA, "all"], default="all")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--from-source", action="store_true",
                        help="Rebuild extension splits from the authors' source files in a fresh data root.")
    opts = parser.parse_args()
    for ds in (DATA if opts.dataset == "all" else [opts.dataset]):
        print("Verified:", ensure_data(opts.data_root, ds, opts.offline, opts.from_source))
