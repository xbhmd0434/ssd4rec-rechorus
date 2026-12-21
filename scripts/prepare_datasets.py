"""Reproducible ReChorus data preparation; never changes the shipped Grocery CSVs.

Run from any directory with Python + pandas + numpy. The MovieLens source archive
must already be downloaded from GroupLens. Outputs are TSV despite .csv suffixes.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import platform
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["user_id", "item_id", "time"]
PHASES = ("train", "dev", "test")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def positive_core(raw: pd.DataFrame, k: int = 5):
    """Converge on degrees of positive interactions, retaining negative rows only
    for the notebook's shared day-zero definition, before TopK removes them.
    """
    frame = raw.copy()
    rounds = []
    while True:
        positive = frame.loc[frame.rating >= 4]
        uc, ic = positive.user_id.value_counts(), positive.item_id.value_counts()
        selected = frame.loc[frame.user_id.isin(uc[uc >= k].index)
                             & frame.item_id.isin(ic[ic >= k].index)].copy()
        rounds.append({"input_rows": len(frame), "output_rows": len(selected),
                       "users": int(selected.user_id.nunique()),
                       "items": int(selected.item_id.nunique())})
        if len(selected) == len(frame):
            return selected, rounds
        frame = selected


def notebook_core(raw: pd.DataFrame, k: int = 5):
    """Audit only: reproduce cell 5's set-cardinality stopping condition."""
    frame = raw.copy()
    positive = frame.loc[frame.rating >= 4]
    uc, ic = positive.user_id.value_counts(), positive.item_id.value_counts()
    selected_u, selected_i = set(), set()
    rounds = 0
    while len(selected_u) < len(uc) or len(selected_i) < len(ic):
        selected_u, selected_i = set(uc[uc >= k].index), set(ic[ic >= k].index)
        frame = frame.loc[frame.user_id.isin(selected_u) & frame.item_id.isin(selected_i)].copy()
        positive = frame.loc[frame.rating >= 4]
        uc, ic = positive.user_id.value_counts(), positive.item_id.value_counts()
        rounds += 1
    return frame, rounds


def core_stats(frame: pd.DataFrame) -> dict:
    pos = frame.loc[frame.rating >= 4]
    uc, ic = pos.user_id.value_counts(), pos.item_id.value_counts()
    return {"all_rating_rows": len(frame), "positive_rows": len(pos),
            "users": int(pos.user_id.nunique()), "items": int(pos.item_id.nunique()),
            "min_positive_user_degree": int(uc.min()),
            "min_positive_item_degree": int(ic.min()),
            "users_below_five": int((uc < 5).sum()),
            "items_below_five": int((ic < 5).sum())}


def sample_negatives(frame: pd.DataFrame, all_items: np.ndarray,
                     clicked: dict[int, set[int]], seed: int, size: int = 99):
    rng = np.random.RandomState(seed)
    evaluation_users = set(frame.user_id)
    allowed = {int(uid): np.array([item for item in all_items if item not in seen], dtype=np.int64)
               for uid, seen in clicked.items() if uid in evaluation_users}
    result = []
    for uid in frame.user_id:
        pool = allowed[int(uid)]
        if len(pool) < size:
            raise ValueError(f"User {uid} has only {len(pool)} eligible negatives")
        result.append(rng.choice(pool, size=size, replace=False).tolist())
    return result


def save_frames(directory: Path, frames: dict[str, pd.DataFrame]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for phase, frame in frames.items():
        frame.to_csv(directory / f"{phase}.csv", sep="\t", index=False, lineterminator="\n")


def read_frames(directory: Path) -> dict[str, pd.DataFrame]:
    return {phase: pd.read_csv(directory / f"{phase}.csv", sep="\t") for phase in PHASES}


def validate_frames(frames: dict[str, pd.DataFrame], *, unique_negatives: bool) -> dict:
    """Check true complete histories and candidate pools, including preserved duplicates."""
    all_frame = pd.concat([frames[p][KEYS] for p in PHASES], ignore_index=True)
    if all_frame.empty or all_frame[KEYS].isna().any().any():
        raise ValueError("Empty data or null required fields")
    if (all_frame[["user_id", "item_id"]] <= 0).any().any():
        raise ValueError("IDs must start from one")
    duplicates = int(all_frame.duplicated(KEYS).sum())
    if duplicates:
        raise ValueError(f"Duplicate interaction triples: {duplicates}")
    clicked = all_frame.groupby("user_id").item_id.agg(set).to_dict()
    item_set, user_set = set(all_frame.item_id), set(all_frame.user_id)
    train_users, train_items = set(frames["train"].user_id), set(frames["train"].item_id)
    details = {}
    for phase, frame in frames.items():
        details[phase] = {"rows": len(frame), "users": int(frame.user_id.nunique()),
                          "items": int(frame.item_id.nunique()),
                          "min_time": int(frame.time.min()), "max_time": int(frame.time.max()),
                          "nondecreasing_time": bool(frame.time.is_monotonic_increasing),
                          "users_not_in_train": len(set(frame.user_id) - train_users),
                          "items_not_in_train": len(set(frame.item_id) - train_items)}
        if phase == "train":
            continue
        duplicate_rows = 0
        duplicate_entries = 0
        for row in frame.itertuples(index=False):
            negatives = ast.literal_eval(row.neg_items) if isinstance(row.neg_items, str) else row.neg_items
            if len(negatives) != 99:
                raise ValueError(f"{phase}: expected 99 negatives")
            if not set(negatives) <= item_set:
                # Smoke intentionally keeps the parent's ID universe, so this strict
                # coverage check is performed only on full datasets; see smoke helper.
                raise ValueError(f"{phase}: negatives not in the complete item universe")
            if set(negatives) & clicked[row.user_id]:
                raise ValueError(f"{phase}: negative overlaps known positive")
            extra = len(negatives) - len(set(negatives))
            duplicate_rows += int(extra > 0)
            duplicate_entries += extra
        details[phase]["negatives_per_row"] = 99
        details[phase]["rows_with_duplicate_negatives"] = duplicate_rows
        details[phase]["duplicate_negative_entries"] = duplicate_entries
        details[phase]["positive_negative_overlap_rows"] = 0
        if unique_negatives and duplicate_rows:
            raise ValueError(f"{phase}: duplicate negatives")
    violations = 0
    for earlier, later in (("train", "dev"), ("dev", "test"), ("train", "test")):
        early = frames[earlier].groupby("user_id").time.max()
        late = frames[later].groupby("user_id").time.min()
        common = early.index.intersection(late.index)
        violations += int((early.loc[common] > late.loc[common]).sum())
    if violations:
        raise ValueError("Split reverses a user's temporal order")
    return {"users": len(user_set), "items": len(item_set), "rows": len(all_frame),
            "max_user_id": int(all_frame.user_id.max()), "max_item_id": int(all_frame.item_id.max()),
            "n_users_including_zero": int(all_frame.user_id.max()) + 1,
            "n_items_including_zero": int(all_frame.item_id.max()) + 1,
            "train_sequential_examples": len(frames["train"]) - len(train_users),
            "duplicate_interaction_triples": duplicates, "split_temporal_violations": violations,
            "phases": details}


def file_records(directory: Path) -> dict:
    return {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
            for p in sorted(directory.iterdir()) if p.is_file() and p.suffix in (".csv", ".json", ".txt")}


def prepare_ml1m(archive: Path, data_root: Path, manifests: Path):
    with zipfile.ZipFile(archive) as zipped:
        raw = pd.read_csv(io.BytesIO(zipped.read("ml-1m/ratings.dat")), sep="::", engine="python",
                          names=["user_id", "item_id", "rating", "time"], dtype=np.int64)
        source_readme = zipped.read("ml-1m/README")
    raw["source_row"] = np.arange(len(raw), dtype=np.int64)
    literal, literal_rounds = notebook_core(raw)
    core, rounds = positive_core(raw)
    audit = {"notebook_cell": 5, "literal_notebook_rounds": literal_rounds,
             "literal_notebook_result": core_stats(literal), "converged_result": core_stats(core),
             "convergence_rounds": rounds,
             "rows_removed_after_notebook_stops": len(literal) - len(core),
             "same_retained_source_rows": bool(set(literal.source_row) == set(core.source_row)),
             "finding": "Notebook stopping rule is not generally safe, but this actual MovieLens source reaches true positive 5-core after one filtering pass; no rows change from the convergence fix."}
    day_zero = int(core.time.min()) // 86400
    positive = core.loc[core.rating >= 4].copy()
    positive["day"] = positive.time // 86400 - day_zero
    max_day = int(positive.day.max())
    boundary1, boundary2 = int(max_day * 0.8), int(max_day * 0.9)
    train = positive.loc[positive.day <= boundary1].copy()
    dev = positive.loc[(positive.day > boundary1) & (positive.day <= boundary2)].copy()
    test = positive.loc[positive.day > boundary2].copy()
    retained = {}
    cold_removed = {}
    train_users, train_items = set(train.user_id), set(train.item_id)
    for phase, frame in (("train", train), ("dev", dev), ("test", test)):
        selected = frame.loc[frame.user_id.isin(train_users) & frame.item_id.isin(train_items)].copy()
        cold_removed[phase] = len(frame) - len(selected)
        retained[phase] = selected
    user_map = {int(old): new for new, old in enumerate(sorted(train_users), 1)}
    item_map = {int(old): new for new, old in enumerate(sorted(train_items), 1)}
    for phase, frame in retained.items():
        frame["user_id"] = frame.user_id.map(user_map)
        frame["item_id"] = frame.item_id.map(item_map)
        retained[phase] = frame.sort_values(["time", "user_id", "source_row"], kind="mergesort")[KEYS].reset_index(drop=True)
    all_frame = pd.concat(retained.values(), ignore_index=True)
    clicked = all_frame.groupby("user_id").item_id.agg(set).to_dict()
    all_items = np.array(sorted(item_map.values()), dtype=np.int64)
    for phase, seed in (("dev", 1), ("test", 2)):
        retained[phase]["neg_items"] = sample_negatives(retained[phase], all_items, clicked, seed)
    directory = data_root / "ML_1MTOPK"
    save_frames(directory, retained)
    write_json(directory / "user2newid.json", user_map)
    write_json(directory / "item2newid.json", item_map)
    (directory / "SOURCE_README.txt").write_bytes(source_readme)
    stats = validate_frames(retained, unique_negatives=True)
    manifest = {"dataset": "ML_1MTOPK", "source": str(archive.resolve()),
                "source_sha256": sha256(archive), "source_url": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
                "source_rows": len(raw), "source_users": int(raw.user_id.nunique()),
                "source_items": int(raw.item_id.nunique()), "protocol": {
                    "positive_threshold": "rating >= 4", "core": "iterative positive 5-core to convergence BEFORE splitting",
                    "time_zone": "UTC", "day_zero_unix_day": day_zero,
                    "day_zero_utc": str(pd.Timestamp(day_zero * 86400, unit="s", tz="UTC")),
                    "max_day": max_day, "train_max_day_inclusive": boundary1,
                    "dev_max_day_inclusive": boundary2,
                    "split": "global elapsed calendar-day span thresholds 80% and 90%; not row quantiles or per-user leave-one-out",
                    "cold_start_rows_removed": cold_removed,
                    "id_mapping": "ascending numeric original ID, one-based; notebook uses lexical string order",
                    "ties": "stable time, remapped user_id, source ratings.dat line number; ties count as earlier/later by this order",
                    "negative_sampling": "99 without replacement from sorted train item IDs excluding ALL retained positives for this user; numpy RandomState.choice",
                    "negative_seeds": {"dev": 1, "test": 2},
                    "candidate_replay": "candidate semantics match notebook; exact rows differ because sampling algorithm and numeric mappings are explicit",
                    "within_phase_history": "Earlier dev/test events are included for later events, per SeqReader rolling evaluation",
                    "columns": "only user_id,item_id,time and neg_items; contextual features unused by sequence-only models"},
                "notebook_audit": audit, "statistics": stats, "files": file_records(directory)}
    write_json(manifests / "ML_1MTOPK.json", manifest)
    return retained, manifest


def audit_grocery(data_root: Path, manifests: Path):
    directory = data_root / "Grocery_and_Gourmet_Food"
    frames = read_frames(directory)
    stats = validate_frames(frames, unique_negatives=False)
    identity = {
        "mapping_status": "Shipped ReChorus integer IDs are preserved. Original Amazon reviewer/ASIN mapping is not included in the upstream CSV release.",
        "user_ids": sorted(set(pd.concat(frames.values()).user_id.tolist())),
        "item_ids": sorted(set(pd.concat(frames.values()).item_id.tolist()))}
    write_json(manifests / "Grocery_and_Gourmet_Food_ids.json", identity)
    manifest = {"dataset": "Grocery_and_Gourmet_Food", "source": "unchanged upstream ReChorus CSV files",
                "protocol": {"split": "upstream per-user last-two holdout",
                             "negative_sampling": "upstream fixed 99 negatives; duplicate negatives retained and counted",
                             "original_files_modified": False,
                             "ties": "upstream row order retained within split; train before dev before test at equal timestamps",
                             "id_mapping": "unchanged upstream one-based integer IDs; original Amazon ID mapping unavailable"},
                "statistics": stats, "files": file_records(directory)}
    write_json(manifests / "Grocery_and_Gourmet_Food.json", manifest)
    return frames, manifest


def smoke_subset(name: str, frames: dict[str, pd.DataFrame], parent_manifest: dict,
                 data_root: Path, manifests: Path, size: int, seed: int):
    """Select complete user histories; an anchor preserves BaseReader's full item bound.

    Prefer users with both dev and test records so a tiny MovieLens sample still
    exercises evaluation. The selection is diagnostic, not an unbiased benchmark.
    """
    all_frame = pd.concat([frames[p][KEYS] for p in PHASES], ignore_index=True)
    eligible = set(frames["train"].user_id) & set(frames["dev"].user_id) & set(frames["test"].user_id)
    max_item = int(all_frame.item_id.max())
    anchor = int(all_frame.loc[all_frame.item_id == max_item, "user_id"].min())
    training_users = set(frames["train"].user_id)
    target_size = min(size, len(training_users | {anchor}))
    candidates = np.array(sorted(eligible - {anchor}), dtype=np.int64)
    rng = np.random.RandomState(seed)
    preferred_count = min(len(candidates), target_size - 1)
    selected = set(rng.choice(candidates, preferred_count, replace=False).tolist()) | {anchor}
    if len(selected) < target_size:
        either_eval = (set(frames["dev"].user_id) | set(frames["test"].user_id)) & training_users
        remainder = sorted(either_eval - selected)
        fill = min(target_size - len(selected), len(remainder))
        selected.update(rng.choice(remainder, fill, replace=False).tolist())
    if len(selected) < target_size:
        remainder = sorted(training_users - selected)
        selected.update(rng.choice(remainder, target_size - len(selected), replace=False).tolist())
    output = {phase: frame.loc[frame.user_id.isin(selected)].copy() for phase, frame in frames.items()}
    directory = data_root / name
    save_frames(directory, output)
    subset_all = pd.concat(output.values(), ignore_index=True)
    assert int(subset_all.item_id.max()) == max_item
    assert all(len(output[p]) for p in PHASES)
    original_n_items = parent_manifest["statistics"]["n_items_including_zero"]
    # Full dataset auditing already verified seen-item exclusion and valid IDs;
    # verify exact subset projection preserves those candidate bytes.
    for phase in PHASES:
        expected = frames[phase].loc[frames[phase].user_id.isin(selected)]
        pd.testing.assert_frame_equal(output[phase], expected)
        if phase != "train":
            for raw in output[phase].neg_items:
                neg = ast.literal_eval(raw) if isinstance(raw, str) else raw
                assert min(neg) >= 1 and max(neg) < original_n_items
    manifest = {"dataset": name, "parent_dataset": parent_manifest["dataset"],
                "parent_csv_sha256": {p: parent_manifest["files"][f"{p}.csv"]["sha256"] for p in PHASES},
                "purpose": "small end-to-end smoke experiment; selected users have validation and test data, not representative benchmark estimates",
                "selection_seed": seed, "requested_users": size, "selected_users": sorted(selected),
                "selection_pool": "prefer train+dev+test users, then train plus either evaluation phase, then other training users; include one item-universe anchor",
                "max_item_anchor_user": anchor, "original_ids_preserved": True,
                "all_selected_user_interactions_preserved": True,
                "candidate_lists_unchanged": True, "rows_dropped_within_selected_users": 0,
                "n_items_including_zero": original_n_items,
                "item_universe": "parent full 1..max(item_id); some items occur only as candidates in the smoke subset",
                "n_users_including_zero": int(subset_all.user_id.max()) + 1,
                "rows": {phase: len(frame) for phase, frame in output.items()},
                "train_sequential_examples": len(output["train"]) - output["train"].user_id.nunique(),
                "files": file_records(directory)}
    write_json(manifests / f"{name}.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_archive = ROOT / "data/raw/ml-1m.zip"
    if not default_archive.is_file():
        default_archive = ROOT.parent / "outputs/researchwrite/ssd4rec/sources/rechorus_audit/ml-1m-source.zip"
    parser.add_argument("--ml1m-zip", type=Path, default=default_archive,
                        help="MovieLens source zip; defaults to project data/raw/ml-1m.zip, then the original workspace archive")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--smoke-users", type=int, default=128)
    parser.add_argument("--smoke-seed", type=int, default=2024)
    args = parser.parse_args()
    if args.smoke_users < 2:
        parser.error("--smoke-users must be at least 2")
    manifests = args.data_root / "manifests"
    grocery_frames, grocery_manifest = audit_grocery(args.data_root, manifests)
    print("Grocery validated:", grocery_manifest["statistics"], flush=True)
    ml_frames, ml_manifest = prepare_ml1m(args.ml1m_zip, args.data_root, manifests)
    print("MovieLens prepared:", ml_manifest["statistics"], flush=True)
    smoke = []
    for name, frames, manifest in (("Grocery_smoke", grocery_frames, grocery_manifest), ("ML_1MTOPK_smoke", ml_frames, ml_manifest)):
        result = smoke_subset(name, frames, manifest, args.data_root, manifests, args.smoke_users, args.smoke_seed)
        smoke.append({"dataset": name, "rows": result["rows"], "train_sequential_examples": int(result["train_sequential_examples"]),
                      "users": len(result["selected_users"]), "n_items_including_zero": result["n_items_including_zero"]})
    write_json(manifests / "preparation_run.json", {
        "script_sha256": sha256(Path(__file__)), "python": platform.python_version(),
        "pandas": pd.__version__, "numpy": np.__version__, "smoke": smoke,
        "reproducibility": "No wall-clock timestamps are embedded; repeat with these versions yields identical file hashes.",
        "training_prefix_policy": "Do not truncate interaction files to limit batches: use a runner batch cap so full histories survive."})
    print(json.dumps(smoke, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
