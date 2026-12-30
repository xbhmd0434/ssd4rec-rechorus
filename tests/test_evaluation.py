"""Check the inference entry point without downloading files or training."""
import hashlib
from http.client import IncompleteRead
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import artifacts
import evaluate
from run_experiment import settings


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)

    def test_matching_report_rows(self):
        rows = evaluate.select("all", "all", "all")
        self.assertEqual(len(rows), 28)
        controls = evaluate.select("all", evaluate.CONTROL, "all")
        self.assertEqual(len(controls), 8)
        rows.extend(controls)
        expected = {artifacts.checkpoint_name(r['dataset'], r['method'], r['seed']) for r in rows}
        self.assertEqual(expected, set(artifacts.MANIFEST["published"]))
        self.assertEqual(len(rows), len(expected))
        for ds in ("beauty", "kuairand"):
            with self.assertRaises(SystemExit):
                evaluate.select(ds, "gru4rec", "2024")
            with self.assertRaises(SystemExit):
                evaluate.select(ds, "ssd4rec", "2025")

    def test_four_models_by_default(self):
        rows = evaluate.select("grocery", "all", "2024")
        self.assertEqual([r["method"] for r in rows], list(evaluate.MODELS))

    def test_cache_integrity_and_offline_mode(self):
        path = self.cache / "grocery-ssd4rec-2024.pt"
        with patch("urllib.request.urlopen") as network:
            with self.assertRaises(FileNotFoundError):
                artifacts.checkpoint(self.cache, "grocery", "ssd4rec", 2024, offline=True)
            path.write_bytes(b"different run")
            with self.assertRaises(ValueError):
                artifacts.checkpoint(self.cache, "grocery", "ssd4rec", 2024)
            self.assertEqual(path.read_bytes(), b"different run")
            network.assert_not_called()

    def test_line_endings_do_not_change_grocery_content(self):
        path = self.cache / "train.csv"
        path.write_bytes(b"a\nb\n")
        expected = hashlib.sha256(b"a\r\nb\r\n").hexdigest()
        artifacts.verify(path, expected, grocery=True)
        with self.assertRaises(ValueError):
            artifacts.verify(path, expected)
        path.write_bytes(b"a\nc\n")
        with self.assertRaises(ValueError):
            artifacts.verify(path, expected, grocery=True)

    def test_downloaded_grocery_manifest_matches_local_bytes_and_survives_offline(self):
        bodies = {"train": b"train\r\n", "dev": b"dev\n", "test": b"test\n"}
        expected = {s: hashlib.sha256((s + "\r\n").encode()).hexdigest() for s in bodies}
        with patch.dict(artifacts.MANIFEST["splits"], grocery=expected), \
             patch("urllib.request.urlopen", side_effect=[BytesIO(b) for b in bodies.values()]) as request:
            folder = artifacts.ensure_data(self.cache, "grocery")
            path = self.cache / "manifests" / (folder.name + ".json")
            manifest = json.loads(path.read_bytes())
            self.assertEqual(manifest["dataset"], folder.name)
            for split, body in bodies.items():
                self.assertEqual(manifest["files"][split + ".csv"]["sha256"],
                                 hashlib.sha256(body).hexdigest())
            manifest["statistics"] = {"users": 42}
            original = json.dumps(manifest).encode()
            path.write_bytes(original)
            artifacts.ensure_data(self.cache, "grocery", offline=True)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(request.call_count, 3)

    def test_old_cache_backfill_rejects_corruption_and_preserves_existing_manifest(self):
        folder = self.cache / artifacts.DATA["ml1m"]
        folder.mkdir()
        path = self.cache / "manifests" / (folder.name + ".json")
        expected = {s: hashlib.sha256(s.encode()).hexdigest() for s in ("train", "dev", "test")}
        for split in expected:
            (folder / (split + ".csv")).write_bytes(split.encode())
        with patch.dict(artifacts.MANIFEST["splits"], ml1m=expected):
            (folder / "test.csv").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                artifacts.ensure_data(self.cache, "ml1m", offline=True)
            self.assertFalse(path.exists())
            self.assertEqual((folder / "test.csv").read_bytes(), b"corrupt")
            (folder / "test.csv").write_bytes(b"test")
            artifacts.ensure_data(self.cache, "ml1m", offline=True)
            manifest = json.loads(path.read_bytes())
            manifest["files"]["test.csv"]["sha256"] = "0" * 64
            original = json.dumps(manifest).encode()
            path.write_bytes(original)
            with self.assertRaisesRegex(ValueError, "Manifest SHA-256 mismatch for test.csv"):
                artifacts.ensure_data(self.cache, "ml1m", offline=True)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual((folder / "test.csv").read_bytes(), b"test")

    def test_compact_extension_package_and_existing_folder_use_compact_digests(self):
        archive = self.cache / "raw" / "beauty-splits.zip"
        archive.parent.mkdir()
        splits = {s: hashlib.sha256(s.encode()).hexdigest() for s in ("train", "dev", "test")}
        with ZipFile(archive, "w") as z:
            for split in splits:
                z.writestr(split + ".csv", split.encode())
        package = {"splits": splits, "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}
        with patch.dict(artifacts.MANIFEST["packages"], beauty=package):
            for _ in range(2):
                folder = artifacts.ensure_data(self.cache, "beauty", offline=True)
                path = self.cache / "manifests" / (folder.name + ".json")
                self.assertEqual(json.loads(path.read_bytes())["files"],
                                 {s + ".csv": {"sha256": h} for s, h in splits.items()})

    def test_manifest_creation_preserves_concurrent_writer(self):
        folder = self.cache / "Beauty"
        target = self.cache / "manifests" / "Beauty.json"
        original = b'{"files":{"train.csv":{"sha256":"different"}}}'

        publish = artifacts._publish_new

        def race(pending, destination):
            self.assertTrue(pending.is_file())
            target.write_bytes(original)
            publish(pending, destination)

        with patch.object(artifacts, "_publish_new", side_effect=race):
            with self.assertRaisesRegex(ValueError, "Manifest SHA-256 mismatch"):
                artifacts._ensure_manifest(folder, {"train.csv": "expected"})
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(list(target.parent.iterdir()), [target])

    @patch("artifacts.time.sleep")
    @patch("artifacts.urllib.request.urlopen")
    def test_retry_only_commits_a_verified_file(self, request, sleep):
        path = self.cache / "new.pt"
        checksum = hashlib.sha256(b"complete").hexdigest()
        request.side_effect = [BytesIO(b"part"), IncompleteRead(b""), BytesIO(b"complete")]
        artifacts.fetch(path, "https://example.invalid/new.pt", checksum, offline=False)
        self.assertEqual(request.call_count, 3)
        self.assertEqual(path.read_bytes(), b"complete")
        self.assertEqual(list(self.cache.iterdir()), [path])

    @patch("artifacts.time.sleep")
    @patch("artifacts.urllib.request.urlopen")
    def test_retry_limit_leaves_no_partial_cache(self, request, sleep):
        path = self.cache / "new.pt"
        request.side_effect = [BytesIO(b"truncated") for _ in range(3)]
        with self.assertRaises(OSError):
            artifacts.fetch(path, "https://example.invalid/new.pt", "0" * 64, offline=False)
        self.assertEqual(request.call_count, 3)
        self.assertFalse(list(self.cache.iterdir()))

    def test_extension_study_configs(self):
        for ds, layers, norm, dropout in (("beauty", 1, 0, 0.4), ("kuairand", 2, 1, 0.2)):
            for method in ("ssd4rec", "tr-ssd4rec"):
                cfg = settings(ds, method, 2024, "torch", "")
                self.assertEqual((cfg["num_layers"], cfg["norm_embedding"], cfg["dropout"]),
                                 (layers, norm, dropout))
                self.assertEqual((cfg["emb_size"], cfg["history_max"]), (256, 50))
                if method == "tr-ssd4rec":
                    self.assertEqual(cfg["repeat_gate_mode"], "signed")
                    self.assertEqual(cfg["reference_mode"], "dynamic_detach")
                    self.assertNotIn("repeat_reference", cfg)
            with self.assertRaises(SystemExit):
                settings(ds, "sasrec", 2024, "torch", "")

    def test_control_never_shadows_current_checkpoint(self):
        with patch.object(artifacts, "fetch") as download:
            for method, tag, label in (("tr-ssd4rec", "course-weights-2", "tr-ssd4rec-dynamic"),
                                       (evaluate.CONTROL, "course-weights-1", "tr-ssd4rec")):
                artifacts.checkpoint(self.cache, "ml1m", method, 2025)
                path, url, sha, _ = download.call_args.args
                self.assertEqual(path.name, f"ml1m-{label}-2025.pt")
                self.assertTrue(url.endswith(f"/{tag}/{path.name}"))
                self.assertEqual(sha, artifacts.MANIFEST["published"][path.name])
