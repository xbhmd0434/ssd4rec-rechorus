"""Validate saved course runs without training or importing their model code.

Example (from the repository root):
    python scripts/verify_results.py results/local_* --output outputs/validation/local_results.json

Run directories may be copied from Linux. Source paths are matched by dataset
and file name; --data-root selects the local frozen CSVs. Historical code
hashes are compared with the current checkout for information, not as a pass
condition. The checkpoint is verified by SHA256 without deserializing it.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import glob
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PHASES = ('train', 'dev', 'test')
KEYS = ['user_id', 'item_id', 'time']
REQUIRED = ('config.json', 'environment.json', 'metrics.json', 'sha256.json',
            'best.pt', 'run.log')


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def read_json(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        return json.load(stream)


def independent_metrics(predictions, topks, metric_names):
    """One positive in column zero; all tied negatives outrank the positive."""
    if predictions.ndim != 2 or predictions.shape[0] == 0 or predictions.shape[1] < 2:
        raise ValueError('Predictions must be a nonempty [examples,candidates] array')
    if not np.isfinite(predictions).all():
        raise ValueError('Predictions contain nonfinite values')
    ranks = 1 + np.count_nonzero(predictions[:, 1:] >= predictions[:, :1], axis=1)
    result = {}
    for k in topks:
        if k < 1:
            raise ValueError('Top-k must be positive')
        hits = ranks <= k
        for name in metric_names:
            if name == 'HR':
                values = hits.astype(np.float64)
            elif name == 'NDCG':
                values = np.where(hits, 1. / np.log2(ranks + 1), 0.)
            else:
                raise ValueError(f'Unsupported saved metric: {name}')
            result[f'{name}@{k}'] = float(values.mean())
    return result


def ordered_examples(data_dir, sep):
    """Reconstruct the documented rolling histories from the frozen CSVs.

    This code intentionally does not import SeqReader or CourseRunner.
    The original reader first orders each split by user/time, concatenates
    train/dev/test, then stably orders events by time/user before positioning.
    """
    frames = {phase: pd.read_csv(data_dir / f'{phase}.csv', sep=sep)
              .reset_index(drop=True).sort_values(['user_id', 'time']) for phase in PHASES}
    combined = pd.concat([frames[phase][KEYS] for phase in PHASES], ignore_index=True)
    if combined[KEYS].isna().any().any() or combined.duplicated(KEYS).any():
        raise ValueError('Null keys or duplicated user/item/time triples in source CSVs')
    if (combined[['user_id', 'item_id']] <= 0).any().any():
        raise ValueError('Source IDs must be positive')
    chronological = combined.sort_values(['time', 'user_id'], kind='mergesort').copy()
    chronological['position'] = chronological.groupby('user_id', sort=False).cumcount()
    examples = {}
    for phase in PHASES:
        joined = frames[phase].merge(chronological, on=KEYS, how='left', sort=False, validate='one_to_one')
        examples[phase] = joined.loc[joined.position > 0].reset_index(drop=True)
    return examples, combined


def verify_run(run_dir, repo_root=ROOT, data_root=None):
    run_dir, repo_root = Path(run_dir).resolve(), Path(repo_root).resolve()
    data_root = Path(data_root).resolve() if data_root else repo_root / 'data'
    report = {'run_dir': str(run_dir), 'passed': False, 'errors': [], 'warnings': []}

    def require(condition, message):
        if not condition:
            report['errors'].append(message)

    def same_metrics(actual, expected, label):
        require(isinstance(actual, dict) and set(actual) == set(expected), f'{label}: metric keys differ')
        if not isinstance(actual, dict):
            return
        for key, want in expected.items():
            got = actual.get(key)
            require(isinstance(got, (int, float)) and math.isfinite(got)
                    and 0 <= got <= 1 and math.isclose(got, want, rel_tol=0, abs_tol=1e-12),
                    f'{label}: {key} differs ({got!r} versus {want!r})')

    try:
        for name in REQUIRED:
            require((run_dir / name).is_file(), f'Missing artifact: {name}')
        if report['errors']:
            return report
        config, environment, metrics, saved_hashes = [read_json(run_dir / name)
            for name in ['config.json', 'environment.json', 'metrics.json', 'sha256.json']]
        mode = config.get('mode', 'final')
        require(mode in ('tune', 'final'), 'Unknown run mode')
        if 'mode' in config or 'mode' in metrics:
            require(metrics.get('mode') == mode, 'Run mode differs between config and metrics')
        if 'mode' in config or 'config_sha256' in metrics:
            require(metrics.get('config_sha256') == digest(run_dir / 'config.json'), 'Configuration SHA256 mismatch')
        dataset = config['dataset']
        require(Path(dataset).name == dataset and dataset not in ('.', '..'), 'Invalid dataset name')
        if report['errors']:
            return report
        report.update(dataset=dataset, model=config['model_name'],
                      backend=metrics.get('backend'), seed=config['random_seed'], mode=mode)
        require(metrics.get('status') == 'completed', 'Run status is not completed')
        require(not (run_dir / 'failure.json').exists(), 'failure.json is present')
        for metric_key, config_key in [('dataset', 'dataset'), ('model', 'model_name'), ('seed', 'random_seed')]:
            require(metrics.get(metric_key) == config[config_key], f'{metric_key} differs between config and metrics')
        backend = config.get('ssd_backend', 'native')
        require(metrics.get('backend') == backend, 'Backend differs between config and metrics')
        require(config.get('test_all') == 0 and config.get('test_epoch') == -1,
                'Configuration is not fixed-candidate, single-final-test protocol')
        if mode == 'tune':
            require(metrics.get('test_evaluations') == 0, 'Tuning run records a test evaluation')
            require(not any(key in metrics for key in ['test', 'test_seconds', 'test_started_utc']),
                    'Tuning run contains test metrics or test timing')
            require(not (run_dir / 'test_predictions.npz').exists(), 'Tuning run contains test predictions')
            require((run_dir / 'last.pt').is_file(), 'Tuning run is missing its complete-epoch checkpoint')
        else:
            require(metrics.get('test_evaluations') == 1, 'Recorded test_evaluations is not one')
            require((run_dir / 'test_predictions.npz').is_file(), 'Final run is missing test predictions')
            if 'mode' in config:
                test_started = datetime.fromisoformat(metrics['test_started_utc'].replace('Z', '+00:00'))
                completed = datetime.fromisoformat(metrics['completed_utc'].replace('Z', '+00:00'))
                require(test_started.tzinfo is not None and completed.tzinfo is not None
                        and test_started <= completed, 'Final test timestamps are missing timezone or out of order')
                report['test_started_utc'] = metrics['test_started_utc']
        require(metrics.get('checkpoint_reload_verified') is True, 'Checkpoint reload was not recorded as verified')
        require(metrics.get('finite_loss_and_gradients') is True, 'Finite training loss/gradients were not recorded')
        expected_smoke = bool(config['max_train_batches'] or dataset.endswith('_smoke'))
        require(metrics.get('smoke_run') == expected_smoke, 'smoke_run does not reflect data/capped training')
        for field in ['python', 'platform', 'packages']:
            require(bool(environment.get(field)), f'Environment is missing {field}')
        packages = environment.get('packages', {})
        for package in ['torch', 'numpy', 'pandas']:
            require(bool(packages.get(package)), f'Environment is missing package version: {package}')
        if str(config.get('device', '')).startswith('cuda'):
            require(environment.get('cuda_available') is True and bool(environment.get('gpu'))
                    and bool(environment.get('torch_cuda')), 'CUDA configuration lacks a matching runtime record')
        if backend == 'mamba2':
            for package in ['mamba-ssm', 'causal-conv1d', 'triton']:
                require(bool(packages.get(package)), f'Official backend is missing package version: {package}')
            runtime = environment.get('mamba_runtime') or {}
            precision = runtime.get('precision') or {}
            guard = runtime.get('backward_guard') or {}
            requested_precision = config.get('ssd_triton_precision', 'tf32x3')
            require(runtime.get('precision_configured') is True
                    and precision.get('precision') == requested_precision
                    and environment.get('triton_fp32_precision') == requested_precision,
                    'Official runtime precision is missing or differs from configuration')
            require(bool(precision.get('cache_dir'))
                    and environment.get('triton_cache_dir') == precision.get('cache_dir'),
                    'Official runtime precision cache is missing or inconsistent')
            require(environment.get('torch_matmul_allow_tf32') is False
                    and environment.get('cudnn_allow_tf32') is False,
                    'Official run did not record the validated PyTorch precision switches')
            require(runtime.get('backward_guard_applied') is True
                    and str(guard.get('mamba_ssm_version', '')).split('+')[0] == '2.2.2'
                    and guard.get('mamba_ssm_version') == packages.get('mamba-ssm')
                    and guard.get('source_modified') is False
                    and guard.get('source_sha256') == '89024564abed0c852b57befccb9c1a75041419cce3ef714c0b9c3f0bce39bdc5',
                    'Official run lacks the verified Mamba 2.2.2 backward guard provenance')
            safe_tiles = {(32, 32), (64, 32), (64, 64), (128, 32), (128, 64), (128, 128)}
            actual_tiles = {(entry['kwargs']['BLOCK_SIZE_M'], entry['kwargs']['BLOCK_SIZE_N'])
                            for entry in guard.get('configs_after', [])}
            require(actual_tiles == safe_tiles and len(guard.get('configs_before', [])) == 9
                    and len(guard.get('configs_after', [])) == 6
                    and len(guard.get('configs_removed', [])) == 3,
                    'Official backward guard does not record the verified six safe configurations')
            report['mamba_runtime'] = runtime
        report['environment'] = {key: environment.get(key) for key in
                                 ['python', 'platform', 'gpu', 'torch_cuda', 'packages']}
        checkpoint_hash = digest(run_dir / 'best.pt')
        require(checkpoint_hash == metrics.get('checkpoint_sha256'), 'Checkpoint SHA256 mismatch')
        report['checkpoint_sha256'] = checkpoint_hash
        require(isinstance(metrics.get('parameter_count'), int) and metrics['parameter_count'] > 0,
                'Parameter count is missing or invalid')

        normalized_hashes = {str(key).replace('\\', '/'): value for key, value in saved_hashes.items()}
        require(all(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value)
                    for value in saved_hashes.values()), 'Invalid hash entry in sha256.json')
        data_dir = data_root / dataset
        source_hashes = {}
        for phase in PHASES:
            suffix = f'{dataset}/{phase}.csv'
            entries = [(key, value) for key, value in normalized_hashes.items()
                       if key == suffix or key.endswith('/' + suffix)]
            require(len(entries) == 1, f'Expected exactly one recorded hash for {suffix}')
            actual_hash = digest(data_dir / f'{phase}.csv')
            source_hashes[phase] = actual_hash
            if len(entries) == 1:
                require(actual_hash == entries[0][1], f'Source CSV SHA256 mismatch: {phase}.csv')
        manifest_path = data_root / 'manifests' / f'{dataset}.json'
        require(manifest_path.is_file(), 'Dataset manifest is missing')
        if manifest_path.is_file():
            manifest = read_json(manifest_path)
            for phase in PHASES:
                require(source_hashes[phase] == manifest['files'][f'{phase}.csv']['sha256'],
                        f'Current dataset manifest disagrees with {phase}.csv')
        report['source_csv_sha256'] = source_hashes
        code_matches, code_changed, code_missing = 0, [], []
        source_count = 0
        for name, recorded in normalized_hashes.items():
            if not name.startswith('src/'):
                continue
            source_count += 1
            current_file = repo_root / name
            if not current_file.is_file():
                code_missing.append(name)
            elif digest(current_file) == recorded:
                code_matches += 1
            else:
                code_changed.append(name)
        require(source_count > 0, 'No historical source-code hashes were recorded')
        report['current_code_comparison'] = {'recorded_files': source_count,
            'matching_files': code_matches, 'changed_files': code_changed, 'missing_files': code_missing,
            'required_to_match': False}
        if code_changed or code_missing:
            report['warnings'].append('Current source differs from this run; historical hashes are retained without invalidating results')

        examples, combined = ordered_examples(data_dir, config.get('sep', '\t'))
        split_counts = {phase: len(examples[phase]) for phase in PHASES}
        require(metrics.get('split_examples') == split_counts, 'Sequential split counts differ from frozen CSVs')
        vocabulary = int(combined.item_id.max()) + 1
        require(metrics.get('item_vocabulary_including_zero') == vocabulary, 'Item vocabulary does not match frozen CSVs')
        require(metrics.get('observed_users') == int(combined.user_id.nunique()), 'Observed user count differs from frozen CSVs')
        report['split_examples'] = split_counts

        topks = [int(value.strip()) for value in config['topk'].split(',')]
        names = [value.strip().upper() for value in config['metric'].split(',')]
        metric_keys = [f'{name}@{k}' for k in topks for name in names]
        if mode == 'final':
            test = examples['test']
            expected_negatives = np.asarray([ast.literal_eval(value) if isinstance(value, str) else value
                                            for value in test.neg_items], dtype=np.int64)
            with np.load(run_dir / 'test_predictions.npz', allow_pickle=False) as saved:
                required_arrays = {'predictions', 'user_id', 'item_id', 'neg_items'}
                require(required_arrays <= set(saved.files), 'NPZ is missing required arrays')
                if not required_arrays <= set(saved.files):
                    return report
                predictions = saved['predictions']
                require(predictions.shape == (len(test), 1 + expected_negatives.shape[1]), 'Prediction shape disagrees with candidate lists')
                require(expected_negatives.shape[1] == 99, 'Frozen test CSV does not contain 99 negatives per row')
                require(np.array_equal(saved['user_id'], test.user_id.to_numpy()), 'NPZ user IDs or row order differ from CSV/reader order')
                require(np.array_equal(saved['item_id'], test.item_id.to_numpy()), 'NPZ positive IDs or row order differ from CSV/reader order')
                require(np.array_equal(saved['neg_items'], expected_negatives), 'NPZ negative candidates or their order differ from CSV')
                require(bool(np.isfinite(predictions).all()), 'Predictions are nonfinite')
            require(bool((expected_negatives > 0).all() and (expected_negatives < vocabulary).all()),
                    'Negative candidate IDs are outside the vocabulary')
            require(not bool((expected_negatives == test.item_id.to_numpy()[:, None]).any()),
                    'Positive target occurs among its negatives')
            recomputed = independent_metrics(predictions, topks, names)
            same_metrics(metrics.get('test'), recomputed, 'Independent test metrics')
            report['recomputed_test_metrics'] = recomputed
            report['prediction_shape'] = list(predictions.shape)
            report['rows_with_duplicate_negatives'] = sum(len(set(row)) != len(row) for row in expected_negatives.tolist())
            report['prediction_artifact_sha256'] = digest(run_dir / 'test_predictions.npz')
        else:
            report['test_absence_verified'] = not any(key in metrics for key in ['test', 'test_seconds', 'test_started_utc']) and not (run_dir / 'test_predictions.npz').exists()
            report['dev_verification'] = 'Recorded epoch/best/reloaded consistency; no independent dev predictions are saved'

        records = metrics['epochs']
        require(0 < len(records) <= config['epoch'], 'Number of epoch records is invalid')
        if not records:
            return report
        require([record['epoch'] for record in records] == list(range(1, len(records) + 1)), 'Epoch numbering is not consecutive')
        full_steps = math.ceil(split_counts['train'] / config['batch_size'])
        expected_steps = min(full_steps, config['max_train_batches']) if config['max_train_batches'] else full_steps
        expected_examples = min(split_counts['train'], expected_steps * config['batch_size'])
        for record in records:
            label = f"Epoch {record['epoch']}"
            require(record['steps'] == expected_steps, f'{label}: step count disagrees with cap/batch size')
            require(record['examples'] == expected_examples, f'{label}: actual example count disagrees with cap/batch size')
            for field in ['loss', 'first_batch_loss', 'last_batch_loss', 'train_seconds', 'dev_seconds']:
                value = record.get(field)
                require(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0,
                        f'{label}: invalid {field}')
            same_metrics(record['dev'], {key: record['dev'].get(key) for key in metric_keys}, f'{label} dev')
        main = config['main_metric']
        best_index = max(range(len(records)), key=lambda index: records[index]['dev'][main])
        require(metrics.get('best_epoch') == records[best_index]['epoch'], 'best_epoch is not the first maximum of the configured dev metric')
        same_metrics(metrics.get('dev'), records[best_index]['dev'], 'Selected/reloaded dev metrics')
        require(metrics.get('total_steps') == sum(record['steps'] for record in records), 'total_steps does not sum epoch records')
        require(metrics.get('total_training_examples') == sum(record['examples'] for record in records), 'total_training_examples does not sum epoch records')
        patience = config.get('early_stop', 0)
        running_best, running_epoch = -float('inf'), 0
        for index, record in enumerate(records):
            if record['dev'][main] > running_best:
                running_best, running_epoch = record['dev'][main], record['epoch']
            if index < len(records) - 1 and patience > 0:
                require(record['epoch'] - running_epoch < patience, 'Training continued beyond its early-stop boundary')
        require(len(records) == config['epoch'] or (patience > 0 and len(records) - running_epoch >= patience),
                'Completed run ended before the epoch limit or early-stop boundary')
        if 'new_training_steps' in metrics:
            expected_new = 0 if metrics.get('training_origin') else metrics['total_steps']
            require(metrics['new_training_steps'] == expected_new, 'new_training_steps disagrees with training origin')
        if metrics.get('training_origin'):
            origin = metrics['training_origin']
            require(mode == 'final', 'Only final evaluation can promote a tuning checkpoint')
            require(origin.get('checkpoint_sha256') == checkpoint_hash, 'Promoted checkpoint differs from recorded training origin')
            source_name = str(origin.get('run_dir', '')).replace('\\', '/').rstrip('/').split('/')[-1]
            candidates = [Path(origin.get('run_dir', '')), run_dir.parent / source_name, repo_root / 'results' / source_name]
            candidates.extend((repo_root / 'results').glob('**/' + source_name))
            source = next((path for path in candidates if path.is_dir() and (path / 'metrics.json').is_file()), None)
            if source is None:
                require(False, 'Training-origin directory is unavailable locally; copy the tuning artifacts to verify promotion provenance')
            else:
                source_metrics = read_json(source / 'metrics.json')
                source_config = read_json(source / 'config.json')
                origin_hashes = {str(key).replace('\\', '/'): value for key, value in read_json(source / 'sha256.json').items()}
                require(source_metrics.get('status') == 'completed' and source_metrics.get('mode') == 'tune'
                        and source_metrics.get('test_evaluations') == 0 and 'test' not in source_metrics,
                        'Training origin is not a completed dev-only run')
                require(digest(source / 'metrics.json') == origin.get('metrics_sha256'), 'Training-origin metrics SHA256 mismatch')
                require(digest(source / 'best.pt') == checkpoint_hash, 'Training-origin checkpoint SHA256 mismatch')
                require(source_metrics.get('config_sha256') == digest(source / 'config.json'), 'Training-origin config SHA256 mismatch')
                require(origin_hashes == normalized_hashes, 'Promoted code/data hashes differ from training origin')
                controls = {'output_dir', 'gpu', 'evaluate_from', 'stop_file', 'torch_threads', 'mode', 'resume', 'model_path', 'log_file', 'device', 'train'}
                require(all(config.get(key) == value for key, value in source_config.items() if key not in controls),
                        'Promoted hyperparameters differ from training origin')
                require(metrics['epochs'] == source_metrics.get('epochs') and metrics['best_epoch'] == source_metrics.get('best_epoch'),
                        'Promoted selection/training records differ from training origin')
                report['training_origin_verified'] = str(source.resolve())
        report['training'] = {'epochs_completed': len(records), 'best_epoch': metrics['best_epoch'],
                              'steps_per_epoch': expected_steps, 'examples_per_epoch': expected_examples,
                              'total_steps': metrics['total_steps'], 'total_training_examples': metrics['total_training_examples']}
        if not report['errors']:
            artifacts = ['config.json', 'environment.json', 'sha256.json', 'metrics.json', 'best.pt']
            if mode == 'final':
                artifacts.append('test_predictions.npz')
            report['artifacts_sha256'] = {name: digest(run_dir / name) for name in artifacts}
        report['passed'] = not report['errors']
    except Exception as exc:
        report['errors'].append(f'{type(exc).__name__}: {exc}')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dirs', nargs='+', help='Run directories or glob patterns')
    parser.add_argument('--repo-root', type=Path, default=ROOT)
    parser.add_argument('--data-root', type=Path, help='Local frozen datasets, default: repo-root/data')
    parser.add_argument('--output', type=Path, help='Write the JSON summary here as well as stdout')
    args = parser.parse_args(argv)
    paths = []
    for value in args.run_dirs:
        matches = sorted(glob.glob(value))
        paths.extend(Path(path).resolve() for path in (matches or [value]))
    paths = list(dict.fromkeys(paths))
    runs = [verify_run(path, args.repo_root, args.data_root) for path in paths]
    summary = {'verified_utc': datetime.now(timezone.utc).isoformat(), 'verifier_sha256': digest(__file__),
               'all_passed': all(run['passed'] for run in runs), 'run_count': len(runs),
               'passed_count': sum(run['passed'] for run in runs),
               'validation_scope': 'Artifact hashes, runtime/config consistency, frozen data, recorded training/checkpoint selection, tune test-absence or final independent test-metric/candidate checks, and available promotion provenance; no checkpoint re-inference',
               'runs': runs}
    output = json.dumps(summary, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding='utf-8')
    print(output, end='')
    return 0 if summary['all_passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
