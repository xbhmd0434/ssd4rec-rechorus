"""Train a baseline model from the repository root."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import traceback

import numpy as np
import torch

from helpers.SeqReader import SeqReader
from helpers.CourseRunner import CourseRunner, TrainingPaused
from utils import utils


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def parse_args():
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument('--model_name', choices=['SSD4Rec', 'SSD4RecGated', 'SASRec', 'GRU4Rec'], default='SSD4Rec')
    selector.add_argument('--evaluate_from', default='', help='Evaluate a completed dev-only run after configuration freeze.')
    selected, _ = selector.parse_known_args()
    source_config = None
    if selected.evaluate_from:
        source_config = json.loads((Path(selected.evaluate_from) / 'config.json').read_text(encoding='utf-8'))
        if '--model_name' in sys.argv and selected.model_name != source_config['model_name']:
            selector.error('evaluate_from model conflicts with model_name.')
        selected.model_name = source_config['model_name']
    cls = getattr(importlib.import_module('models.sequential.' + selected.model_name), selected.model_name)
    parser = argparse.ArgumentParser(parents=[selector], allow_abbrev=False)
    parser.add_argument('--gpu', default='0', help='CUDA device index; use an empty string for CPU.')
    parser.add_argument('--random_seed', type=int, default=2024)
    parser.add_argument('--output_dir', required=True, help='A new directory for this run.')
    parser.add_argument('--mode', choices=['tune', 'final'], default='final')
    parser.add_argument('--resume', action='store_true', help='Resume the last completed epoch in output_dir.')
    parser.add_argument('--stop_file', default='', help='Pause at an epoch boundary if this file exists.')
    parser.add_argument('--torch_threads', type=int, default=1)
    parser.add_argument('--max_train_batches', type=int, default=0,
                        help='Steps per epoch; zero runs the complete training split.')
    SeqReader.parse_data_args(parser)
    CourseRunner.parse_runner_args(parser)
    cls.parse_model_args(parser)
    parser.set_defaults(model_name=selected.model_name, path=str(ROOT / 'data'), epoch=3, batch_size=32, eval_batch_size=32,
                        num_workers=0, topk='10,20', main_metric='NDCG@10',
                        check_epoch=0, test_epoch=-1, history_max=50)
    args = parser.parse_args()
    if source_config is not None:
        controls = {name: getattr(args, name) for name in
                    ['output_dir', 'gpu', 'evaluate_from', 'stop_file', 'torch_threads']}
        vars(args).update(source_config)
        vars(args).update(controls)
        args.mode, args.resume, args.model_path = 'final', False, ''
    if args.epoch < 1 or args.max_train_batches < 0 or args.batch_size < 1 or args.eval_batch_size < 1:
        parser.error('Epoch/batch sizes must be positive; max_train_batches must be nonnegative.')
    if args.test_all or args.test_epoch != -1:
        parser.error('This entry point uses fixed candidates and a single final test evaluation.')
    if args.optimizer not in ['Adam', 'AdamW', 'SGD', 'Adagrad', 'Adadelta']:
        parser.error('Unsupported optimizer.')
    metrics = [m.strip().upper() for m in args.metric.split(',')]
    if args.main_metric not in [f'{m}@{k}' for m in metrics for k in args.topk.split(',')]:
        parser.error('main_metric must be included in metric and topk.')
    if args.model_path:
        parser.error('The checkpoint is stored inside output_dir; omit model_path.')
    if args.torch_threads < 1:
        parser.error('torch_threads must be positive.')
    return args, cls


def environment():
    backend = sys.modules.get('utils.ssd_backend')
    cuda_available = torch.cuda.is_available() and torch.cuda.device_count() > 0
    packages = {}
    for name in ['torch', 'numpy', 'pandas', 'einops', 'triton', 'mamba-ssm', 'causal-conv1d']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        provenance = ROOT / 'PROVENANCE.json'
        commit = json.loads(provenance.read_text(encoding='utf-8'))['rechorus']['commit'] if provenance.exists() else None
    return {'python': sys.version, 'platform': platform.platform(), 'packages': packages,
            'torch_cuda': torch.version.cuda, 'cuda_available': cuda_available,
            'gpu': torch.cuda.get_device_name(0) if cuda_available else None,
            'triton_fp32_precision': os.environ.get('TRITON_F32_DEFAULT'),
            'triton_cache_dir': os.environ.get('TRITON_CACHE_DIR'),
            'torch_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'torch_threads': torch.get_num_threads(), 'torch_interop_threads': torch.get_num_interop_threads(),
            'mamba_runtime': backend.get_mamba_runtime_status() if backend is not None else None,
            'rechorus_base_commit': commit}


def main(parse=parse_args, runner_class=CourseRunner):
    args, cls = parse()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.device = torch.device('cuda' if args.gpu else 'cpu')
    if args.gpu and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable. Use --gpu "" for CPU.')
    output = Path(args.output_dir).resolve()
    if args.resume:
        original = json.loads((output / 'config.json').read_text(encoding='utf-8'))
        ignored = {'output_dir', 'log_file', 'model_path', 'device', 'train', 'resume', 'stop_file'}
        different = [key for key in vars(args) if key not in ignored and original.get(key) != getattr(args, key)]
        if different:
            raise ValueError('Resume configuration differs: ' + ', '.join(different))
        if (output / 'metrics.json').exists():
            raise ValueError('This run already completed; do not resume it.')
        if not (output / 'last.pt').is_file():
            raise ValueError('No completed epoch checkpoint is available to resume.')
    else:
        output.mkdir(parents=True, exist_ok=False)
    args.output_dir = str(output)
    args.model_path, args.log_file, args.train = str(output / 'best.pt'), str(output / 'run.log'), 1
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.FileHandler(args.log_file, encoding='utf-8'), logging.StreamHandler()])
    if not args.resume:
        write_json(output / 'config.json', vars(args))
    files = list((ROOT / 'src').rglob('*.py'))
    files += [Path(args.path) / args.dataset / f'{phase}.csv' for phase in ['train', 'dev', 'test']]
    hashes = {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): digest(p) for p in files}
    if args.resume:
        recorded = json.loads((output / 'sha256.json').read_text(encoding='utf-8'))
        if recorded != hashes:
            raise ValueError('Code or data changed since this run started; refusing to mix versions.')
        for name in ['failure.json', 'paused.json', 'interrupted.json']:
            marker = output / name
            if marker.exists():
                history = output / 'attempt_history'
                history.mkdir(exist_ok=True)
                stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                marker.rename(history / f'{marker.stem}-{stamp}.json')
    else:
        write_json(output / 'sha256.json', hashes)
    if not args.resume:
        write_json(output / 'environment.json', environment())
    try:
        utils.init_seed(args.random_seed)
        corpus = SeqReader(args)
        model = cls(args, corpus).to(args.device)
        # Backend construction can select Triton precision; record the active policy.
        active_environment = environment()
        if args.resume:
            previous_environment = json.loads((output / 'environment.json').read_text(encoding='utf-8'))
            frozen_keys = ['packages', 'torch_cuda', 'gpu', 'torch_threads', 'torch_interop_threads',
                           'triton_fp32_precision', 'torch_matmul_allow_tf32', 'cudnn_allow_tf32']
            changed = [key for key in frozen_keys if previous_environment.get(key) != active_environment.get(key)]
            if changed:
                raise ValueError('Resume environment changed: ' + ', '.join(changed))
        environment_path = output / ('resume-environment.json' if args.resume else 'environment.json')
        write_json(environment_path, active_environment)
        datasets = {phase: cls.Dataset(model, corpus, phase) for phase in ['train', 'dev', 'test']}
        for phase, dataset in datasets.items():
            if phase != 'test' or args.mode == 'final':
                dataset.prepare()
        logging.info('model=%s parameters=%d device=%s', args.model_name, model.count_variables(), args.device)
        runner = runner_class(args)
        if args.evaluate_from:
            source = Path(args.evaluate_from).resolve()
            source_metrics = json.loads((source / 'metrics.json').read_text(encoding='utf-8'))
            source_hashes = json.loads((source / 'sha256.json').read_text(encoding='utf-8'))
            if (source_metrics.get('status') != 'completed' or source_metrics.get('mode') != 'tune'
                    or source_metrics.get('test_evaluations') != 0):
                raise ValueError('evaluate_from requires a completed dev-only tuning run.')
            if any(source_metrics.get(key) != value for key, value in
                   [('model', args.model_name), ('dataset', args.dataset), ('seed', args.random_seed)]):
                raise ValueError('Source metrics and configuration disagree on model/dataset/seed.')
            if digest(source / 'config.json') != source_metrics.get('config_sha256'):
                raise ValueError('Source configuration integrity check failed.')
            if source_hashes != hashes or digest(source / 'best.pt') != source_metrics['checkpoint_sha256']:
                raise ValueError('Source checkpoint/code/data integrity check failed.')
            shutil.copy2(source / 'best.pt', output / 'best.pt')
            result, predictions = runner.finish(datasets, source_metrics.copy())
            result['training_origin'] = {'run_dir': str(source), 'metrics_sha256': digest(source / 'metrics.json'),
                                         'checkpoint_sha256': digest(source / 'best.pt')}
            result['new_training_steps'] = 0
        else:
            result, predictions = runner.train(datasets)
            result['new_training_steps'] = result['total_steps']
        result.update(status='completed', completed_utc=datetime.now(timezone.utc).isoformat(),
                      model=args.model_name, backend=getattr(args, 'ssd_backend', 'native'),
                      dataset=args.dataset, seed=args.random_seed,
                      parameter_count=model.count_variables(),
                      split_examples={phase: len(data) for phase, data in datasets.items()},
                      item_vocabulary_including_zero=int(corpus.n_items),
                      observed_users=int(corpus.all_df.user_id.nunique()),
                      protocol='ReChorus BPR; fixed candidates; pessimistic ties; dev-selected checkpoint',
                      smoke_run=bool(args.max_train_batches or args.dataset.endswith('_smoke')),
                      config_sha256=digest(output / 'config.json'),
                      checkpoint_sha256=digest(output / 'best.pt'))
        if predictions is not None:
            np.savez_compressed(output / 'test_predictions.npz', predictions=predictions,
                                user_id=np.asarray(datasets['test'].data['user_id']),
                                item_id=np.asarray(datasets['test'].data['item_id']),
                                neg_items=np.asarray(datasets['test'].data['neg_items']))
        write_json(output / 'metrics.json', result)
    except TrainingPaused as exc:
        write_json(output / 'paused.json', {'status': 'paused', 'reason': str(exc)})
        logging.info('%s', exc)
        return 3
    except KeyboardInterrupt:
        write_json(output / 'interrupted.json', {'status': 'interrupted', 'resume': 'last complete epoch'})
        return 130
    except Exception:
        write_json(output / 'failure.json', {'status': 'failed', 'traceback': traceback.format_exc()})
        logging.exception('Run failed')
        raise
    return 0


if __name__ == '__main__':
    sys.exit(main())
