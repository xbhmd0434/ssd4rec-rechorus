# -*- coding: UTF-8 -*-
"""Warm-start runner for SSD4RecRepeatToken (supports both dev-only tune and final modes)."""

import argparse
import hashlib
import importlib
from pathlib import Path
import sys

import torch

import run_course as course
from helpers.CourseRunner import CourseRunner
from helpers.SeqReader import SeqReader


def create_model_class(name):
    allowed = ('SSD4Rec', 'SSD4RecGated', 'SSD4RecRepeat', 'SSD4RecRepeatConstant', 'SSD4RecRepeatToken', 'SSD4RecRepeatInterest')
    if name not in allowed:
        raise ValueError(f'Expected one of {allowed}.')
    base = getattr(importlib.import_module('models.sequential.' + name), name)

    class WarmStarted(base):
        def __init__(self, args, corpus):
            super().__init__(args, corpus)
            if not args.warm_start:
                return
            source = Path(args.warm_start).resolve()
            if course.digest(source) != args.warm_start_sha256.lower():
                raise ValueError('Warm-start checkpoint SHA256 mismatch.')
            state = torch.load(source, map_location='cpu', weights_only=True)
            current = self.state_dict()
            if 'item_embedding.weight' not in state or any('gate' in k or 'repeat_' in k for k in state):
                raise ValueError('Warm-start source must be an ungated SSD4Rec checkpoint.')
            for key, value in state.items():
                if key not in current or current[key].shape != value.shape:
                    raise ValueError('Warm-start backbone mismatch: ' + key)
            backbone_keys = {k for k in current if 'gate' not in k and not k.startswith('repeat_')}
            if set(state) != backbone_keys:
                raise ValueError('Warm-start source does not cover exactly the common backbone.')
            self.load_state_dict(state, strict=False)
            joined = hashlib.sha256()
            for key in sorted(state):
                joined.update(key.encode('utf-8'))
                joined.update(self.state_dict()[key].detach().cpu().contiguous().numpy().tobytes())
            self.warm_start_evidence = dict(
                checkpoint=str(source),
                checkpoint_sha256=args.warm_start_sha256,
                common_backbone_sha256=joined.hexdigest(),
                common_tensors=len(state),
                scope='Backbone starts from identical baseline tensors; token/segment gates initialize separately.',
            )
            output = Path(args.output_dir)
            if output.is_dir() and not (output / 'initial_state.json').exists():
                course.write_json(output / 'initial_state.json', self.warm_start_evidence)

    return WarmStarted


def parse_args():
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument(
        '--model_name',
        choices=['SSD4Rec', 'SSD4RecGated', 'SSD4RecRepeat', 'SSD4RecRepeatConstant', 'SSD4RecRepeatToken', 'SSD4RecRepeatInterest'],
        default='SSD4RecRepeatToken',
    )
    selected, _ = selector.parse_known_args()
    cls = create_model_class(selected.model_name)
    parser = argparse.ArgumentParser(parents=[selector], allow_abbrev=False)
    parser.add_argument('--warm_start', default='', help='Optional pretrained SSD4Rec best.pt for warm start.')
    parser.add_argument('--warm_start_sha256', default='')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--random_seed', type=int, default=2024)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--mode', choices=['tune', 'final'], default='tune')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop_file', default='')
    parser.add_argument('--torch_threads', type=int, default=1)
    parser.add_argument('--max_train_batches', type=int, default=0)
    SeqReader.parse_data_args(parser)
    CourseRunner.parse_runner_args(parser)
    cls.parse_model_args(parser)
    parser.set_defaults(
        model_name=selected.model_name,
        path=str(course.ROOT / 'data'),
        epoch=10,
        batch_size=32,
        eval_batch_size=32,
        num_workers=0,
        topk='10,20',
        main_metric='NDCG@10',
        check_epoch=0,
        test_epoch=-1,
        history_max=50,
        evaluate_from='',
    )
    args = parser.parse_args()
    if min(args.epoch, args.batch_size, args.eval_batch_size, args.torch_threads) < 1 or args.max_train_batches < 0:
        parser.error('Invalid training budget.')
    if args.test_all or args.test_epoch != -1 or args.model_path:
        parser.error('Use fixed candidates and output_dir checkpoint paths.')
    if args.model_name != 'SSD4Rec' and (args.direction_gate != 'off' or args.temporal_gate != 'dynamic'):
        parser.error('Expected temporal_gate=dynamic and direction_gate=off.')
    if args.warm_start:
        if not args.warm_start_sha256:
            parser.error('--warm_start_sha256 is required when --warm_start is set.')
        if args.model_name.startswith('SSD4RecRepeat'):
            if Path(args.repeat_reference).resolve() != Path(args.warm_start).resolve():
                parser.error('Evidence and warm start must use the same baseline checkpoint.')
            if args.repeat_reference_sha256.lower() != args.warm_start_sha256.lower():
                parser.error('Evidence and warm-start hashes must match.')
    return args, cls


class SafeModeRunner(CourseRunner):
    def predict(self, dataset, save_prediction=False):
        if self.mode == 'tune' and dataset.phase == 'test':
            raise RuntimeError('Test evaluation is forbidden when mode=tune.')
        return super().predict(dataset, save_prediction)


if __name__ == '__main__':
    course.CourseRunner = SafeModeRunner
    course.parse_args = parse_args
    sys.exit(course.main())
