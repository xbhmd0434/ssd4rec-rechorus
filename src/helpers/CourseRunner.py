"""Bounded training with ReChorus candidate scoring and dev-only selection."""

import logging
import math
import json
import os
from pathlib import Path
import random
from datetime import datetime, timezone
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from helpers.BaseRunner import BaseRunner
from utils import utils


class TrainingPaused(RuntimeError):
    pass


class CourseRunner(BaseRunner):
    def __init__(self, args):
        super().__init__(args)
        self.max_train_batches = args.max_train_batches
        self.records = []
        self.mode = getattr(args, 'mode', 'final')
        self.output_dir = Path(args.output_dir) if getattr(args, 'output_dir', None) else None
        self.resume = getattr(args, 'resume', False)
        self.stop_file = Path(args.stop_file) if getattr(args, 'stop_file', None) else None

    @staticmethod
    def synchronize(device):
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def loader(self, dataset, training=False):
        return DataLoader(
            dataset, batch_size=self.batch_size if training else self.eval_batch_size,
            shuffle=training, num_workers=self.num_workers,
            collate_fn=dataset.collate_batch, pin_memory=bool(self.pin_memory))

    def fit(self, dataset, epoch=-1):
        model = dataset.model
        if model.optimizer is None:
            model.optimizer = self._build_optimizer(model)
        self.synchronize(model.device)
        start = perf_counter()
        dataset.actions_before_epoch()
        model.train()
        if hasattr(model, 'set_training_epoch'):
            model.set_training_epoch(epoch, self.epoch)
        losses, examples, term_sums = [], 0, {}
        for step, batch in enumerate(self.loader(dataset, training=True)):
            if self.max_train_batches and step >= self.max_train_batches:
                break
            batch = utils.batch_to_gpu(batch, model.device)
            item_ids = batch['item_id']
            indices = torch.rand(item_ids.shape, device=item_ids.device).argsort(dim=-1)
            batch['item_id'] = item_ids.gather(1, indices)
            model.optimizer.zero_grad(set_to_none=True)
            output = model(batch)
            score_keys = output.get('candidate_score_keys', ('prediction',))
            if 'prediction' not in score_keys or len(set(score_keys)) != len(score_keys):
                raise ValueError('Candidate score fields must uniquely include prediction.')
            for key in score_keys:
                prediction = output[key]
                if prediction.shape != item_ids.shape:
                    raise ValueError('Candidate score shape differs: ' + key)
                output[key] = torch.zeros_like(prediction).scatter(1, indices, prediction)
            loss = model.loss(output)
            loss_value = loss.detach().item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch}, step {step}')
            loss.backward()
            finite = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
            if finite and not torch.stack(finite).all():
                raise FloatingPointError(f'Nonfinite gradient at epoch {epoch}, step {step}')
            model.optimizer.step()
            count = item_ids.shape[0]
            losses.append((loss_value, count))
            examples += count
            for key, value in getattr(model, 'last_loss_terms', {}).items():
                term_sums[key] = term_sums.get(key, 0.) + float(value) * count
        if not losses:
            raise ValueError('No training batches were produced.')
        self.synchronize(model.device)
        elapsed = perf_counter() - start
        return {'loss': sum(loss * n for loss, n in losses) / examples,
                'first_batch_loss': losses[0][0], 'last_batch_loss': losses[-1][0],
                'steps': len(losses), 'examples': examples, 'train_seconds': elapsed,
                **({'loss_terms': {k: v / examples for k, v in term_sums.items()}} if term_sums else {})}

    @torch.inference_mode()
    def predict(self, dataset, save_prediction=False):
        model = dataset.model
        model.eval()
        predictions = []
        for batch in self.loader(dataset):
            output = model(utils.batch_to_gpu(batch, model.device))['prediction']
            prediction = output.cpu().numpy()
            if not np.isfinite(prediction).all():
                raise FloatingPointError(f'Nonfinite {dataset.phase} predictions')
            predictions.append(prediction)
        if not predictions:
            raise ValueError(f'No {dataset.phase} examples.')
        return np.concatenate(predictions)

    def save_progress(self, model, best_epoch, best_dev):
        if self.output_dir is None:
            return
        rng = {'python': random.getstate(), 'numpy': np.random.get_state(),
               'torch': torch.get_rng_state(),
               'cuda': torch.cuda.get_rng_state_all() if model.device.type == 'cuda' else None}
        state = {'model': model.state_dict(), 'optimizer': model.optimizer.state_dict(),
                 'best_model': torch.load(model.model_path, map_location='cpu', weights_only=True),
                 'records': self.records, 'best_epoch': best_epoch, 'best_dev': best_dev, 'rng': rng}
        temporary = self.output_dir / 'last.pt.tmp'
        torch.save(state, temporary)
        os.replace(temporary, self.output_dir / 'last.pt')
        progress = {'status': 'training', 'mode': self.mode, 'epoch': len(self.records),
                    'best_epoch': best_epoch, 'best_dev': best_dev,
                    'total_steps': sum(r['steps'] for r in self.records), 'epochs': self.records}
        temporary = self.output_dir / 'progress.json.tmp'
        temporary.write_text(json.dumps(progress, indent=2) + '\n', encoding='utf-8')
        os.replace(temporary, self.output_dir / 'progress.json')

    def train(self, data_dict):
        model = data_dict['train'].model
        best_score, best_epoch, best_dev = -float('inf'), 0, None
        if self.resume:
            # last.pt is produced by this runner and contains trusted local RNG/optimizer state.
            state = torch.load(self.output_dir / 'last.pt', map_location='cpu', weights_only=False)
            model.load_state_dict(state['model'])
            model.optimizer = self._build_optimizer(model)
            model.optimizer.load_state_dict(state['optimizer'])
            torch.save(state['best_model'], model.model_path)
            self.records = state['records']
            best_epoch, best_dev = state['best_epoch'], state['best_dev']
            best_score = best_dev[self.main_metric]
            random.setstate(state['rng']['python'])
            np.random.set_state(state['rng']['numpy'])
            torch.set_rng_state(state['rng']['torch'])
            if state['rng']['cuda'] is not None:
                torch.cuda.set_rng_state_all(state['rng']['cuda'])
            logging.info('Resumed after epoch %d with optimizer and RNG state', len(self.records))
        if model.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(model.device)
        for epoch in range(len(self.records) + 1, self.epoch + 1):
            if self.early_stop > 0 and epoch - 1 - best_epoch >= self.early_stop and best_epoch > 0:
                break
            if self.stop_file is not None and self.stop_file.exists():
                raise TrainingPaused('STOP file found; resume from the last complete epoch.')
            record = self.fit(data_dict['train'], epoch)
            self.synchronize(model.device)
            start = perf_counter()
            dev = self.evaluate(data_dict['dev'], self.topk, self.metrics)
            self.synchronize(model.device)
            record.update(epoch=epoch, dev=dev, dev_seconds=perf_counter() - start)
            self.records.append(record)
            if dev[self.main_metric] > best_score:
                best_score, best_epoch, best_dev = dev[self.main_metric], epoch, dev
                if self.output_dir is None:
                    model.save_model()
                else:
                    temporary = self.output_dir / 'best.pt.tmp'
                    torch.save(model.state_dict(), temporary)
                    os.replace(temporary, model.model_path)
            if model.device.type == 'cuda':
                record['peak_allocated_memory_mib'] = torch.cuda.max_memory_allocated(model.device) / 2**20
            logging.info('epoch=%d loss=%.6f steps=%d train=%.2fs dev=%s',
                         epoch, record['loss'], record['steps'], record['train_seconds'], dev)
            self.save_progress(model, best_epoch, best_dev)
            if self.early_stop > 0 and epoch - best_epoch >= self.early_stop:
                break
        if best_epoch == 0:
            raise RuntimeError('Training did not produce a valid checkpoint.')
        if self.stop_file is not None and self.stop_file.exists():
            raise TrainingPaused('STOP file found after checkpoint; evaluation deferred.')
        result = {'best_epoch': best_epoch, 'dev': best_dev,
                  'epochs': self.records, 'total_steps': sum(r['steps'] for r in self.records),
                  'total_training_examples': sum(r['examples'] for r in self.records),
                  'finite_loss_and_gradients': True}
        return self.finish(data_dict, result)

    def finish(self, data_dict, result):
        model = data_dict['train'].model
        best_dev = result['dev']
        model.load_state_dict(torch.load(model.model_path, map_location=model.device,
                                         weights_only=True))
        restored_dev = self.evaluate(data_dict['dev'], self.topk, self.metrics)
        if any(abs(restored_dev[key] - best_dev[key]) > 1e-10 for key in best_dev):
            raise AssertionError('Reloaded checkpoint does not reproduce selected dev metrics.')
        result.update(dev=restored_dev, checkpoint_reload_verified=True, test_evaluations=0,
                      mode=self.mode)
        if model.device.type == 'cuda':
            result.setdefault('peak_allocated_memory_mib', max(
                [r.get('peak_allocated_memory_mib', 0) for r in result['epochs']] +
                [torch.cuda.max_memory_allocated(model.device) / 2**20]))
        if self.mode == 'tune':
            logging.info('best_epoch=%d dev=%s; tune completed without test evaluation', result['best_epoch'], restored_dev)
            return result, None
        # The test split is scored exactly once, after selecting and reloading by dev.
        self.synchronize(model.device)
        start = perf_counter()
        test_started_utc = datetime.now(timezone.utc).isoformat()
        test_predictions = self.predict(data_dict['test'])
        self.synchronize(model.device)
        test_seconds = perf_counter() - start
        test = self.evaluate_method(test_predictions, self.topk, self.metrics)
        logging.info('best_epoch=%d final_test=%s', result['best_epoch'], test)
        result.update(test=test, test_seconds=test_seconds, test_evaluations=1,
                      test_started_utc=test_started_utc)
        return result, test_predictions
