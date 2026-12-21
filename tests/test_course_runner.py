"""Exercise runner behavior without expensive recommendation training."""

import argparse
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from helpers.CourseRunner import CourseRunner
from models.BaseModel import GeneralModel


def runner_args(directory, **overrides):
    args = CourseRunner.parse_runner_args(argparse.ArgumentParser()).parse_args([])
    options = dict(train=1, epoch=3, lr=.1, optimizer='SGD', batch_size=2,
                   eval_batch_size=2, num_workers=0, max_train_batches=0,
                   topk='1', metric='NDCG,HR', main_metric='NDCG@1',
                   log_file=str(Path(directory) / 'run.log'), early_stop=0)
    options.update(overrides)
    for key, value in options.items():
        setattr(args, key, value)
    return args


class _ScoreModel(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.weights = nn.Parameter(torch.tensor([0., .2, -.3, .1, .6, -.4]))
        self.device = torch.device('cpu')
        self.model_path = str(checkpoint)
        self.optimizer = None
        self.saved_values = []

    def forward(self, batch):
        return {'prediction': self.weights[batch['item_id']]}

    def loss(self, output):
        return GeneralModel.loss(self, output)

    def customize_parameters(self):
        return [{'params': [self.weights]}]

    def save_model(self):
        self.saved_values.append(self.weights.detach().clone())
        torch.save(self.state_dict(), self.model_path)


class _Examples:
    def __init__(self, model, phase='train'):
        self.model, self.phase = model, phase
        self.items = torch.tensor([[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 1, 5], [5, 2, 1]])
        self.history = [[1], [1, 2], [1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 4, 5]]
        self.resamples = 0

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return {'item_id': self.items[index]}

    def collate_batch(self, examples):
        return {'item_id': torch.stack([sample['item_id'] for sample in examples])}

    def actions_before_epoch(self):
        self.resamples += 1


class RunnerFitTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_candidate_shuffle_scatter_preserves_bpr_gradient(self):
        with tempfile.TemporaryDirectory() as directory:
            model = _ScoreModel(Path(directory) / 'best.pt')
            dataset = _Examples(model)
            runner = CourseRunner(runner_args(directory, batch_size=5))
            initial = model.weights.detach().clone()
            reference = model.loss({'prediction': model.weights[dataset.items]})
            expected_grad = torch.autograd.grad(reference, model.weights)[0]
            result = runner.fit(dataset, epoch=1)
            torch.testing.assert_close(model.weights, initial - runner.learning_rate * expected_grad)
            self.assertEqual(result['steps'], 1)
            self.assertEqual(result['examples'], 5)
            self.assertAlmostEqual(result['loss'], reference.item(), places=6)

    def test_cap_counts_actual_training_samples_without_shortening_histories(self):
        with tempfile.TemporaryDirectory() as directory:
            model = _ScoreModel(Path(directory) / 'best.pt')
            dataset = _Examples(model)
            original_history = [row.copy() for row in dataset.history]
            runner = CourseRunner(runner_args(directory, max_train_batches=2, batch_size=2))
            record = runner.fit(dataset, epoch=1)
            self.assertEqual((record['steps'], record['examples']), (2, 4))
            self.assertEqual(dataset.history, original_history)
            self.assertEqual(len(dataset), 5)
            self.assertEqual(dataset.resamples, 1)

    def test_full_epoch_weights_loss_by_examples_including_partial_last_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            model = _ScoreModel(Path(directory) / 'best.pt')
            dataset = _Examples(model)
            runner = CourseRunner(runner_args(directory, batch_size=2, lr=0.))
            expected = model.loss({'prediction': model.weights[dataset.items]}).item()
            record = runner.fit(dataset, epoch=1)
            self.assertEqual((record['steps'], record['examples']), (3, 5))
            self.assertAlmostEqual(record['loss'], expected, places=6)

    def test_nonfinite_predictions_fail_before_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            model = _ScoreModel(Path(directory) / 'best.pt')
            with torch.no_grad():
                model.weights[1] = torch.nan
            runner = CourseRunner(runner_args(directory))
            with self.assertRaisesRegex(FloatingPointError, 'Nonfinite test predictions'):
                runner.predict(_Examples(model, phase='test'))


class _ScriptedSelection(CourseRunner):
    """Known validation ties, while exercising the real selection/reload code."""
    def __init__(self, args):
        super().__init__(args)
        self.test_calls = 0
        self.dev_checkpoint_values = []

    def fit(self, dataset, epoch=-1):
        with torch.no_grad():
            dataset.model.weights[0] = float(epoch)
        return {'loss': 1 / epoch, 'steps': 2, 'examples': 4, 'train_seconds': 0.}

    def evaluate(self, dataset, topks, metrics):
        self.assert_dev_phase(dataset)
        marker = int(dataset.model.weights[0].item())
        self.dev_checkpoint_values.append(marker)
        score = {1: .5, 2: .5, 3: .25}[marker]
        return {'NDCG@1': score, 'HR@1': score}

    @staticmethod
    def assert_dev_phase(dataset):
        if dataset.phase != 'dev':
            raise AssertionError('Test was consulted during model selection')

    def predict(self, dataset, save_prediction=False):
        if dataset.phase != 'test':
            raise AssertionError('Unexpected predict phase')
        self.test_calls += 1
        if dataset.model.weights[0].item() != 1.:
            raise AssertionError('Test was scored with a later tied/nonbest checkpoint')
        return np.asarray([[1., 0.], [0., 1.]], dtype=np.float32)


class RunnerSelectionTests(unittest.TestCase):
    def test_earliest_tie_checkpoint_reload_and_single_final_test(self):
        with tempfile.TemporaryDirectory() as directory:
            model = _ScoreModel(Path(directory) / 'best.pt')
            runner = _ScriptedSelection(runner_args(directory))
            data = {phase: SimpleNamespace(model=model, phase=phase) for phase in ['train', 'dev', 'test']}
            result, predictions = runner.train(data)
            self.assertEqual(result['best_epoch'], 1)
            self.assertEqual(len(model.saved_values), 1)
            self.assertEqual(runner.dev_checkpoint_values, [1, 2, 3, 1])
            self.assertEqual(runner.test_calls, 1)
            self.assertEqual(result['test_evaluations'], 1)
            self.assertEqual(result['total_steps'], 6)
            self.assertEqual(result['total_training_examples'], 12)
            self.assertTrue(result['checkpoint_reload_verified'])
            self.assertEqual(result['dev'], {'NDCG@1': .5, 'HR@1': .5})
            self.assertEqual(result['test'], {'NDCG@1': .5, 'HR@1': .5})
            self.assertEqual(predictions.shape, (2, 2))

    def test_early_stopping_uses_epochs_since_first_best(self):
        with tempfile.TemporaryDirectory() as directory:
            model = _ScoreModel(Path(directory) / 'best.pt')
            runner = _ScriptedSelection(runner_args(directory, early_stop=1))
            data = {phase: SimpleNamespace(model=model, phase=phase) for phase in ['train', 'dev', 'test']}
            result, _ = runner.train(data)
            self.assertEqual(len(result['epochs']), 2)
            self.assertEqual(runner.dev_checkpoint_values, [1, 2, 1])
            self.assertEqual(runner.test_calls, 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
