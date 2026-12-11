"""Regression checks for shared-gradient surgery, masks and bounded search."""
import time
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
from .final_experiments import project_pair, gradients, round_config, check_deadline
from .model import masked_loss


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Linear(2, 2)
        self.waste_head = nn.Linear(2, 2)
        self.residual_head = nn.Linear(2, 2)

    def forward(self, x):
        z = self.features(x)
        return self.waste_head(z), self.residual_head(z)


class GradientTests(unittest.TestCase):
    def test_conflict_projection_known_solution(self):
        a, b = torch.tensor([1., 0.]), torch.tensor([-1., 1.])
        g, cosine = project_pair(a, b)
        torch.testing.assert_close(g, torch.tensor([.5, 1.5]))
        self.assertLess(cosine, 0)

    def test_aligned_and_zero(self):
        a = torch.tensor([1., 2.])
        g, cosine = project_pair(a, 2*a)
        torch.testing.assert_close(g, 3*a)
        self.assertAlmostEqual(cosine, 1.)
        g, cosine = project_pair(a, a*0)
        torch.testing.assert_close(g, a)
        self.assertIsNone(cosine)

    def test_joint_and_pcgrad_private_heads_and_shared_gradient(self):
        for mode in ('joint', 'pcgrad'):
            torch.manual_seed(9)
            model = ToyModel()
            outputs = model(torch.tensor([[1., -1.], [.3, .7]]))
            losses = [nn.functional.cross_entropy(o, torch.tensor([0, 1])) for o in outputs]
            shared = list(model.features.parameters())
            gs = [torch.autograd.grad(loss, shared, retain_graph=True) for loss in losses]
            flat = [torch.cat([g.flatten() for g in group]) for group in gs]
            expected = project_pair(*flat)[0] if mode == 'pcgrad' else flat[0]+flat[1]
            heads = []
            for loss, head in zip(losses, (model.waste_head, model.residual_head)):
                heads.append(torch.autograd.grad(loss, list(head.parameters()), retain_graph=True))
            gradients(model, losses, mode)
            torch.testing.assert_close(torch.cat([p.grad.flatten() for p in shared]), expected)
            for head, group in zip((model.waste_head, model.residual_head), heads):
                for p, expected_grad in zip(head.parameters(), group):
                    torch.testing.assert_close(p.grad, expected_grad)

    def test_masked_task_is_skipped(self):
        model = ToyModel()
        a, b = model(torch.ones(2, 2))
        losses = [masked_loss(a, torch.tensor([0, 1])), masked_loss(b, torch.tensor([-1, -1]))]
        self.assertIsNone(gradients(model, losses, 'pcgrad'))
        self.assertTrue(all(p.grad is None for p in model.residual_head.parameters()))
        self.assertTrue(all(p.grad is not None for p in model.features.parameters()))
        self.assertIsNone(gradients(model, [None, None], 'pcgrad'))

    def test_deadline_and_adaptive_search(self):
        with self.assertRaises(TimeoutError):
            check_deadline(time.time()+30)
        base = dict(backbone_lr=1e-5, head_lr=1e-4)
        high = round_config(base, 'joint', 2, [])
        previous = [dict(mode='joint', score=.5, config=base), dict(mode='joint', score=.7, config=high)]
        refined = round_config(base, 'joint', 3, previous)
        self.assertAlmostEqual(refined['backbone_lr'], 1.5e-5)
        self.assertAlmostEqual(refined['head_lr'], 1.5e-4)

    def test_deadline_between_independent_tasks_is_recorded(self):
        from . import final_experiments as e
        with tempfile.TemporaryDirectory() as temp:
            spec = dict(config={}, manifest_dir=temp, run_dir=str(Path(temp)/'pair'),
                        mode='independent', deadline=time.time())
            with patch.object(e.d, 'read_json', return_value=spec), \
                 patch.object(e, 'train_one', side_effect=TimeoutError):
                e.worker(SimpleNamespace(worker='unused', smoke=False))
            result = e.d.read_json(Path(temp)/'pair/result.json')
            self.assertEqual(result['status'], 'deadline_stopped')
            self.assertIsNone(result['best_score'])


if __name__ == '__main__':
    unittest.main()
