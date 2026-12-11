"""Sequential, deadline-limited final-project experiments. Never evaluates test images."""
from __future__ import annotations
import argparse
import gc
import json
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

import torch
from torch import nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from . import data as d
from .engine import loader, evaluate_rows, save_torch, rng_state
from .model import WasteModel, masked_loss, seed_all, WEIGHTS_ID

MODES = ('joint', 'pcgrad', 'independent')
TASKS = ('waste', 'residual')


def now():
    return datetime.now(timezone.utc).isoformat()


def project_pair(a, b):
    """Two-task PCGrad on shared parameters; symmetric against ORIGINAL gradients.

    Sum, rather than mean, matches the joint sum-loss baseline's gradient scale.
    Float64 dot/norm reductions avoid cancellation in the conflict diagnostic.
    """
    dot = torch.dot(a.double(), b.double())
    aa, bb = a.double().square().sum(), b.double().square().sum()
    cosine = float(dot / (aa * bb).sqrt()) if aa > 0 and bb > 0 else None
    if dot < 0 and aa > 0 and bb > 0:
        return (a - (dot / bb).to(a.dtype) * b
                + b - (dot / aa).to(b.dtype) * a), cosine
    return a + b, cosine


def gradients(model, losses, mode):
    """Ordinary private-head gradients; optional surgery only on shared backbone."""
    active = [loss for loss in losses if loss is not None]
    if not active:
        return None
    if len(active) == 1:
        active[0].backward()
        return None
    shared = list(model.features.parameters())
    per_task = [torch.autograd.grad(loss, shared, retain_graph=True) for loss in losses]
    flat = [torch.cat([g.reshape(-1) for g in group]) for group in per_task]
    combined, cosine = project_pair(*flat)
    if mode == 'joint':
        (losses[0] + losses[1]).backward()
    else:
        # Private heads get their own loss, without surgery or cross-task gradients.
        for loss, head in zip(losses, (model.waste_head, model.residual_head)):
            params = list(head.parameters())
            for p, g in zip(params, torch.autograd.grad(loss, params)):
                p.grad = g
        offset = 0
        for p in shared:
            p.grad = combined[offset:offset + p.numel()].view_as(p).clone()
            offset += p.numel()
    return cosine


class SingleModel(nn.Module):
    def __init__(self, config, task, pretrained=True):
        super().__init__()
        base = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(config['dropout']), nn.Linear(1280, 4))
        self.task = task

    def forward(self, x):
        z = self.head(self.pool(self.features(x)).flatten(1))
        # Adapter for existing per-task validation code. Untrained output is not scored.
        return (z, z)


def make_model(config, task=None, pretrained=True):
    # Same ImageNet backbone and task-head initialization for paired comparisons.
    seed_all(config['seed'])
    if task:
        model = SingleModel(config, task, pretrained)
        torch.manual_seed(config['seed'] + (1 if task == 'waste' else 2))
        model.head[1].reset_parameters()
    else:
        model = WasteModel(config['dropout'], pretrained=pretrained)
        for index, head in enumerate((model.waste_head, model.residual_head), 1):
            torch.manual_seed(config['seed'] + index)
            head[1].reset_parameters()
    seed_all(config['seed'] + 100)
    return model.to(config['device'])


def check_deadline(deadline, reserve=90):
    if time.time() >= deadline - reserve:
        raise TimeoutError('Deadline reserve reached; stopping before 08:00 Asia/Taipei')


def validate(model, rows, config, task=None):
    if task:
        # Other task targets masked so adapter output cannot become a fake metric.
        rows = [dict(r, **{('residual_target' if task == 'waste' else 'waste_target'): '-1'}) for r in rows]
    metrics, details = evaluate_rows(model, rows, config)
    return metrics, details


def smoke_rows(rows):
    """Tiny deterministic set with original examples for every valid task class."""
    selected = {}
    for task in TASKS:
        for label in range(4):
            matching = [r for r in rows if r['origin'] == 'original' and int(r[task+'_target']) == label]
            for r in matching[:2]:
                selected[r['image_path']] = r
    return list(selected.values())


def train_one(folder, run, config, mode, deadline, task=None, smoke=False):
    check_deadline(deadline)
    run.mkdir(parents=True, exist_ok=False)
    rows = d.read_csv(folder / 'manifest.csv')
    train = [r for r in rows if r['split'] == 'train' and (not task or int(r[task + '_target']) >= 0)]
    val = [r for r in rows if r['split'] == 'val']
    if smoke:
        train, val = smoke_rows(train), smoke_rows(val)
    model = make_model(config, task)
    heads = list(model.head.parameters()) if task else list(model.waste_head.parameters()) + list(model.residual_head.parameters())
    optimizer = torch.optim.AdamW([
        {'params': model.features.parameters(), 'lr': config['backbone_lr']},
        {'params': heads, 'lr': config['head_lr']}], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5, patience=2, min_lr=1e-7)
    generator = torch.Generator().manual_seed(config['seed'])
    history, best, bad = [], -1., 0
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    status = 'completed'
    completed_epoch = 0
    config = dict(config, mode=mode, task=task, train_samples=len(train))
    d.write_json(run / 'config.json', config)
    try:
        for epoch in range(1, config['max_epochs'] + 1):
            check_deadline(deadline)
            model.train()
            sums, counts = [0., 0.], [0, 0]
            cosines, updates = [], 0
            epoch_started = time.perf_counter()
            for x, w, r, _ in loader(train, config, train=True, generator=generator):
                check_deadline(deadline)
                x, w, r = x.cuda(), w.cuda(), r.cuda()
                optimizer.zero_grad(set_to_none=True)
                outputs = model(x)
                targets = [w, r]
                losses = [masked_loss(out, target) if task is None or TASKS[i] == task else None
                          for i, (out, target) in enumerate(zip(outputs, targets))]
                if losses[1] is not None:
                    losses[1] = losses[1] * config['residual_loss_weight']
                if any(loss is not None and not torch.isfinite(loss) for loss in losses):
                    raise FloatingPointError('Non-finite loss')
                cosine = gradients(model, losses, mode)
                if cosine is not None:
                    cosines.append(cosine)
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError('Non-finite gradient')
                optimizer.step()
                updates += 1
                for i, loss in enumerate(losses):
                    if loss is not None:
                        n = int((targets[i] >= 0).sum())
                        sums[i] += float(loss.detach()) * n
                        counts[i] += n
            check_deadline(deadline)
            metrics, details = validate(model, val, config, task)
            scores = [metrics['original'][t]['macro_f1'] for t in ((task,) if task else TASKS)]
            if any(v is None for v in scores):
                raise RuntimeError('Missing original validation task support')
            score = sum(scores) / len(scores)
            improved = score > best
            best, bad = (score, 0) if improved else (best, bad + 1)
            scheduler.step(score)
            entry = dict(epoch=epoch, score=score, best_score=best, bad_epochs=bad,
                         train_loss=[s / n if n else None for s, n in zip(sums, counts)],
                         valid_train_counts=counts, updates=updates,
                         conflict_batches=sum(c < 0 for c in cosines), gradient_batches=len(cosines),
                         conflict_ratio=sum(c < 0 for c in cosines) / len(cosines) if cosines else None,
                         mean_gradient_cosine=sum(cosines) / len(cosines) if cosines else None,
                         seconds=time.perf_counter() - epoch_started,
                         peak_memory_mb=torch.cuda.max_memory_allocated() / 1024**2,
                         learning_rates=[g['lr'] for g in optimizer.param_groups], metrics=metrics)
            history.append(entry)
            weights = dict(format_version=2, model=model.state_dict(), mode=mode, task=task,
                           config=config, epoch=epoch, selection_metric=score, weights=WEIGHTS_ID,
                           waste_classes=d.WASTE, residual_classes=d.RESIDUAL,
                           data_metadata=d.read_json(folder / 'metadata.json'))
            if improved:
                save_torch(run / 'best.pt', weights)
                d.write_json(run / 'best_validation.json', metrics)
                d.write_csv(run / 'best_validation_predictions.csv', details)
            save_torch(run / 'last.pt', dict(weights, optimizer=optimizer.state_dict(),
                       scheduler=scheduler.state_dict(), rng=rng_state(generator), history=history))
            d.write_json(run / 'history.json', history)
            d.write_csv(run / 'history.csv', [{k: v for k, v in h.items() if k != 'metrics'} for h in history])
            completed_epoch = epoch
            print(json.dumps(dict(run=run.name, task=task, epoch=epoch, score=score, best=best,
                                  conflict=entry['conflict_ratio'], seconds=entry['seconds']), ensure_ascii=False), flush=True)
            if bad >= config['patience']:
                status = 'early_stopped'
                break
    except TimeoutError:
        status = 'deadline_stopped'
        # Last fully completed epoch remains restartable; partial epoch is discarded.
    result = dict(status=status, task=task, mode=mode, completed_epochs=completed_epoch,
                  best_score=best if best >= 0 else None, seconds=time.perf_counter()-started,
                  best_checkpoint=str(run / 'best.pt') if (run / 'best.pt').exists() else None,
                  peak_memory_mb=torch.cuda.max_memory_allocated()/1024**2,
                  test_used=False, ended_at=now())
    if status in ('completed', 'early_stopped') and (run / 'last.pt').exists():
        # Retain best only for completed runs. Never touch historical checkpoints.
        (run / 'last.pt').unlink()
        result['deleted_files'] = [str(run / 'last.pt')]
    d.write_json(run / 'result.json', result)
    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return result


def worker(args):
    spec = d.read_json(args.worker)
    config = spec['config']
    folder, run = Path(spec['manifest_dir']), Path(spec['run_dir'])
    if spec['mode'] == 'independent':
        run.mkdir(parents=True, exist_ok=False)
        results = []
        for task in TASKS:
            try:
                results.append(train_one(folder, run / task, config, 'independent', spec['deadline'], task, args.smoke))
            except TimeoutError:
                results.append(dict(status='deadline_stopped', task=task, completed_epochs=0,
                                    best_score=None, seconds=0, best_checkpoint=None,
                                    reason='Deadline reached before starting this task'))
            if results[-1]['status'] == 'deadline_stopped':
                break
        complete = len(results) == 2 and all(r['status'] in ('completed', 'early_stopped') for r in results)
        result = dict(status='completed' if complete else 'deadline_stopped', tasks=results,
                      best_score=sum(r['best_score'] for r in results)/2 if complete else None,
                      seconds=sum(r['seconds'] for r in results), test_used=False, ended_at=now())
        d.write_json(run / 'result.json', result)
    else:
        train_one(folder, run, config, spec['mode'], spec['deadline'], smoke=args.smoke)


def round_config(base, mode, round_number, previous):
    config = dict(base, residual_loss_weight=1.)
    if round_number == 2:
        config.update(backbone_lr=base['backbone_lr']*3, head_lr=base['head_lr']*3)
    elif round_number == 3:
        # Conservative local LR refinement around best validation setting.
        eligible = [p for p in previous if p['mode'] == mode and p.get('score') is not None]
        winner = max(eligible, key=lambda p: p['score']) if eligible else None
        if winner:
            config.update(backbone_lr=winner['config']['backbone_lr']*.5,
                          head_lr=winner['config']['head_lr']*.5)
    return config


def manage(args):
    deadline = datetime.fromisoformat(args.deadline).timestamp()
    check_deadline(deadline)
    folder = Path(args.manifest_dir).resolve()
    readiness = d.verify(folder)
    if not readiness['ready']:
        raise RuntimeError('Manifest not ready')
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    base = d.read_json(d.ROOT / 'config.json')
    if args.smoke:
        base['max_epochs'] = 1
    plan = dict(started_at=now(), deadline=args.deadline, rounds=3,
                modes=list(MODES), ordering='round-robin: each strategy first, then next round',
                initial_config=base, image_data_verified=True, manifest_sha256=d.sha((folder/'manifest.csv').read_bytes()),
                selection='original validation macro-F1 average; single models selected per task',
                search='round1 baseline; round2 learning rates x3; round3 half the best prior learning rates per strategy',
                test_used=False, gpu=torch.cuda.get_device_name(), output=str(root))
    d.write_json(root / 'plan.json', plan)
    previous = []
    state = dict(status='running', **plan)
    d.write_json(root / 'status.json', state)
    if sys.platform == 'win32':
        import ctypes
        # Process-lifetime sleep prevention; does not alter persistent power settings.
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        for round_number in range(1, (1 if args.smoke else 3)+1):
            for mode in MODES:
                check_deadline(deadline, reserve=120)
                config = round_config(base, mode, round_number, previous)
                name = f'{mode}_r{round_number}'
                spec_path = root / (name + '_spec.json')
                spec = dict(mode=mode, round=round_number, config=config,
                            manifest_dir=str(folder), run_dir=str(root/name), deadline=deadline)
                d.write_json(spec_path, spec)
                state.update(current=name, updated_at=now())
                d.write_json(root/'status.json', state)
                command = [sys.executable, '-B', '-u', '-m', 'training.final_experiments', '--worker', str(spec_path)]
                if args.smoke:
                    command.append('--smoke')
                with (root / (name + '.log')).open('w', encoding='utf-8') as log:
                    child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=d.PROJECT)
                    try:
                        # Hard process deadline is independent of batch-level checks.
                        code = child.wait(timeout=max(1, deadline-time.time()-10))
                    except subprocess.TimeoutExpired:
                        child.terminate()
                        child.wait(timeout=10)
                        raise TimeoutError('Hard deadline terminated owned training worker')
                    except BaseException:
                        child.terminate()
                        try:
                            child.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait(timeout=5)
                        raise
                result_path = root/name/'result.json'
                result = d.read_json(result_path) if result_path.exists() else {'status':'failed', 'best_score':None}
                entry = dict(mode=mode, round=round_number, config=config, score=result['best_score'],
                             status=result['status'], return_code=code, result=result, directory=str(root/name))
                previous.append(entry)
                d.write_json(root/'summary.json', previous)
                d.write_csv(root/'summary.csv', [dict(mode=p['mode'], round=p['round'], status=p['status'],
                            score=p['score'], backbone_lr=p['config']['backbone_lr'], head_lr=p['config']['head_lr'],
                            directory=p['directory']) for p in previous])
                print(json.dumps(entry, ensure_ascii=False), flush=True)
                if result['status'] == 'deadline_stopped':
                    raise TimeoutError('Worker stopped at deadline')
                if code != 0:
                    raise RuntimeError(f'{name} failed; see {name}.log. Queue stopped for inspection.')
        state['status'] = 'completed'
    except TimeoutError as exc:
        state.update(status='deadline_stopped', reason=str(exc))
    except KeyboardInterrupt:
        state.update(status='interrupted', reason='Stopped by operator')
    except Exception as exc:
        state.update(status='failed', reason=str(exc))
        raise
    finally:
        if sys.platform == 'win32':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        state.update(ended_at=now(), attempted_experiments=len(previous),
                     completed_experiments=sum(p['status'] in ('completed', 'early_stopped') for p in previous))
        d.write_json(root/'status.json', state)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker', type=Path)
    p.add_argument('--manifest-dir', default='training/artifacts/v3')
    p.add_argument('--output', default='training/runs/final_20261209')
    p.add_argument('--deadline', default='2026-12-10T08:00:00+08:00')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    # Keep pretrained download cache inside existing ignored project cache.
    torch.hub.set_dir(str(d.PROJECT / '.cache/torch/hub'))
    worker(args) if args.worker else manage(args)


if __name__ == '__main__':
    main()
