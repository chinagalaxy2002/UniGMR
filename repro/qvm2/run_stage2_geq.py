#!/usr/bin/env python3
"""Stage 2 frozen-backbone GEQ training & Val-AUROC selection on QV-M2-GMR."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import os
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from run_stage1 import (
    QVM2GMRDataset, build_config, build_qvm2_backbone, evaluate_qvm2_gmr, predict_continuous,
)
from soccergmr import checkpoint as ck
from soccergmr.backbones.registry import SPECS, forward, get_spec
from soccergmr.data import collate, move
from soccergmr.evaluation.official.metrics import compute_gmr_cls
from soccergmr.geq import GEQFull
from soccergmr.io import dump_json, dump_jsonl, fingerprint, read_json, read_jsonl, sha256
from soccergmr.selection import Selector


class FrozenGEQ(GEQFull):
    def __init__(self, base, spec):
        super().__init__(base, spec)
        self.base.requires_grad_(False)
        self.base.eval()

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self


def state_digest(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str((value.shape, value.dtype)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def combine_stage1_windows(stage1_file, geq_predictions):
    """Preserve Stage-1 localization and replace its existence score by query."""
    stage1_rows = read_jsonl(stage1_file)
    geq_by_qid = {row['qid']: row for row in geq_predictions}
    stage1_qids = {row['qid'] for row in stage1_rows}
    if (len(stage1_rows) != len(stage1_qids) or len(geq_predictions) != len(geq_by_qid)
            or stage1_qids != geq_by_qid.keys()):
        raise ValueError(f'Stage-1 and GEQ predictions must match one-to-one by qid: {stage1_file}')

    combined = []
    for row in stage1_rows:
        geq = geq_by_qid[row['qid']]
        if row['vid'] != geq['vid']:
            raise ValueError(f'Stage-1 and GEQ video mismatch for qid {row["qid"]}: {stage1_file}')
        combined.append({**row, 'pred_exist_score': geq['pred_exist_score']})
    return combined


def run_stage2(backbone: str, method: str, exp_root: Path, device: str, max_epochs: int,
               patience: int, resume: bool = False, archive_epochs: bool = False):
    directory = exp_root / 'runs' / 'stage2' / backbone / method
    with ck.run_lock(directory):
        _train(backbone, method, exp_root, directory, device, max_epochs, patience, resume, archive_epochs)


def _train(backbone, method, exp_root, s2_dir, device, max_epochs, patience, resume, archive_epochs):
    s1_dir = exp_root / 'runs' / 'stage1' / backbone / method
    s1_ckpt = s1_dir / 'best.pt'
    s1_complete = read_json(s1_dir / 'complete.json')
    s1_best_sha256 = sha256(s1_ckpt)
    if s1_complete.get('status') != 'complete' or s1_complete.get('best_sha256') != s1_best_sha256:
        raise ValueError(f'Stage-1 checkpoint does not match the completed run: {s1_ckpt}')

    archive_dir = None
    if archive_epochs:
        archive_dir = exp_root / 'checkpoint_backups' / 'stage2' / backbone / method
        archive_dir.mkdir(parents=True, exist_ok=True)
        frozen_checkpoint = archive_dir / f'base_{s1_best_sha256}.pt'
        if not frozen_checkpoint.exists():
            os.link(s1_ckpt, frozen_checkpoint)

    saved = ck.load(s1_ckpt, stage='gmr')
    config = saved['config']
    data_config = build_config(backbone, method, exp_root, max_epochs=260, patience=50)
    if config['backbone'] != backbone or config['_method'] != data_config['_method']:
        raise ValueError(f'Stage 1 checkpoint has the wrong backbone or method: {s1_ckpt}')
    config['data'] = data_config['data']
    p = config['protocol']
    spec = get_spec(backbone)
    training = QVM2GMRDataset(config, 'train', spec)
    validation = QVM2GMRDataset(config, 'val', spec)
    test_ds = QVM2GMRDataset(config, 'test_standard', spec)

    if 'split_sha256' in s1_complete:
        split_hashes = {
            'train': sha256(training.path), 'val': sha256(validation.path), 'test': sha256(test_ds.path),
            'audit': sha256(exp_root / 'data' / 'annotations' / 'SPLIT_AUDIT.json'),
        }
        if split_hashes != s1_complete['split_sha256']:
            raise ValueError(f'Stage 2 dataset differs from the completed Stage 1 run: {s1_dir}')

    identity = fingerprint({
        's1_best_sha256': s1_best_sha256, 'source': ck.source_identity(),
        'backbone': backbone, 'method': method, 'dataset': 'qv_m2_gmr',
        'max_epochs': max_epochs, 'patience': patience,
        'stage1_inputs': {str(path): sha256(path) for path in (
            training.path, validation.path, test_ds.path,
            s1_dir / 'best_val_predictions.jsonl', s1_dir / 'test_predictions.jsonl',
        )},
    })
    if (s2_dir / 'complete.json').is_file():
        complete = read_json(s2_dir / 'complete.json')
        if complete.get('identity') != identity:
            raise ValueError(f'Completed Stage 2 run does not match the requested configuration: {s2_dir}')
        if (complete.get('status') != 'complete' or complete.get('exact_localization_parity') is not True
                or complete.get('best_sha256') != sha256(s2_dir / 'best.pt')):
            raise ValueError(f'Invalid completed Stage 2 checkpoint: {s2_dir}')
        for name in ('test_metrics.json', 'best_val_predictions.jsonl', 'test_predictions.jsonl'):
            if not (s2_dir / name).is_file():
                raise FileNotFoundError(s2_dir / name)
        print(f'[stage2 {backbone}/{method}] Already complete.', flush=True)
        return
    last = s2_dir / 'last.pt'
    if not resume and last.is_file():
        raise ValueError(f'Stage 2 checkpoint already exists, use --resume: {s2_dir}')

    ck.seed_all(p['seed'])
    torch.set_num_threads(2)
    base, _ = build_qvm2_backbone(config, device)
    base.load_state_dict(saved['model'], strict=True)
    model = FrozenGEQ(base, spec).to(device)
    base_digest = state_digest(model.base)

    optimizer = torch.optim.AdamW(model.geq.parameters(), lr=p.get('geq_lr_head', 3e-5), weight_decay=p['weight_decay'])
    generator = torch.Generator().manual_seed(p['seed'])
    loader = DataLoader(
        training, batch_size=p['batch_size'], shuffle=True, generator=generator,
        collate_fn=collate, num_workers=0, pin_memory=True,
    )
    selector = Selector('Val AUROC (%)', patience=patience, mode='max')
    history = []
    best_geq = None
    start_epoch = 1
    if resume and last.is_file():
        previous = ck.load(last, identity=identity, stage=f'frozen_{method}_geq_resume')
        model.geq.load_state_dict(previous['geq'], strict=True)
        optimizer.load_state_dict(previous['optimizer'])
        selector = Selector.from_state(previous['selector'])
        best_geq = previous['best_geq']
        history = previous['history']
        start_epoch = previous['epoch'] + 1
        ck.restore_rng(previous['rng'], generator)

    stop_requested = []
    signal.signal(signal.SIGTERM, lambda signum, _: stop_requested.append(signum))
    signal.signal(signal.SIGINT, lambda signum, _: stop_requested.append(signum))

    t_start = time.monotonic()
    for epoch in range(start_epoch, max_epochs + 1):
        if selector.stale >= patience:
            break
        t_ep = time.monotonic()
        model.train()
        if any(m.training for m in model.base.modules()):
            raise RuntimeError('Frozen Stage-1 base must stay in eval mode!')

        total_loss = 0.0
        for idx, (metas, inputs, targets) in enumerate(loader):
            if stop_requested:
                return
            optimizer.zero_grad(set_to_none=True)
            outputs = forward(model, backbone, move(inputs, device), metas=metas)
            if outputs['native_output']['pred_spans'].requires_grad:
                raise RuntimeError('Frozen localization entered gradient graph!')
            loss = F.binary_cross_entropy_with_logits(outputs['geq_logit'], targets['exist_label'].to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite GEQ loss at epoch {epoch}')
            loss.backward()
            if idx == 0:
                if any(param.grad is not None for param in model.base.parameters()):
                    raise RuntimeError('Frozen Stage-1 parameters received gradients!')
                if not all(param.grad is not None for param in model.geq.parameters()):
                    raise RuntimeError('Missing GEQ gradients!')
            torch.nn.utils.clip_grad_norm_(model.geq.parameters(), p['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach())

        assert state_digest(model.base) == base_digest, 'Frozen base mutated during training!'
        val_preds = predict_continuous(model, validation, config, device)
        val_auroc = float(compute_gmr_cls(val_preds, validation.data)['AUROC'])
        decision = selector.update(epoch, val_auroc)
        improved = decision['improved']
        if improved:
            best_geq = {k: v.detach().cpu().clone() for k, v in model.geq.state_dict().items()}

        row = {
            'stage': 'stage2', 'backbone': backbone, 'method': method, 'device': device,
            'epoch': epoch, 'loss': round(total_loss / len(loader), 4),
            'val_AUROC': round(val_auroc, 2), 'best': round(selector.best, 2),
            'improved': improved, 'stale': selector.stale, 'ep_sec': round(time.monotonic() - t_ep, 1),
        }
        if archive_dir is not None:
            ck.save(archive_dir / f'epoch_{epoch:04d}.pt', {
                'stage': f'frozen_{method}_geq', 'epoch': epoch, 'identity': identity,
                'geq': model.geq.state_dict(), 's1_best_sha256': s1_best_sha256,
                'base_digest': base_digest, 'validation': row,
            })
        history.append(row)
        ck.save(last, {
            'identity': identity, 'stage': f'frozen_{method}_geq_resume', 'epoch': epoch,
            'geq': model.geq.state_dict(), 'best_geq': best_geq,
            'optimizer': optimizer.state_dict(), 'selector': selector.state_dict(),
            'history': history, 'rng': ck.rng_state(generator),
        })
        dump_jsonl(s2_dir / 'history.jsonl', history)
        print(json.dumps(row), flush=True)
        if stop_requested:
            return

    assert best_geq is not None
    model.geq.load_state_dict(best_geq, strict=True)
    model.eval()

    val_preds_best = combine_stage1_windows(
        s1_dir / 'best_val_predictions.jsonl', predict_continuous(model, validation, config, device),
    )
    test_preds_best = combine_stage1_windows(
        s1_dir / 'test_predictions.jsonl', predict_continuous(model, test_ds, config, device),
    )
    assert state_digest(model.base) == base_digest, 'Frozen base mutated during evaluation!'

    val_metrics = evaluate_qvm2_gmr(val_preds_best, validation.data)
    test_metrics = evaluate_qvm2_gmr(test_preds_best, test_ds.data)

    ck.save(s2_dir / 'best.pt', {
        'identity': identity, 'stage': f'frozen_{method}_geq', 'epoch': selector.best_epoch,
        'geq': best_geq, 's1_best_sha256': s1_best_sha256, 'base_digest': base_digest,
    })
    dump_jsonl(s2_dir / 'best_val_predictions.jsonl', val_preds_best)
    dump_json(s2_dir / 'best_val_metrics.json', val_metrics)
    dump_jsonl(s2_dir / 'test_predictions.jsonl', test_preds_best)
    dump_json(s2_dir / 'test_metrics.json', test_metrics)

    completed = {
        'status': 'complete', 'identity': identity, 'stage': 'stage2', 'backbone': backbone, 'method': method,
        'completed_epoch': len(history), 'best_epoch': selector.best_epoch,
        'best_val_AUROC': round(selector.best, 2), 'exact_localization_parity': True,
        'localization_source': 'stage1_predictions',
        'test_brief': test_metrics['brief'], 'total_sec': round(time.monotonic() - t_start, 1),
        'best_sha256': sha256(s2_dir / 'best.pt'), 's1_best_sha256': s1_best_sha256,
        'test_used_for_selection': False,
    }
    dump_json(s2_dir / 'complete.json', completed)
    print(json.dumps({'FINAL': completed}, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True, choices=sorted(SPECS))
    ap.add_argument('--method', required=True, choices=['baseline', 'dmma'])
    ap.add_argument('--exp-root', type=Path, required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--max-epochs', type=int, default=200)
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--archive-epochs', action='store_true', help='Retain GEQ head weights and validation metrics for each epoch.')
    args = ap.parse_args()
    if args.max_epochs < 1 or args.patience < 1:
        ap.error('--max-epochs and --patience must be positive')
    run_stage2(args.backbone, args.method, args.exp_root.resolve(), args.device,
               args.max_epochs, args.patience, args.resume, args.archive_epochs)


if __name__ == '__main__':
    main()
