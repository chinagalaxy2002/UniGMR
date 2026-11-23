#!/usr/bin/env python3
"""Stage 1 training and evaluation (Baseline vs DMMA) on QV-M2-GMR."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from soccergmr import checkpoint as ck
from soccergmr.backbones.registry import SPECS, forward, get_spec
from soccergmr.config import load_config
from soccergmr.data import SoccerDataset, collate, move
from soccergmr.evaluation import evaluate
from soccergmr.evaluation.official.metrics import (
    DEFAULT_IOU_THRESHOLDS,
    _clean_pred_windows,
    compute_mAP,
)
from soccergmr.io import dump_json, dump_jsonl, fingerprint, read_json, sha256
from soccergmr.predict import export
from soccergmr.selection import Selector
from soccergmr.train import extract_top1_slots
from qvm2_backbones import build_qvm2_backbone, set_query_slots


class QVM2GMRDataset(SoccerDataset):
    """Preserve `.0` in QVHighlights vid strings instead of Path.stem stripping."""

    def feature_paths(self, row):
        vid = str(row['vid'])
        return [self.feature_root / kind / f'{vid}.npz' for kind in self.spec.feature_order] + [
            self.feature_root / 'clip_text' / f"qid{row['qid']}.npz"
        ]


@torch.no_grad()
def predict_continuous(model, dataset, config, device):
    """Unified continuous-timestamp export across both Baseline and DMMA."""
    model.eval()
    rows = []
    loader = DataLoader(
        dataset,
        batch_size=config['protocol']['eval_batch_size'],
        num_workers=config['protocol']['workers'],
        collate_fn=collate,
        shuffle=False,
    )
    for metas, inputs, _ in loader:
        outputs = forward(model, config['backbone'], move(inputs, device), metas=metas)
        rows.extend(export(outputs, metas))
    return rows


def compute_pred_hit_rate(predictions, ground_truth, iou_thd=0.5, max_pred_windows=10):
    by_qid = {p['qid']: p for p in predictions}
    hits, total = 0, 0
    for g in ground_truth:
        gts = g.get('relevant_windows', [])
        if len(gts) < 2:
            continue
        p = by_qid[g['qid']]
        clean = _clean_pred_windows(p['pred_relevant_windows'], max_pred_windows=max_pred_windows)
        for w in clean:
            ps, pe = float(w[0]), float(w[1])
            best_iou = 0.0
            for gs, ge in gts:
                inter = max(0.0, min(pe, float(ge)) - max(ps, float(gs)))
                union = max(pe, float(ge)) - min(ps, float(gs))
                iou = inter / union if union > 0 else 0.0
                if iou > best_iou:
                    best_iou = iou
            if best_iou >= iou_thd:
                hits += 1
            total += 1
    return round(100.0 * hits / max(1, total), 2)


def evaluate_qvm2_gmr(predictions, ground_truth):
    res = evaluate(predictions, ground_truth)
    multi_qids = {g['qid'] for g in ground_truth if len(g['relevant_windows']) >= 2}
    single_qids = {g['qid'] for g in ground_truth if len(g['relevant_windows']) == 1}
    gt_multi = [g for g in ground_truth if g['qid'] in multi_qids]
    sub_multi = [p for p in predictions if p['qid'] in multi_qids]
    gt_single = [g for g in ground_truth if g['qid'] in single_qids]
    sub_single = [p for p in predictions if p['qid'] in single_qids]

    map_multi = compute_mAP(sub_multi, gt_multi, iou_thds=DEFAULT_IOU_THRESHOLDS, max_pred_windows=10, num_workers=1)
    map_single = compute_mAP(sub_single, gt_single, iou_thds=DEFAULT_IOU_THRESHOLDS, max_pred_windows=10, num_workers=1)
    pred_pct = compute_pred_hit_rate(predictions, ground_truth, iou_thd=0.5, max_pred_windows=10)

    res['brief']['Multi.AP'] = round(float(map_multi['mAP']), 2)
    res['brief']['Single.AP'] = round(float(map_single['mAP']), 2)
    res['brief']['Pred%'] = pred_pct
    res['brief']['g1_auc_pct'] = res['orc_gap']['g1_auc_pct']
    res['brief']['oracle_g1_pct'] = res['orc_gap']['oracle_g1_pct']
    res['brief']['orc_gap_pct'] = res['orc_gap']['gap_pct']
    return res


def build_config(backbone: str, method: str, exp_root: Path, max_epochs: int, patience: int):
    cfg_method = 'e9' if method == 'dmma' else 'baseline'
    # Expand the shared model config's original Soccer-GMR placeholders locally.
    original_data = os.environ.get('SOCCERGMR_DATA')
    os.environ['SOCCERGMR_DATA'] = str(exp_root / 'data')
    try:
        config = load_config(REPO_ROOT / 'configs' / backbone / f'{cfg_method}.json')
    finally:
        if original_data is None:
            del os.environ['SOCCERGMR_DATA']
        else:
            os.environ['SOCCERGMR_DATA'] = original_data
    config['_method'] = cfg_method
    config['description'] = f'qvm2_gmr {backbone} {method}'
    ann_dir = exp_root / 'data' / 'annotations'
    feat_root = exp_root / 'data' / 'features'
    config['data']['splits'] = {
        'train': str(ann_dir / 'train.jsonl'),
        'val': str(ann_dir / 'val.jsonl'),
        'test_standard': str(ann_dir / 'test.jsonl'),
        'test_full': str(ann_dir / 'test.jsonl'),
    }
    config['data']['features'] = {'standard': str(feat_root), 'full': str(feat_root)}
    config['data']['max_video_tokens'] = 128
    config['data']['max_text_tokens'] = 32
    config['data']['clip_seconds'] = 2.0
    set_query_slots(config)
    config['protocol']['max_epochs'] = max_epochs
    config['protocol']['patience'] = patience
    config['protocol']['batch_size'] = 8
    config['protocol']['eval_batch_size'] = 16
    config['protocol']['workers'] = 2
    config['protocol']['learning_rate'] = 3e-5
    config['protocol']['weight_decay'] = 1e-4
    config['protocol']['gradient_clip'] = 0.1
    config['protocol']['seed'] = 2023
    config['identity'] = fingerprint({k: v for k, v in config.items() if k != 'identity'})
    return config


def run_train_and_test(backbone: str, method: str, exp_root: Path, device: str,
                       max_epochs: int, patience: int, resume: bool, archive_epochs: bool = False):
    directory = exp_root / 'runs' / 'stage1' / backbone / method
    with ck.run_lock(directory):
        _train(backbone, method, exp_root, directory, device, max_epochs, patience, resume, archive_epochs)


def _train(backbone, method, exp_root, directory, device, max_epochs, patience, resume, archive_epochs):
    config = build_config(backbone, method, exp_root, max_epochs, patience)
    p = config['protocol']
    spec = get_spec(backbone)
    training = QVM2GMRDataset(config, 'train', spec)
    validation = QVM2GMRDataset(config, 'val', spec)
    test_ds = QVM2GMRDataset(config, 'test_standard', spec)

    assert not ({r['vid'] for r in training.data} & {r['vid'] for r in validation.data}), 'Train/Val video overlap!'
    assert not ({r['vid'] for r in training.data} & {r['vid'] for r in test_ds.data}), 'Train/Test video overlap!'
    assert not ({r['vid'] for r in validation.data} & {r['vid'] for r in test_ds.data}), 'Val/Test video overlap!'

    source = ck.source_identity()
    split_hashes = {
        'train': sha256(training.path),
        'val': sha256(validation.path),
        'test': sha256(test_ds.path),
        'audit': sha256(exp_root / 'data' / 'annotations' / 'SPLIT_AUDIT.json'),
    }
    assets = fingerprint(split_hashes)
    identity = fingerprint(dict(config=config['identity'], source=source, assets=assets, dataset='qv_m2_gmr', method=method))

    if (directory / 'complete.json').is_file():
        complete = read_json(directory / 'complete.json')
        if complete.get('identity') != identity:
            raise ValueError(f'Completed Stage 1 run does not match the requested configuration: {directory}')
        if complete.get('status') != 'complete' or complete.get('best_sha256') != sha256(directory / 'best.pt'):
            raise ValueError(f'Invalid completed Stage 1 checkpoint: {directory}')
        for name in ('test_metrics.json', 'best_val_predictions.jsonl', 'test_predictions.jsonl'):
            if not (directory / name).is_file():
                raise FileNotFoundError(directory / name)
        print(f'[stage1 {backbone}/{method}] Already complete.', flush=True)
        return

    last_path = directory / 'last.pt'
    best_path = directory / 'best.pt'
    if not resume and (last_path.exists() or best_path.exists()):
        raise ValueError(f'Stage 1 checkpoint already exists, use --resume: {directory}')
    archive_dir = exp_root / 'checkpoint_backups' / 'stage1' / backbone / method
    if archive_epochs:
        archive_dir.mkdir(parents=True, exist_ok=True)

    ck.seed_all(p['seed'])
    torch.set_num_threads(2)
    model, criterion = build_qvm2_backbone(config, device)
    optimizer = torch.optim.AdamW([dict(params=model.parameters(), lr=p['learning_rate'])], weight_decay=p['weight_decay'])
    generator = torch.Generator().manual_seed(p['seed'])
    loader = DataLoader(
        training,
        batch_size=p['batch_size'],
        shuffle=True,
        generator=generator,
        collate_fn=collate,
        num_workers=p['workers'],
        pin_memory=True,
    )
    selector = Selector('Val mAP', patience=patience, mode='max')
    epoch = 0
    history = []

    def payload():
        return dict(
            identity=identity, stage='gmr', config=config, source=source, train_val_assets=assets,
            model=model.state_dict(), optimizer=optimizer.state_dict(), selector=selector.state_dict(),
            epoch=epoch, rng=ck.rng_state(generator), history=history,
        )

    saved = None
    if resume:
        # An interruption can occur after writing a new best snapshot and
        # before writing last.pt. Both snapshots contain full epoch state.
        for path in (last_path, best_path):
            if path.is_file():
                snapshot = ck.load(path, identity=identity, stage='gmr')
                if saved is None or snapshot['epoch'] > saved['epoch']:
                    saved = snapshot
    if saved is not None:
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        selector = Selector.from_state(saved['selector'])
        epoch = saved['epoch']
        history = saved['history']
        ck.restore_rng(saved['rng'], generator)
        del saved, snapshot
    else:
        dump_json(directory / 'config.json', config)

    stop_requested = []
    signal.signal(signal.SIGTERM, lambda s, f: stop_requested.append(s))
    signal.signal(signal.SIGINT, lambda s, f: stop_requested.append(s))

    t_start = time.monotonic()
    while epoch < max_epochs and selector.stale < selector.patience:
        t_ep = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        batches = len(loader)
        for batch_index, (metas, inputs, targets) in enumerate(loader):
            if stop_requested:
                print(json.dumps({'backbone': backbone, 'method': method, 'status': 'interrupted', 'epoch': epoch}), flush=True)
                return
            inputs, targets = move(inputs, device), move(targets, device)
            outputs = forward(model, backbone, inputs, targets, metas, epoch=epoch)
            loss, _ = criterion(outputs.get('native_output', outputs), targets, epoch)
            for module in model.modules():
                if hasattr(module, 'update_top1_ema'):
                    top1 = extract_top1_slots(outputs.get('native_output', outputs), targets)
                    module.update_top1_ema(top1, epoch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch} batch {batch_index}')
            loss.backward()
            total_loss += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), p['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        epoch += 1
        val_preds = predict_continuous(model, validation, config, device)
        val_metrics = evaluate_qvm2_gmr(val_preds, validation.data)
        val_map = float(val_metrics['brief']['mAP'])
        decision = selector.update(epoch, val_map)
        improved = decision['improved']

        history.append(dict(
            epoch=epoch,
            loss=round(total_loss / batches, 4),
            val_mAP=val_map,
            val_multi_ap=val_metrics['brief']['Multi.AP'],
            val_multimoment_recall_at3=val_metrics['brief']['mR+@3'],
            val_pred_pct=val_metrics['brief']['Pred%'],
            val_auroc=round(float(val_metrics['brief']['AUROC']), 2),
            improved=improved,
            stale=selector.stale,
            sec=round(time.monotonic() - t_ep, 1),
        ))
        state = payload()
        if archive_epochs:
            ck.save(archive_dir / f'epoch_{epoch:04d}.pt', {
                'identity': identity, 'stage': 'gmr', 'epoch': epoch, 'config': config,
                'model': state['model'], 'validation': val_metrics['brief'],
            })
        if improved:
            ck.save(directory / 'best.pt', state)
            dump_json(directory / 'best_val_metrics.json', val_metrics)
            dump_jsonl(directory / 'best_val_predictions.jsonl', val_preds)
        ck.save(directory / 'last.pt', state)
        dump_jsonl(directory / 'history.jsonl', history)

        print(json.dumps({
            'stage': 'stage1', 'backbone': backbone, 'method': method, 'device': device,
            'epoch': epoch, 'val_mAP': val_map, 'val_MultiAP': val_metrics['brief']['Multi.AP'],
            'val_Pred%': val_metrics['brief']['Pred%'], 'val_AUROC': round(float(val_metrics['brief']['AUROC']), 2),
            'best': round(selector.best, 2), 'stale': selector.stale,
            'loss': round(total_loss / batches, 4), 'ep_sec': round(time.monotonic() - t_ep, 1),
        }), flush=True)

        if stop_requested:
            return

    best_state = ck.load(directory / 'best.pt', identity=identity, stage='gmr')
    if best_state['epoch'] != selector.best_epoch:
        raise ValueError('Selected epoch does not match the best checkpoint')
    model.load_state_dict(best_state['model'], strict=True)
    val_preds_best = predict_continuous(model, validation, config, device)
    dump_json(directory / 'best_val_metrics.json', evaluate_qvm2_gmr(val_preds_best, validation.data))
    dump_jsonl(directory / 'best_val_predictions.jsonl', val_preds_best)
    test_preds = predict_continuous(model, test_ds, config, device)
    test_metrics = evaluate_qvm2_gmr(test_preds, test_ds.data)
    dump_jsonl(directory / 'test_predictions.jsonl', test_preds)
    dump_json(directory / 'test_metrics.json', test_metrics)

    completed = dict(
        status='complete', stage='stage1', backbone=backbone, method=method, dataset='QV-M2-GMR',
        identity=identity, split_sha256=split_hashes, completed_epoch=epoch, best_epoch=selector.best_epoch, best_val_mAP=round(selector.best, 2),
        test_brief=test_metrics['brief'], total_sec=round(time.monotonic() - t_start, 1),
        best_sha256=sha256(directory / 'best.pt'), test_used_for_selection=False,
    )
    dump_json(directory / 'complete.json', completed)
    print(json.dumps({'FINAL': completed}, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True, choices=sorted(SPECS))
    ap.add_argument('--method', required=True, choices=['baseline', 'dmma'])
    ap.add_argument('--exp-root', type=Path, required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--max-epochs', type=int, default=260)
    ap.add_argument('--patience', type=int, default=50)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--archive-epochs', action='store_true', help='Retain model weights and validation metrics for each epoch.')
    args = ap.parse_args()
    if args.max_epochs < 1 or args.patience < 1:
        ap.error('--max-epochs and --patience must be positive')
    run_train_and_test(args.backbone, args.method, args.exp_root.resolve(), args.device,
                       args.max_epochs, args.patience, args.resume, args.archive_epochs)


if __name__ == '__main__':
    main()
