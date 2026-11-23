#!/usr/bin/env python3
"""Validation-fitted non-negative L2 fusion (C=0.01), Platt calibration, R85/R90 operating points, and summary."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT / 'src'), str(REPO_ROOT / 'experiments/geq_operating_points_20261119')]

from metrics import aligned_predictions, ece, fit, localization_scores, logit_feature, score
from backbone_groups import BACKBONE_GROUPS
from run_stage1 import evaluate_qvm2_gmr
from soccergmr.io import dump_json, read_json, read_jsonl, sha256

DISPLAY = {
    'moment_detr': 'Moment-DETR', 'bm_detr': 'BM-DETR', 'sim_detr': 'Sim-DETR',
    'eatr': 'EaTR', 'qd_detr': 'QD-DETR', 'cg_detr': 'CG-DETR',
    'bam_detr': 'BAM-DETR', 'uvcom': 'UVCOM',
}
C = 0.01


def bounded_fit(features: np.ndarray, target: np.ndarray) -> np.ndarray:
    y = target.astype(float)

    def objective(parameters):
        weights, intercept = parameters[:2], parameters[2]
        logit = features @ weights + intercept
        residual = expit(logit) - y
        loss = np.sum(np.logaddexp(0, logit) - y * logit) + weights @ weights / (2 * C)
        gradient = np.r_[features.T @ residual + weights / C, residual.sum()]
        return loss, gradient

    result = minimize(
        objective, np.zeros(3), method='L-BFGS-B', jac=True,
        bounds=[(0, None), (0, None), (None, None)],
        options={'ftol': 1e-14, 'gtol': 1e-9},
    )
    if not result.success or not np.isfinite(result.x).all() or np.any(result.x[:2] < 0):
        raise RuntimeError(f'Nonnegative fusion did not converge: {result.message}')
    return result.x


def load_pair(exp_root: Path, labels: list[dict], backbone: str, method: str, split_file: str):
    s1_rows = read_jsonl(exp_root / 'runs' / 'stage1' / backbone / method / split_file)
    s2_rows = read_jsonl(exp_root / 'runs' / 'stage2' / backbone / method / split_file)
    left, p_local, y = aligned_predictions(s1_rows, labels)
    right, p_geq, _ = aligned_predictions(s2_rows, labels)
    if any(a['pred_relevant_windows'] != b['pred_relevant_windows'] for a, b in zip(left, right)):
        raise ValueError(f'Localization differs between stage1 and stage2 for {backbone}/{method}/{split_file}')
    feats = np.column_stack((logit_feature(p_local), logit_feature(p_geq)))
    return left, p_local, p_geq, feats, y


def eval_variant(val_p, val_y, test_aligned, test_p, test_y, test_loc, test_labels):
    wp = fit(val_p, val_y)
    op = score(wp, test_p, test_y, test_loc)
    auroc = 100.0 * float(roc_auc_score(test_y, test_p))
    # Also grab mAP / Multi.AP / Single.AP / Pred% from aligned rows
    loc_summary = evaluate_qvm2_gmr(test_aligned, test_labels)['brief']
    return {
        'mAP': loc_summary['mAP'],
        'mR+@3': loc_summary['mR+@3'],
        'Multi.AP': loc_summary['Multi.AP'],
        'Single.AP': loc_summary['Single.AP'],
        'Pred%': loc_summary['Pred%'],
        'AUROC': round(auroc, 2),
        'r85_gmiou1': round(op['r85_gmiou1'], 2),
        'r85_tnr': round(op['r85_tnr'], 2),
        'r85_tpr': round(op['r85_tpr'], 2),
        'r90_gmiou1': round(op['r90_gmiou1'], 2),
        'r90_tnr': round(op['r90_tnr'], 2),
        'r90_tpr': round(op['r90_tpr'], 2),
        'raw_ece': round(op['raw_ece'], 2),
        'cal_ece': round(op['cal_ece'], 2),
        'cal_gmiou1_auc': round(op['cal_gmiou1_auc'], 2),
        'raw_gmiou1_auc': round(op['raw_gmiou1_auc'], 2),
        'oracle_gmiou1': round(op['oracle_gmiou1'], 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp-root', type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument('--group', choices=BACKBONE_GROUPS, default='original')
    args = ap.parse_args()
    exp_root = args.exp_root.resolve()
    backbones = BACKBONE_GROUPS[args.group]
    n_backbones = len(backbones)
    suffix = '' if args.group == 'original' else f'_{n_backbones}backbones'
    val_labels = read_jsonl(exp_root / 'data' / 'annotations' / 'val.jsonl')
    test_labels = read_jsonl(exp_root / 'data' / 'annotations' / 'test.jsonl')

    all_rows = []
    fusion_weights = []
    primary_rows = []

    for backbone in backbones:
        for method in ('baseline', 'dmma'):
            first = exp_root / 'runs' / 'stage1' / backbone / method
            second = exp_root / 'runs' / 'stage2' / backbone / method
            stage1 = read_json(first / 'complete.json')
            stage2 = read_json(second / 'complete.json')
            if stage1.get('status') != 'complete' or stage2.get('status') != 'complete':
                raise ValueError(f'Incomplete checkpoints for {backbone}/{method}')
            if (stage2.get('exact_localization_parity') is not True
                    or stage1.get('best_sha256') != stage2.get('s1_best_sha256')
                    or stage1.get('best_sha256') != sha256(first / 'best.pt')
                    or stage2.get('best_sha256') != sha256(second / 'best.pt')):
                raise ValueError(f'Mismatched checkpoints for {backbone}/{method}')
        # Load Baseline + Stage2 and DMMA + Stage2
        _, val_b_loc, val_b_geq, val_b_X, val_y = load_pair(exp_root, val_labels, backbone, 'baseline', 'best_val_predictions.jsonl')
        te_b_rows, te_b_loc, te_b_geq, te_b_X, te_y = load_pair(exp_root, test_labels, backbone, 'baseline', 'test_predictions.jsonl')
        loc_b = localization_scores(te_b_rows, test_labels)

        _, val_d_loc, val_d_geq, val_d_X, _ = load_pair(exp_root, val_labels, backbone, 'dmma', 'best_val_predictions.jsonl')
        te_d_rows, te_d_loc, te_d_geq, te_d_X, _ = load_pair(exp_root, test_labels, backbone, 'dmma', 'test_predictions.jsonl')
        loc_d = localization_scores(te_d_rows, test_labels)

        w_base = bounded_fit(val_b_X, val_y)
        val_b_fus = expit(val_b_X @ w_base[:2] + w_base[2])
        te_b_fus = expit(te_b_X @ w_base[:2] + w_base[2])

        w_dmma = bounded_fit(val_d_X, val_y)
        val_d_fus = expit(val_d_X @ w_dmma[:2] + w_dmma[2])
        te_d_fus = expit(te_d_X @ w_dmma[:2] + w_dmma[2])

        fusion_weights.append({
            'backbone': backbone,
            'base_w_local': round(float(w_base[0]), 4),
            'base_w_geq': round(float(w_base[1]), 4),
            'base_intercept': round(float(w_base[2]), 4),
            'dmma_w_local': round(float(w_dmma[0]), 4),
            'dmma_w_geq': round(float(w_dmma[1]), 4),
            'dmma_intercept': round(float(w_dmma[2]), 4),
        })

        variants = [
            ('Baseline', val_b_loc, te_b_rows, te_b_loc, loc_b),
            ('Baseline + GEQ (Replace)', val_b_geq, te_b_rows, te_b_geq, loc_b),
            ('Baseline + GEQ (Fusion)', val_b_fus, te_b_rows, te_b_fus, loc_b),
            ('+ DMMA', val_d_loc, te_d_rows, te_d_loc, loc_d),
            ('+ DMMA + GEQ (Replace)', val_d_geq, te_d_rows, te_d_geq, loc_d),
            ('UniGMR', val_d_fus, te_d_rows, te_d_fus, loc_d),
        ]
        metrics_by_method = {}
        for method_label, vp, trows, tp, tloc in variants:
            metrics = eval_variant(vp, val_y, trows, tp, te_y, tloc, test_labels)
            metrics_by_method[method_label] = metrics
            all_rows.append({'backbone': backbone, 'method': method_label, **metrics})
        for name, local, fusion in (
            ('baseline', 'Baseline', 'Baseline + GEQ (Fusion)'),
            ('dmma', '+ DMMA', 'UniGMR'),
        ):
            before, after = metrics_by_method[local], metrics_by_method[fusion]
            primary_rows.append({
                'backbone': backbone, 'stage1_method': name,
                'mR+@3': before['mR+@3'], 'Multi.AP': before['Multi.AP'],
                'oracle_gmiou1': before['oracle_gmiou1'],
                'local_r85_gmiou1': before['r85_gmiou1'], 'fusion_r85_gmiou1': after['r85_gmiou1'],
                'H_pp': round(before['oracle_gmiou1'] - before['r85_gmiou1'], 2),
                'D_pp': round(after['r85_gmiou1'] - before['r85_gmiou1'], 2),
                'local_r85_tpr': before['r85_tpr'], 'fusion_r85_tpr': after['r85_tpr'],
                'local_r85_tnr': before['r85_tnr'], 'fusion_r85_tnr': after['r85_tnr'],
                'local_AUROC': before['AUROC'], 'fusion_AUROC': after['AUROC'],
                'delta_AUROC_pp': round(after['AUROC'] - before['AUROC'], 2),
            })

    # Equal weight for each backbone in the selected group.
    methods_order = [
        'Baseline', 'Baseline + GEQ (Replace)', 'Baseline + GEQ (Fusion)',
        '+ DMMA', '+ DMMA + GEQ (Replace)', 'UniGMR',
    ]
    metric_keys = [k for k in all_rows[0] if k not in ('backbone', 'method')]
    macro_rows = []
    for m in methods_order:
        sub = [r for r in all_rows if r['method'] == m]
        macro_rows.append({
            'backbone': f'{n_backbones}-Backbone Macro',
            'method': m,
            **{k: round(mean(r[k] for r in sub), 2) for k in metric_keys},
        })

    out_dir = exp_root / 'results'
    out_dir.mkdir(parents=True, exist_ok=True)
    combined = all_rows + macro_rows

    summary = out_dir / f'summary_qvm2_gmr{suffix}'
    with summary.with_suffix('.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(combined[0].keys()))
        w.writeheader()
        w.writerows(combined)

    with (out_dir / f'fixed_primary{suffix}.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(primary_rows[0]))
        writer.writeheader()
        writer.writerows(primary_rows)

    single = sum(len(row['relevant_windows']) == 1 for row in test_labels)
    multi = sum(len(row['relevant_windows']) > 1 for row in test_labels)
    neg = len(test_labels) - single - multi
    lines = [
        f'# QV-M²-GMR（含域内负样本, GT≤10）{n_backbones} 骨干完整评测汇总',
        '',
        f'测试集共 {len(test_labels)} 条，含 {single} 条单目标、{multi} 条多目标和 {neg} 条域内负样本。',
        '',
        '| Backbone | Method | mAP | Multi.AP | Single.AP | Pred% | AUROC | R85 G@1 | R85 TNR | R90 G@1 | Raw ECE ↓ | Cal. G@1 AUC |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in combined:
        bname = DISPLAY.get(r['backbone'], r['backbone'])
        lines.append(
            f"| {bname} | {r['method']} | {r['mAP']:.2f} | {r['Multi.AP']:.2f} | {r['Single.AP']:.2f} | "
            f"{r['Pred%']:.2f} | {r['AUROC']:.2f} | {r['r85_gmiou1']:.2f} | {r['r85_tnr']:.2f} | "
            f"{r['r90_gmiou1']:.2f} | {r['raw_ece']:.2f} | {r['cal_gmiou1_auc']:.2f} |"
        )
    lines.extend(['', '## Validation-Fitted Non-Negative Fusion Weights (C=0.01)', '',
                  '| Backbone | w_dmma | w_geq | intercept |', '|---|---:|---:|---:|'])
    for fw in fusion_weights:
        lines.append(f"| {DISPLAY[fw['backbone']]} | {fw['dmma_w_local']:.4f} | {fw['dmma_w_geq']:.4f} | {fw['dmma_intercept']:.4f} |")

    markdown = '\n'.join(lines) + '\n'
    summary.with_suffix('.md').write_text(markdown, encoding='utf-8')
    dump_json(out_dir / f'full_results{suffix}.json', {'rows': combined, 'fusion_weights': fusion_weights, 'fixed_primary': primary_rows})
    print(markdown, end='')


if __name__ == '__main__':
    main()
