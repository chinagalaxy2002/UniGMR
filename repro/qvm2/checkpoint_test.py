"""Re-export and score QV-M²-GMR predictions from frozen checkpoints."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import evaluate_and_summarize as metrics
import run_stage1 as stage1
from backbone_groups import BACKBONE_GROUPS, METHODS
from run_stage2_geq import FrozenGEQ, combine_stage1_windows


def scores(rows, labels):
    return metrics.aligned_predictions(rows, labels)[1:]


def replay(root, backbone, method, device, stage1_only, output):
    runs = root / 'runs'
    local_path = runs / 'stage1' / backbone / method / 'best.pt'
    local = stage1.ck.load(local_path, stage='gmr')
    config = local['config']
    protocol = config['protocol']
    expected = stage1.build_config(backbone, method, root, protocol['max_epochs'], protocol['patience'])
    if (config['backbone'], config['_method']) != (backbone, expected['_method']):
        raise ValueError('The checkpoint does not match the requested backbone and method.')
    config['data'] = expected['data']
    spec = stage1.get_spec(backbone)
    base, _ = stage1.build_qvm2_backbone(config, device)
    base.load_state_dict(local['model'], strict=True)
    datasets = {
        name: stage1.QVM2GMRDataset(config, split, spec)
        for name, split in (('val', 'val'), ('test', 'test_standard'))
    }
    windows = {}
    for name, ds in datasets.items():
        windows[name] = stage1.predict_continuous(base, ds, config, device)
        stage1.dump_jsonl(output / f'{name}_local.jsonl', windows[name])
    val_labels, test_labels = datasets['val'].data, datasets['test'].data
    vl, vy = scores(windows['val'], val_labels)
    tl, ty = scores(windows['test'], test_labels)
    localization = metrics.localization_scores(windows['test'], test_labels)
    result = {
        'stage1_sha256': stage1.sha256(local_path),
        'split_sha256': {name: stage1.sha256(ds.path) for name, ds in datasets.items()},
        'localization': stage1.evaluate_qvm2_gmr(windows['test'], test_labels)['brief'],
        'Local': metrics.eval_variant(vl, vy, windows['test'], tl, ty, localization, test_labels),
    }
    if not stage1_only:
        head_path = runs / 'stage2' / backbone / method / 'best.pt'
        head = stage1.ck.load(head_path, stage=f'frozen_{method}_geq')
        if head['s1_best_sha256'] != result['stage1_sha256']:
            raise ValueError('The GEQ checkpoint was trained on a different Stage 1 checkpoint.')
        geq = FrozenGEQ(base, spec).to(device)
        geq.geq.load_state_dict(head['geq'], strict=True)
        probabilities = {}
        for name, ds in datasets.items():
            exported = stage1.predict_continuous(geq, ds, config, device)
            combined = combine_stage1_windows(output / f'{name}_local.jsonl', exported)
            stage1.dump_jsonl(output / f'{name}_geq.jsonl', combined)
            probabilities[name], _ = scores(combined, ds.data)
        vg, tg = probabilities['val'], probabilities['test']

        def features(local_score, global_score):
            return np.column_stack((metrics.logit_feature(local_score), metrics.logit_feature(global_score)))

        val_features, test_features = features(vl, vg), features(tl, tg)
        weights = metrics.bounded_fit(val_features, vy)
        vf, tf = (metrics.expit(x @ weights[:2] + weights[2]) for x in (val_features, test_features))
        result.update(
            stage2_sha256=stage1.sha256(head_path),
            fusion_weights=weights.tolist(),
            GEQ=metrics.eval_variant(vg, vy, windows['test'], tg, ty, localization, test_labels),
            Fusion=metrics.eval_variant(vf, vy, windows['test'], tf, ty, localization, test_labels),
        )
        result['H'] = round(result['Local']['oracle_gmiou1'] - result['Local']['r85_gmiou1'], 2)
        result['D'] = round(result['Fusion']['r85_gmiou1'] - result['Local']['r85_gmiou1'], 2)
    stage1.dump_json(output / 'metrics.json', result)
    print(output / 'metrics.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--backbone', choices=BACKBONE_GROUPS['all'], required=True)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--stage1-only', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.work_root.resolve()
    output = args.output or root / 'results' / 'checkpoint_test' / args.backbone / args.method
    replay(root, args.backbone, args.method, args.device, args.stage1_only, output)
