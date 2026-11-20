"""Unified release entry points for training, prediction and evaluation."""
import argparse
import json
from pathlib import Path
import torch
from .backbones.registry import SPECS, build, get_spec
from .config import load_config
from .data import SoccerDataset
from .evaluation import evaluate
from .geq import GEQFull
from .io import dump_json, dump_jsonl
from .predict import predict

ROOT = Path(__file__).resolve().parents[2]

def parser(command):
    p = argparse.ArgumentParser(description=f'SoccerGMR {command}')
    p.add_argument('--backbone', required=True, choices=sorted(SPECS))
    p.add_argument('--method', required=True, choices=['baseline', 'e9', 'e9_geq'])
    p.add_argument('--config', help='JSON config; defaults to configs/<backbone>/<method>.json')
    p.add_argument('--checkpoint', help='Override checkpoint selected from manifest')
    p.add_argument('--output', required=True, help='Output directory')
    p.add_argument('--device', default='cpu')
    if command != 'train':
        p.add_argument('--split', required=True, choices=['train', 'val', 'test_standard', 'test_full'])
    else:
        p.add_argument('--resume', action='store_true')
    return p

def selected_checkpoint(backbone, method, path):
    if path:
        return Path(path)
    manifest = json.loads((ROOT / 'checkpoints' / 'manifest.json').read_text())
    matches = [x for x in manifest['checkpoints'] if x['backbone']==backbone and x['variant']==method]
    if len(matches) != 1:
        raise ValueError(f'Expected one checkpoint for {backbone}/{method}, got {len(matches)}')
    return ROOT / matches[0]['path']

def main(command, argv=None):
    args = parser(command).parse_args(argv)
    config = load_config(args.config or ROOT/'configs'/args.backbone/(args.method+'.json'))
    config['_method'] = args.method
    if config['backbone'] != args.backbone:
        raise ValueError('Config backbone differs from --backbone')
    expected_adapter = 'si_bind' if args.method in ('e9', 'e9_geq') else None
    if config['architecture'].get('interlayer_adapter_type') != expected_adapter:
        raise ValueError('Config interlayer adapter differs from --method')
    if command == 'train':
        from .train import train
        # GEQ fine-tuning starts with the E9 GMR checkpoint; other methods start from scratch.
        initial = selected_checkpoint(args.backbone, 'e9', args.checkpoint) if args.method=='e9_geq' else None
        if args.checkpoint and args.method != 'e9_geq':
            raise ValueError('--checkpoint is only used to initialize e9_geq training; use --resume for other stages')
        result = train(config, args.output, 'gmr_geq' if args.method=='e9_geq' else 'gmr', args.device, initial, args.resume)
        print(json.dumps(result, indent=2)); return
    path = selected_checkpoint(args.backbone, args.method, args.checkpoint)
    model, _ = build(config, args.device)
    if args.method == 'e9_geq':
        model = GEQFull(model, get_spec(args.backbone)).to(args.device)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model'], strict=True)
    dataset = SoccerDataset(config, args.split, get_spec(args.backbone))
    rows = predict(model, dataset, config, args.device)
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    dump_jsonl(output/'predictions.jsonl', rows)
    if command == 'evaluate':
        metrics = evaluate(rows, dataset.data)
        dump_json(output/'metrics.json', metrics)
        print(json.dumps(metrics.get('brief', metrics), indent=2))
    else:
        print(f'Wrote {len(rows)} predictions to {output / "predictions.jsonl"}')
