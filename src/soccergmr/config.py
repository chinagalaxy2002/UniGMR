"""Validated, serializable experiment and data configuration."""
from __future__ import annotations
import json
import os
from pathlib import Path

from .io import fingerprint

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = dict(seed=2023, batch_size=8, eval_batch_size=8, accumulation=1,
    workers=2, max_epochs=200, patience=20, validation_every=1,
    learning_rate=3e-5, weight_decay=1e-4, gradient_clip=0.1,
    geq_max_epochs=200, geq_patience=20, geq_lr_native=1e-5, geq_lr_head=3e-5,
    thresholds=[0.4, 0.5, 0.6], amp=False)


class Options(dict):
    """Native builders use both dot access and membership tests."""
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value


def load_config(path):
    path = Path(path).resolve()
    raw = json.loads(path.read_text())
    unknown = set(raw)-{'backbone','data','protocol','architecture','description'}
    if unknown:
        raise ValueError('Unknown configuration keys: '+str(sorted(unknown)))
    from .backbones.registry import get_spec
    get_spec(raw['backbone'])
    unknown_protocol=set(raw.get('protocol',{}))-set(DEFAULT_PROTOCOL)
    if unknown_protocol:raise ValueError('Unknown protocol keys: '+str(sorted(unknown_protocol)))
    protocol = dict(DEFAULT_PROTOCOL, **raw.get('protocol', {}))
    if protocol['thresholds'] != [0.4, 0.5, 0.6]:
        raise ValueError('GEQ selection thresholds must be exactly 0.4/0.5/0.6')
    if protocol['geq_patience'] < 1:
        raise ValueError('GEQ patience must be positive')
    for name in ('batch_size','eval_batch_size','accumulation','max_epochs','geq_max_epochs','patience','validation_every'):
        if protocol[name] < 1:
            raise ValueError(name+' must be positive')
    if protocol['validation_every'] != 1:
        raise ValueError('Epoch patience requires a complete Val evaluation every epoch')
    if protocol['amp']:
        raise ValueError('AMP is disabled in the validated primary protocol')
    data = raw['data']
    if set(data.get('splits', {})) != {'train','val','test_standard','test_full'}:
        raise ValueError('Specify Standard train/val and both Test split paths')
    def resolve(value):
        expanded = os.path.expandvars(str(value))
        if '$' in expanded:
            raise ValueError('Unset environment variable in '+str(value))
        p = Path(expanded).expanduser()
        return str((path.parent/p).resolve()) if not p.is_absolute() else str(p.resolve())
    data = dict(data)
    data['splits'] = {k:resolve(v) for k,v in data['splits'].items()}
    data['features'] = {k:resolve(v) for k,v in data['features'].items()}
    if set(data['features']) != {'standard','full'}:
        raise ValueError('Separate Standard and Full feature roots are required')
    data.setdefault('max_video_tokens', 128)
    data.setdefault('max_text_tokens', 32)
    data.setdefault('clip_seconds', 2.0)
    data.setdefault('full_label', 'Full Test')
    architecture_path = raw.get('architecture', '../backbones/'+raw['backbone']+'.json')
    architecture = dict(architecture_path) if isinstance(architecture_path, dict) else json.loads(Path(resolve(architecture_path)).read_text())
    # Paths in historical option snapshots cannot affect current data or output.
    for key in ('train_path','eval_path','test_path','v_feat_dirs','t_feat_dir','results_dir','resume','ckpt_filepath'):
        architecture[key] = None
    config = dict(backbone=raw['backbone'], data=data, protocol=protocol, architecture=architecture)
    config['identity'] = fingerprint(config)
    return config
