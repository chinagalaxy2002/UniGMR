"""Shared QV-M² model settings for the pure-positive and domain-negative runs."""
import torch

from soccergmr.backbones.registry import build
from soccergmr.io import fingerprint


def set_query_slots(config):
    if config['architecture']['num_queries'] != 10:
        config['architecture']['num_queries'] = 10
        config['identity'] = fingerprint({'release': config['identity'], 'num_queries': 10})


def build_qvm2_backbone(config, device):
    model, criterion = build(config, device)
    if config['backbone'] == 'uvcom':
        # The native CIM builder defaults to 30 even when the query head uses 10.
        slots = config['architecture']['num_queries']
        cim = model.native.CIM
        span_weight = cim.decoder.span_embed.weight
        if len(span_weight) != slots:
            cim.decoder.span_embed = torch.nn.Embedding.from_pretrained(
                span_weight[:slots].detach().clone(), freeze=False,
            )
        cim.num_queries = slots
        cim.processer_for_tgt.num_slots = slots
    return model, criterion
