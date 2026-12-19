"""Unit tests for the unified Stage-1 Diversified Multi-Moment Adapter (DMMA) and L_bind."""
from __future__ import annotations

import math

import pytest
import torch

from unigmr.modules import (
    DMMA,
    DMMAOutput,
    InterLayerBind,
    ZeroInitMLPShell,
    build_dmma,
    build_interlayer_adapter,
    compute_binding_loss,
    normalize_active_modules,
    span_cxw_to_xx,
)
from unigmr.modules.dmma import MASK_TO_PAPER_NAME, VALID_MASKS


def _make_inputs(batch: int = 2, num_queries: int = 10, video_len: int = 24, text_len: int = 8, dim: int = 256):
    torch.manual_seed(2023)
    decoder_state = torch.randn(num_queries, batch, dim)
    memory = torch.randn(video_len + text_len, batch, dim)
    pad_mask = torch.zeros(batch, video_len + text_len, dtype=torch.bool)
    # Pad tail of second video to verify masked temporal softmax zeroes padded frames
    pad_mask[1, video_len - 4 : video_len] = True
    query_semantic = torch.randn(batch, dim)
    return decoder_state, memory, pad_mask, query_semantic, video_len


def test_aliases_and_exports():
    assert InterLayerBind is DMMA
    assert build_interlayer_adapter is build_dmma
    assert VALID_MASKS == ("none", "A", "B", "C", "AB", "AC", "BC", "ABC")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "ABC"),
        ("none", "none"),
        ("Baseline", "none"),
        ("noop", "none"),
        ("A", "A"),
        ("B", "B"),
        ("C", "C"),
        ("AB", "AB"),
        ("AC", "AC"),
        ("BC", "BC"),
        ("ABC", "ABC"),
        ("RTR", "A"),
        ("GSD", "B"),
        ("DQR", "C"),
        ("RTR+GSD", "AB"),
        ("RTR+DQR", "AC"),
        ("DQR+GSD", "BC"),
        ("RTR+DQR+GSD", "ABC"),
        ("GSD + RTR + DQR", "ABC"),
        ("Full DMMA", "ABC"),
        (["DQR", "RTR"], "AC"),
        (["GSD", "DQR"], "BC"),
        ([], "none"),
    ],
)
def test_normalize_active_modules(raw, expected):
    assert normalize_active_modules(raw) == expected


@pytest.mark.parametrize("bad", ["X", "RTR+FOO", ["INVALID"]])
def test_normalize_active_modules_invalid(bad):
    with pytest.raises(ValueError):
        normalize_active_modules(bad)


def test_dmma_and_mlp_shell_parameter_counts():
    dmma = DMMA(hidden_dim=256, num_queries=10, active_modules="ABC")
    dmma_params = sum(p.numel() for p in dmma.parameters())
    assert dmma_params == 987_392
    assert round(dmma_params / 1e6, 2) == 0.99

    shell = ZeroInitMLPShell(hidden_dim=256, mlp_dim=1924)
    shell_params = sum(p.numel() for p in shell.parameters())
    assert shell_params == 987_780
    assert round(shell_params / 1e6, 2) == 0.99
    assert abs(shell_params - dmma_params) < 500


def test_zero_init_mlp_shell_identity_on_init():
    shell = ZeroInitMLPShell(hidden_dim=256, mlp_dim=1924)
    x = torch.randn(10, 2, 256)
    out = shell(x)
    assert torch.equal(out, x)
    assert shell.last_output is None


@pytest.mark.parametrize("mask", VALID_MASKS)
def test_all_eight_masks_forward_and_state_dict_parity(mask):
    ref_keys = list(DMMA(active_modules="ABC").state_dict().keys())
    mod = DMMA(hidden_dim=256, num_queries=10, active_modules=mask)
    assert mod.active_modules == mask
    assert mod.paper_name == MASK_TO_PAPER_NAME[mask]
    assert list(mod.state_dict().keys()) == ref_keys

    dec, mem, pad, sem, vlen = _make_inputs()
    mod.train()
    out = mod(dec, mem, pad, sem, vlen)
    assert out.shape == dec.shape
    assert torch.isfinite(out).all()

    if mask == "none":
        assert out is dec
        assert mod.last_output is None
        assert all(not p.requires_grad for p in mod.parameters())
    elif "A" in mask:
        assert isinstance(mod.last_output, DMMAOutput)
        attn = mod.last_output.temporal_attention
        assert attn.shape == (2, 10, vlen)
        assert torch.allclose(attn.sum(dim=-1), torch.ones(2, 10), atol=1e-5)
        # Padded tail frames of sample 1 must have exact zero attention
        assert torch.allclose(attn[1, :, vlen - 4 :], torch.zeros(10, 4), atol=1e-7)
    else:
        assert mod.last_output is None

    # Verify per-path requires_grad isolation
    for name, param in mod.named_parameters():
        if name.startswith("residual_"):
            assert param.requires_grad is ("A" in mask)
        elif name.startswith("innovation_"):
            assert param.requires_grad is ("B" in mask)
        elif name.startswith("refresh_"):
            assert param.requires_grad is ("C" in mask)
        else:
            assert param.requires_grad is (mask != "none")


def test_none_mask_build_preserves_rng_state():
    torch.manual_seed(2023)
    expected_next = torch.randn(4)

    torch.manual_seed(2023)
    mod = build_dmma({"interlayer_adapter_type": "dmma", "dmma_active_modules": "none"}, 256, 10)
    assert isinstance(mod, DMMA)
    assert mod.active_modules == "none"
    actual_next = torch.randn(4)
    assert torch.equal(actual_next, expected_next)


def test_dqr_warmup_post_warmup_and_eval_identity():
    dec, mem, pad, sem, vlen = _make_inputs(batch=4, num_queries=10)
    mod = DMMA(hidden_dim=256, num_queries=10, active_modules="C", warmup_epochs=5, p_max=1.0, alpha=0.25)

    # Skew top1_ema strongly toward slot 0 during warmup epochs 0..4 (1-based epochs 1..5)
    for ep in range(5):
        mod.update_top1_ema(torch.zeros(16, dtype=torch.long), epoch=ep)
        mod.train()
        out_warm = mod(dec, mem, pad, sem, vlen)
        assert mod.actual_refresh_count.item() == 0
        assert mod.opportunity_count.item() == 0
        assert torch.equal(out_warm, dec)

    # Post-warmup (0-based epoch=5 -> 1-based epoch=6 > E_warmup=5) in train mode triggers DQR
    mod.update_top1_ema(torch.zeros(16, dtype=torch.long), epoch=5)
    assert mod.top1_ema[0].item() > 0.1
    mod.train()
    out_active = mod(dec, mem, pad, sem, vlen)
    assert mod.opportunity_count.item() == 4 * 10
    assert mod.actual_refresh_count.item() > 0
    assert not torch.allclose(out_active, dec)

    # Eval mode must be exact identity for DQR even after warmup with skewed EMA
    prev_refresh = mod.actual_refresh_count.item()
    prev_opp = mod.opportunity_count.item()
    mod.eval()
    out_eval_1 = mod(dec, mem, pad, sem, vlen)
    out_eval_2 = mod(dec, mem, pad, sem, vlen)
    assert torch.equal(out_eval_1, dec)
    assert torch.equal(out_eval_1, out_eval_2)
    assert mod.actual_refresh_count.item() == prev_refresh
    assert mod.opportunity_count.item() == prev_opp


def test_full_dmma_eval_determinism_and_no_dqr_refresh():
    dec, mem, pad, sem, vlen = _make_inputs(batch=2, num_queries=10)
    mod = DMMA(hidden_dim=256, num_queries=10, active_modules="RTR+DQR+GSD", warmup_epochs=5)
    mod.update_top1_ema(torch.zeros(16, dtype=torch.long), epoch=10)
    mod.eval()

    out1 = mod(dec, mem, pad, sem, vlen)
    out2 = mod(dec, mem, pad, sem, vlen)
    assert torch.equal(out1, out2)
    assert mod.last_output is not None
    assert mod.last_output.actual_refresh_count == 0
    assert mod.last_output.opportunity_count == 0


def test_gsd_stop_gradient_centering():
    dec, mem, pad, sem, vlen = _make_inputs(batch=2, num_queries=10)
    dec_req = dec.clone().requires_grad_(True)
    mod = DMMA(hidden_dim=256, num_queries=10, active_modules="GSD")
    out = mod(dec_req, mem, pad, sem, vlen)
    assert not torch.allclose(out, dec_req)
    out.sum().backward()
    assert dec_req.grad is not None and torch.isfinite(dec_req.grad).all()
    assert mod.innovation_projection.weight.grad is not None


def test_binding_loss_behavior_and_gradients():
    # span_cxw_to_xx conversion
    xx = span_cxw_to_xx(torch.tensor([[0.5, 0.2], [0.25, 0.5]]))
    assert torch.allclose(xx, torch.tensor([[0.4, 0.6], [0.0, 0.5]]))

    # 10 clips: [0.0, 0.1), ..., [0.9, 1.0). GT span [0.2, 0.4] covers clips 2 and 3.
    video_mask = torch.ones(1, 10, dtype=torch.bool)
    targets = {"span_labels": [{"spans": torch.tensor([[0.3, 0.2]])}]}
    indices = [(torch.tensor([0]), torch.tensor([0]))]

    # Case 1: Attention concentrated entirely on clips 2 and 3 -> L_bind ~ 0
    attn_good = torch.zeros(1, 4, 10)
    attn_good[0, 0, 2] = 0.5
    attn_good[0, 0, 3] = 0.5
    res_good = compute_binding_loss(
        {"query_cgp_temporal_attention": attn_good, "query_cgp_video_mask": video_mask},
        targets,
        indices=indices,
    )
    assert res_good["loss_query_cgp_bind"].item() == pytest.approx(0.0, abs=1e-5)

    # Case 2: Attention concentrated outside GT -> high loss, negative gradient on foreground clips
    attn_bad = torch.full((1, 4, 10), 0.01)
    attn_bad[0, 0, 8] = 0.91
    attn_bad = (attn_bad / attn_bad.sum(dim=-1, keepdim=True)).detach().requires_grad_(True)
    res_bad = compute_binding_loss(
        {"query_cgp_temporal_attention": attn_bad, "query_cgp_video_mask": video_mask},
        targets,
        indices=indices,
    )
    assert res_bad["loss_query_cgp_bind"].item() > math.log(10.0)
    res_bad["loss_query_cgp_bind"].backward()
    assert attn_bad.grad is not None
    assert attn_bad.grad[0, 0, 2].item() < 0.0
    assert attn_bad.grad[0, 0, 3].item() < 0.0
    assert attn_bad.grad[0, 0, 8].item() == pytest.approx(0.0, abs=1e-7)

    # Case 3: Empty matched slots (|P| = 0) -> exact 0
    res_empty = compute_binding_loss(
        {"query_cgp_temporal_attention": attn_good, "query_cgp_video_mask": video_mask},
        targets,
        indices=[(torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long))],
    )
    assert res_empty["loss_query_cgp_bind"].item() == 0.0

    # Case 4: Missing targets -> exact 0
    res_none = compute_binding_loss({"pred_logits": torch.zeros(1, 4, 2)}, None)
    assert res_none["loss_query_cgp_bind"].item() == 0.0


def test_build_dmma_factory_variants():
    assert build_dmma(None, 256, 10) is None
    assert build_dmma({"interlayer_adapter_type": None}, 256, 10) is None
    assert build_dmma({"interlayer_adapter_type": "none"}, 256, 10) is None

    shell = build_dmma({"interlayer_adapter_type": "mlp_shell", "mlp_shell_dim": 1924}, 256, 10)
    assert isinstance(shell, ZeroInitMLPShell)

    dmma = build_dmma({"interlayer_adapter_type": "dmma", "dmma_active_modules": "RTR+DQR"}, 256, 10)
    assert isinstance(dmma, DMMA)
    assert dmma.active_modules == "AC"

    with pytest.raises(ValueError):
        build_dmma({"interlayer_adapter_type": None, "use_query_cgp": True}, 256, 10)
    with pytest.raises(ValueError):
        build_dmma({"interlayer_adapter_type": "unknown_adapter"}, 256, 10)
