"""Unit tests for Stage-2 Global Event Query (GEQ), non-negative fusion, and val-only selection."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit
import torch

from unigmr.modules import (
    FUSION_C,
    EvidenceRead,
    GlobalEventQueryHead,
    apply_fusion,
    bounded_fit,
    fit_nonnegative_fusion,
    load_fusion_params,
    logit_feature,
)
from unigmr.paths import BACKBONES, REPO_ROOT
from unigmr.selection import Selector, score


@pytest.mark.parametrize(
    ("depth", "expected_params", "expected_millions"),
    [
        (2, 1_581_825, 1.58),
        (3, 2_108_929, 2.11),
    ],
)
def test_geq_parameter_counts_match_table_s6(depth: int, expected_params: int, expected_millions: float):
    head = GlobalEventQueryHead(depth=depth, width=256, n_heads=8, dropout=0.1)
    n_params = sum(p.numel() for p in head.parameters())
    assert n_params == expected_params
    assert round(n_params / 1e6, 2) == expected_millions


@pytest.mark.parametrize("depth", [2, 3])
def test_geq_forward_and_gradients(depth: int):
    torch.manual_seed(2023)
    batch, t_len, v_len, dim = 3, 12, 32, 256
    head = GlobalEventQueryHead(depth=depth, width=dim, n_heads=8, dropout=0.1)
    head.eval()

    text = torch.randn(batch, t_len, dim)
    text_valid = torch.ones(batch, t_len, dtype=torch.bool)
    text_valid[2, 7:] = False
    video = [torch.randn(batch, v_len, dim) for _ in range(depth)]
    video_valid = torch.ones(batch, v_len, dtype=torch.bool)
    video_valid[1, 20:] = False

    logits = head(text, text_valid, video, video_valid)
    assert logits.shape == (batch,)
    assert torch.isfinite(logits).all()

    # Wrong memory depth must fail fast
    with pytest.raises(RuntimeError):
        head(text, text_valid, video[:-1], video_valid)

    # Backward pass updates q_geq token and all readers
    head.train()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        head(text, text_valid, video, video_valid),
        torch.tensor([1.0, 0.0, 1.0]),
    )
    loss.backward()
    assert head.token.grad is not None and torch.isfinite(head.token.grad).all()
    assert head.global_head.weight.grad is not None


def test_evidence_read_attention_shape_and_mask():
    reader = EvidenceRead(width=256, n_heads=8, dropout=0.0)
    reader.eval()
    state = torch.randn(2, 1, 256)
    mem = torch.randn(2, 16, 256)
    valid = torch.ones(2, 16, dtype=torch.bool)
    valid[1, 10:] = False

    out_state, attn = reader(state, mem, valid)
    assert out_state.shape == (2, 1, 256)
    assert attn.shape == (2, 16)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(attn[1, 10:], torch.zeros(6), atol=1e-7)


def test_nonnegative_fusion_c_001_and_nonnegativity_constraint():
    assert FUSION_C == 0.01
    rng = np.random.default_rng(2023)
    n = 465
    y = rng.integers(0, 2, size=n)

    # Case 1: Both Stage-1 DMMA and Stage-2 GEQ are informative -> positive weights
    p_dmma = expit(1.2 * (2 * y - 1) + rng.normal(0, 0.8, size=n))
    p_geq = expit(1.5 * (2 * y - 1) + rng.normal(0, 0.8, size=n))
    meta = fit_nonnegative_fusion(p_dmma, p_geq, y)
    assert meta["C"] == pytest.approx(0.01)
    assert meta["w_dmma"] >= 0.0
    assert meta["w_geq"] >= 0.0
    assert meta["w_dmma"] > 0.0 and meta["w_geq"] > 0.0
    assert meta["val_only"] is True
    assert meta["test_used"] is False
    assert meta["validation_queries"] == n
    assert meta["validation_auroc"] > 70.0

    # Verify apply_fusion matches exact Eq. (6) formula
    fused = apply_fusion(p_dmma, p_geq, meta)
    manual = expit(meta["w_dmma"] * logit_feature(p_dmma) + meta["w_geq"] * logit_feature(p_geq) + meta["intercept"])
    assert np.allclose(fused, manual, atol=1e-12)
    assert np.all((fused > 0.0) & (fused < 1.0))

    # Case 2: Anti-correlated p_dmma (unconstrained weight would be negative) must clamp w_dmma >= 0
    p_bad = expit(-2.5 * (2 * y - 1) + rng.normal(0, 0.3, size=n))
    params = bounded_fit(np.column_stack((logit_feature(p_bad), logit_feature(p_geq))), y, c=0.01)
    assert params[0] >= 0.0
    assert params[0] <= 1e-8
    assert params[1] > 0.0


def test_all_nine_published_fusion_configs_are_val_only_and_nonnegative():
    for bb in BACKBONES:
        params = load_fusion_params(bb)
        assert params["backbone"] == bb
        assert params["C"] == pytest.approx(0.01)
        assert params["w_dmma"] >= 0.0
        assert params["w_geq"] >= 0.0
        assert params["val_only"] is True
        assert params["test_used"] is False
        assert params["validation_queries"] == 465


def test_validation_only_selector_semantics():
    # Stage-1 max mode (Val mAP): ties count as non-improvements
    sel = Selector(metric="Val mAP", patience=3, mode="max")
    d1 = sel.update(1, 15.0)
    assert d1["improved"] is True and d1["stale"] == 0 and d1["stop"] is False
    d2 = sel.update(2, 15.0)  # tie -> not improved
    assert d2["improved"] is False and d2["stale"] == 1 and d2["stop"] is False
    d3 = sel.update(3, 14.5)
    assert d3["improved"] is False and d3["stale"] == 2 and d3["stop"] is False
    d4 = sel.update(4, 14.9)
    assert d4["improved"] is False and d4["stale"] == 3 and d4["stop"] is True
    assert sel.best == 15.0 and sel.best_epoch == 1

    # Round-trip state_dict
    restored = Selector.from_state(sel.state_dict())
    assert restored == sel

    # Joint FT min mode (Val Orc-gap)
    sel_min = Selector(metric="Val Orc-gap (%)", patience=2, mode="min")
    assert sel_min.update(1, 5.0)["improved"] is True
    assert sel_min.update(2, 4.2)["improved"] is True
    assert sel_min.update(3, 4.2)["improved"] is False
    assert sel_min.update(4, 4.8)["stop"] is True

    # Non-finite score raises ValueError
    with pytest.raises(ValueError):
        sel.update(5, float("nan"))

    # score() dispatch
    assert score("gmr", {"brief": {"mAP": 18.2}}) == 18.2
    assert score("gmr_geq", {"orc_gap": {"gap_pct": 3.1}}) == 3.1
    assert score("frozen_dmma_geq", {"auroc": 77.5}) == 77.5
    assert score("frozen_geq", {"brief": {"auroc": 76.0}}) == 76.0


def test_training_modules_enforce_val_only_selection():
    """Verify training runners explicitly record test_used_for_selection=False and never open test splits."""
    for rel in (
        "src/unigmr/training/stage1.py",
        "src/unigmr/training/stage2_geq.py",
        "src/unigmr/training/ablations.py",
        "src/unigmr/training/amr_stage2.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "test_used_for_selection" in text, f"Missing test_used_for_selection marker in {rel}"
        assert 'SoccerDataset(config, "test_standard"' not in text
        assert 'SoccerDataset(config, "test_full"' not in text

    # Capacity/L_bind trainer must update DQR top-1 EMA so dmma_noloss activates DQR post-warmup
    abl_text = (REPO_ROOT / "src/unigmr/training/ablations.py").read_text(encoding="utf-8")
    assert "update_top1_ema" in abl_text


def test_readme_retrain_commands_have_distinct_outputs_and_amr_chaining():
    """Ensure README Training-from-Scratch loops do not collide on a single --output directory."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    retrain_sec = readme.split("## Training from Scratch", 1)[1].split("## Validation-Only", 1)[0]
    train_lines = [ln.strip() for ln in retrain_sec.splitlines() if ln.strip().startswith("./reproduce.sh train")]
    assert len(train_lines) >= 14
    for ln in train_lines:
        # Loop commands must parameterize --output by $bb / $m / $v (except amr-abc / amr-sa-qd which nest subdirs)
        if '"$bb"' in ln:
            assert "$bb" in ln.split("--output", 1)[1], f"Missing per-backbone --output subdir in: {ln}"
        if "--method amr-distill" in ln or "--method amr-geq" in ln or "--method amr-base-geq" in ln or "--method amr-joint-ft" in ln:
            assert "--stage1-checkpoint" in ln, f"Missing --stage1-checkpoint chaining in AMR command: {ln}"
