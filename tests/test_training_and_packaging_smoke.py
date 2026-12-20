"""Training, edge-case, hook-cleanup, wheel-packaging, and README audit smoke tests."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import zipfile

import pytest

from unigmr.cli import build_parser
from unigmr.paths import BACKBONES, QUERY_STYLES, REPO_ROOT

PY = sys.executable


def _run_py(
    code: str,
    *args: str,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    timeout: int = 300,
) -> str:
    run_env = os.environ.copy() if env is None else dict(env)
    run_env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [PY, "-c", code, *args],
        capture_output=True,
        text=True,
        env=run_env,
        cwd=str(cwd) if cwd is not None else None,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Subprocess failed (rc={proc.returncode}) for args={args}:\n"
            f"STDOUT:\n{proc.stdout[-4000:]}\nSTDERR:\n{proc.stderr[-4000:]}"
        )
    return proc.stdout.strip()


# ---------------------------------------------------------------------------
# 1. All-negative batch (exist_label == 0) safety across all 9 DETR backbones
# ---------------------------------------------------------------------------


def test_all_negative_batch_forward_loss_backward_all_nine_backbones():
    """Null-set-only batches (exist_label == 0) must produce finite loss & grads across all 9 backbones."""
    worker_code = """
import sys
import torch
from unigmr.backbones.registry import build, forward, get_dmma_adapter
from unigmr.config import compose_config
from unigmr.data import collate, move
from unigmr.training.stage1 import extract_top1_slots

bb = sys.argv[1]
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch.manual_seed(2023)

def make_all_neg_batch(lengths, same_vid=False):
    items = []
    for i, (vlen, qlen) in enumerate(lengths):
        vid = "neg_vid_0.mp4" if same_vid else f"neg_vid_{i}.mp4"
        item = {
            "meta": {"qid": 1000 + i, "vid": vid, "duration": float(vlen * 2), "relevant_windows": []},
            "video": torch.randn(vlen, 2818),
            "query": torch.randn(qlen, 512),
            "spans": torch.zeros((0, 2), dtype=torch.float32),
            "masks": torch.zeros((0, vlen), dtype=torch.float32),
            "saliency": torch.zeros(vlen, dtype=torch.float32),
            "pos": [0, 0],
            "neg": [0, vlen - 1],
        }
        if bb == "bm_detr":
            item["negative_query"] = torch.randn(qlen, 512)
        items.append(item)
    return collate(items)

experiments = ["baseline", "dmma"] + (["amr_distill"] if bb == "amr" else [])
batch_specs = [
    ("padded_distinct", [(16, 6), (12, 5)], False),
    ("padded_same_vid", [(14, 5), (10, 4)], True),
    ("single_item", [(12, 5)], False),
]

for exp in experiments:
    cfg = compose_config(bb, experiment=exp)
    model, criterion = build(cfg, device=device)
    adapter = get_dmma_adapter(model)
    if adapter is not None and hasattr(adapter, "update_top1_ema"):
        # Skew EMA to verify post-warmup DQR path also stays safe on all-negative batches
        adapter.update_top1_ema(torch.zeros(8, dtype=torch.long, device=device), epoch=6)

    for tag, lengths, same_vid in batch_specs:
        model.train()
        criterion.train()
        model.zero_grad(set_to_none=True)
        metas, inputs, targets = make_all_neg_batch(lengths, same_vid=same_vid)
        assert float(targets["exist_label"].sum().item()) == 0.0
        inputs, targets = move(inputs, device), move(targets, device)
        outputs = forward(model, bb, inputs, targets=targets, metas=metas, epoch=6)
        if exp == "amr_distill":
            outputs["pretrain_hs"] = torch.randn_like(outputs["hs"])
            targets["src_neg_mask"] = torch.zeros_like(targets["src_pos_mask"])

        assert extract_top1_slots(outputs, targets) is None
        loss, loss_dict = criterion(outputs, targets, epoch=6)
        assert torch.isfinite(loss), f"{bb}/{exp}/{tag}: non-finite total loss {loss}"
        if "loss_query_cgp_bind" in loss_dict:
            assert float(loss_dict["loss_query_cgp_bind"].detach().item()) == 0.0

        loss.backward()
        finite_grads = 0
        for name, par in model.named_parameters():
            if par.grad is not None:
                assert torch.isfinite(par.grad).all(), f"{bb}/{exp}/{tag}: non-finite grad in {name}"
                finite_grads += 1
        assert finite_grads > 0, f"{bb}/{exp}/{tag}: expected nonzero parameters with gradients"

print(f"{bb}: all-negative safety OK ({len(experiments)} regimes x {len(batch_specs)} batches)")
"""
    results: list[str] = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = {pool.submit(_run_py, worker_code, bb): bb for bb in BACKBONES}
        for fut in as_completed(futs):
            results.append(fut.result())
    assert len(results) == 9


# ---------------------------------------------------------------------------
# 2. End-to-end training & hook-cleanup smoke tests
# ---------------------------------------------------------------------------


def test_stage1_baseline_dmma_dqr_ema_and_geq_hook_cleanup(tmp_path: Path):
    """Verify Stage-1 baseline & dmma forward/loss/backward, DQR top1_ema, and GEQFull hook cleanup."""
    worker_code = """
import sys
from pathlib import Path
import torch
from unigmr import checkpoint as ck
from unigmr.backbones.registry import build, encoder_layers, encoder_root, forward, get_dmma_adapter, get_spec
from unigmr.config import compose_config
from unigmr.data import collate, move
from unigmr.modules.geq import GEQFull
from unigmr.training.stage1 import extract_top1_slots

out_dir = Path(sys.argv[1])
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch.manual_seed(2023)

def make_mixed_batch():
    items = [
        {
            "meta": {"qid": 1, "vid": "v_pos.mp4", "duration": 32.0, "relevant_windows": [[4.0, 12.0], [18.0, 24.0]]},
            "video": torch.randn(16, 2818),
            "query": torch.randn(7, 512),
            "spans": torch.tensor([[0.25, 0.25], [0.65625, 0.1875]], dtype=torch.float32),
            "masks": torch.tensor(
                [[0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                 [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0]],
                dtype=torch.float32,
            ),
            "saliency": torch.tensor([0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0], dtype=torch.float32),
            "pos": [2, 11],
            "neg": [0, 15],
        },
        {
            "meta": {"qid": 2, "vid": "v_neg.mp4", "duration": 24.0, "relevant_windows": []},
            "video": torch.randn(12, 2818),
            "query": torch.randn(5, 512),
            "spans": torch.zeros((0, 2), dtype=torch.float32),
            "masks": torch.zeros((0, 12), dtype=torch.float32),
            "saliency": torch.zeros(12, dtype=torch.float32),
            "pos": [0, 0],
            "neg": [0, 11],
        },
    ]
    return collate(items)

# 1) Stage-1 baseline 2-step train smoke
cfg_base = compose_config("moment_detr", experiment="baseline")
base_model, base_crit = build(cfg_base, device=device)
opt_base = torch.optim.AdamW(base_model.parameters(), lr=3e-5)
for step in range(2):
    base_model.train()
    base_crit.train()
    opt_base.zero_grad(set_to_none=True)
    metas, inputs, targets = make_mixed_batch()
    inputs, targets = move(inputs, device), move(targets, device)
    out = forward(base_model, "moment_detr", inputs, targets=targets, metas=metas, epoch=step)
    loss, _ = base_crit(out, targets, step)
    assert torch.isfinite(loss)
    loss.backward()
    opt_base.step()

# 2) Stage-1 DMMA 2-step train smoke + DQR update_top1_ema + post-warmup refresh + L_bind
cfg_dmma = compose_config("moment_detr", experiment="dmma")
dmma_model, dmma_crit = build(cfg_dmma, device=device)
adapter = get_dmma_adapter(dmma_model)
assert adapter is not None
init_ema = adapter.top1_ema.detach().clone()
opt_dmma = torch.optim.AdamW([p for p in dmma_model.parameters() if p.requires_grad], lr=3e-5)

for epoch in (0, 6):
    dmma_model.train()
    dmma_crit.train()
    opt_dmma.zero_grad(set_to_none=True)
    metas, inputs, targets = make_mixed_batch()
    inputs, targets = move(inputs, device), move(targets, device)
    out = forward(dmma_model, "moment_detr", inputs, targets=targets, metas=metas, epoch=epoch)
    loss, loss_dict = dmma_crit(out, targets, epoch)
    assert torch.isfinite(loss)
    assert "loss_query_cgp_bind" in loss_dict and float(loss_dict["loss_query_cgp_bind"].item()) > 0.0
    top1 = extract_top1_slots(out, targets)
    assert top1 is not None and len(top1) == 1
    adapter.update_top1_ema(top1 % adapter.num_queries, epoch)
    loss.backward()
    opt_dmma.step()

assert not torch.allclose(adapter.top1_ema, init_ema), "DQR top1_ema failed to update"
assert torch.allclose(adapter.top1_ema.sum(), torch.tensor(1.0, device=device), atol=1e-5)

# Save & strict reload check
ckpt_p = out_dir / "dmma_smoke.pt"
ck.save(ckpt_p, {"stage": "gmr", "epoch": 1, "config": cfg_dmma, "model": dmma_model.state_dict()})
reloaded, _ = ck.load_trained_model("moment_detr", ckpt_p, device=device)
assert sum(p.numel() for p in reloaded.parameters()) == sum(p.numel() for p in dmma_model.parameters())

# 3) GEQFull hook attachment & idempotent close() cleanup
spec = get_spec("moment_detr")
root = encoder_root(dmma_model, "moment_detr")
layers = encoder_layers(dmma_model, "moment_detr")
before_txt = len(root.input_txt_proj._forward_hooks)
before_enc = [len(layer._forward_hooks) for layer in layers]

wrapped = GEQFull(dmma_model, spec, freeze_base=True).to(device)
assert len(root.input_txt_proj._forward_hooks) == before_txt + 1
assert [len(layer._forward_hooks) for layer in layers] == [c + 1 for c in before_enc]

metas, inputs, targets = make_mixed_batch()
out_geq = forward(wrapped, "moment_detr", move(inputs, device), metas=metas)
assert out_geq["geq_logit"].shape == (2,) and torch.isfinite(out_geq["geq_logit"]).all()

wrapped.close()
wrapped.close()  # idempotent
assert len(wrapped.handles) == 0
assert len(root.input_txt_proj._forward_hooks) == before_txt
assert [len(layer._forward_hooks) for layer in layers] == before_enc

# Context-manager lifecycle + forward-after-close guard
with GEQFull(dmma_model, spec, freeze_base=True).to(device) as cm_wrapped:
    out_cm = forward(cm_wrapped, "moment_detr", move(inputs, device), metas=metas)
    assert out_cm["geq_logit"].shape == (2,)
assert len(cm_wrapped.handles) == 0
assert len(root.input_txt_proj._forward_hooks) == before_txt
assert [len(layer._forward_hooks) for layer in layers] == before_enc
try:
    forward(cm_wrapped, "moment_detr", move(inputs, device), metas=metas)
except RuntimeError:
    pass
else:
    raise AssertionError("Expected RuntimeError when calling forward() on closed GEQFull")
print("stage1_dmma_geq_hooks_ok")
"""
    out = _run_py(worker_code, str(tmp_path))
    assert "stage1_dmma_geq_hooks_ok" in out


@pytest.mark.assets
def test_stage2_frozen_geq_smoke_digest_invariance_and_hook_cleanup(tmp_path: Path):
    """Run train_stage2_geq(..., smoke=True) and verify frozen Stage-1 digest invariance + hook cleanup."""
    worker_code = """
import sys
from pathlib import Path
import torch
from unigmr.backbones.registry import encoder_layers, encoder_root, get_spec
from unigmr.checkpoint import load_trained_model
from unigmr.paths import checkpoint_path
from unigmr.training.stage2_geq import FrozenGEQ, state_digest, train_stage2_geq

out_dir = Path(sys.argv[1])
device = "cuda:0" if torch.cuda.is_available() else "cpu"

res = train_stage2_geq(
    backbone="moment_detr",
    variant="dmma",
    output=out_dir / "s2_smoke",
    device=device,
    smoke=True,
)
assert res["status"] == "smoke_passed"
assert torch.isfinite(torch.tensor(res["bce_loss"]))
assert res["base_params"] > 0 and res["geq_params"] == 1_581_825

# Explicit hook cleanup + digest invariance check on FrozenGEQ
base_p = checkpoint_path("moment_detr", "dmma", must_exist=True)
base, _ = load_trained_model("moment_detr", base_p, device=device)
digest_before = state_digest(base)
root = encoder_root(base, "moment_detr")
layers = encoder_layers(base, "moment_detr")
n_txt = len(root.input_txt_proj._forward_hooks)
n_enc = [len(layer._forward_hooks) for layer in layers]

wrapped = FrozenGEQ(base, get_spec("moment_detr")).to(device)
wrapped.train()
assert all(not m.training for m in wrapped.base.modules())
assert all(not p.requires_grad for p in wrapped.base.parameters())
assert state_digest(wrapped.base) == digest_before
wrapped.close()
assert len(root.input_txt_proj._forward_hooks) == n_txt
assert [len(layer._forward_hooks) for layer in layers] == n_enc
print("stage2_geq_smoke_ok")
"""
    out = _run_py(worker_code, str(tmp_path))
    assert "stage2_geq_smoke_ok" in out


@pytest.mark.assets
def test_capacity_lbind_all_four_variants_smoke_and_overwrite_guard(tmp_path: Path):
    """Run all 4 Table 2(b)/S2 train_capacity_lbind variants (smoke_steps=2) & verify overwrite guard."""
    worker_code = """
import sys
from pathlib import Path
import torch
from unigmr import checkpoint as ck
from unigmr.backbones.registry import build, forward, get_decoder_module
from unigmr.config import compose_config
from unigmr.modules import ZeroInitMLPShell
from unigmr.training.ablations import attach_native_lbind_hook, detach_native_lbind_hook, train_capacity_lbind

out_root = Path(sys.argv[1])
variant = sys.argv[2]
device = "cuda:0" if torch.cuda.is_available() else "cpu"
out_dir = out_root / variant

summary = train_capacity_lbind(
    backbone="moment_detr",
    variant=variant,
    output=out_dir,
    device=device,
    max_epochs=2,
    patience=2,
    smoke_steps=2,
)
assert summary["variant"] == variant
assert summary["backbone"] == "moment_detr"
assert summary["test_used_for_selection"] is False
assert (out_dir / "best.pt").is_file()
assert (out_dir / "summary.json").is_file()

saved = ck.load(out_dir / "best.pt", allow_legacy=False)
assert saved["test_used_for_selection"] is False
sd = saved["model"]

if variant == "mlp_adapter":
    assert any(k.endswith("query_cgp.fc1.weight") for k in sd)
    reloaded, _ = ck.load_trained_model("moment_detr", out_dir / "best.pt", device=device)
    assert any(isinstance(m, ZeroInitMLPShell) for m in reloaded.modules())
elif variant == "dmma_noloss":
    ema_keys = [k for k in sd if k.endswith("top1_ema")]
    assert ema_keys, "Expected top1_ema buffer in dmma_noloss checkpoint"
    ema = sd[ema_keys[0]].float()
    uniform = torch.full_like(ema, 1.0 / len(ema))
    assert not torch.allclose(ema, uniform), "dmma_noloss failed to update DQR top1_ema"
    assert float(saved["config"]["architecture"]["dmma_loss_coef"]) == 0.0
elif variant == "rtr_noloss":
    assert saved["config"]["architecture"]["dmma_active_modules"] == "A"
    assert float(saved["config"]["architecture"]["dmma_loss_coef"]) == 0.0
elif variant == "baseline_native_lbind":
    assert float(saved["config"]["architecture"]["dmma_loss_coef"]) == 0.2
    # Verify attach_native_lbind_hook captures normalized temporal attention cleanly
    cfg = compose_config("moment_detr", experiment="baseline")
    m, crit = build(cfg, device=device)
    layer0 = get_decoder_module(m, "moment_detr").layers[0]
    ca = getattr(layer0, "cross_attn", None) or getattr(layer0, "multihead_attn", None)
    hooks_before = len(ca._forward_hooks)
    attach_native_lbind_hook(m, "moment_detr")
    assert len(ca._forward_hooks) == hooks_before + 1
    out = forward(
        m,
        "moment_detr",
        {
            "src_vid": torch.randn(2, 12, 2818, device=device),
            "src_vid_mask": torch.ones(2, 12, device=device),
            "src_txt": torch.randn(2, 6, 512, device=device),
            "src_txt_mask": torch.ones(2, 6, device=device),
        },
    )
    assert "query_cgp_temporal_attention" in out
    assert out["query_cgp_temporal_attention"].shape == (2, 10, 12)
    assert torch.allclose(out["query_cgp_temporal_attention"].sum(dim=-1), torch.ones(2, 10, device=device), atol=1e-5)
    detach_native_lbind_hook(m)
    detach_native_lbind_hook(m)  # idempotent
    assert len(ca._forward_hooks) == hooks_before
    assert getattr(m, "_native_lbind_handle", None) is None
    assert getattr(m, "_native_lbind_orig_forward", None) is None

# Overwrite guard: re-running without resume=True on an existing best.pt must fail fast
try:
    train_capacity_lbind(
        backbone="moment_detr",
        variant=variant,
        output=out_dir,
        device=device,
        max_epochs=2,
        patience=2,
        smoke_steps=0,
        resume=False,
    )
except ValueError as err:
    assert "best.pt" in str(err) or "last.pt" in str(err) or "resume" in str(err).lower()
else:
    raise AssertionError(f"Expected overwrite guard ValueError for {variant}")

print(f"capacity_lbind_{variant}_ok")
"""
    variants = ("mlp_adapter", "rtr_noloss", "dmma_noloss", "baseline_native_lbind")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_run_py, worker_code, str(tmp_path), v) for v in variants]
        for fut in as_completed(futs):
            assert "_ok" in fut.result()


def test_sa_qd_frozen_self_attention_gradients_across_decoder_types():
    """Verify patch_sa_qd freezes decoder self-attention (grad is None) across all 3 patch code paths."""
    worker_code = """
import sys
import torch
from unigmr.backbones.registry import build, forward, get_decoder_module
from unigmr.config import compose_config
from unigmr.data import collate, move
from unigmr.training.ablations import patch_sa_qd

bb = sys.argv[1]
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch.manual_seed(2023)

cfg = compose_config(bb, experiment="sa_qd")
model, criterion = build(cfg, device=device)
info = patch_sa_qd(model, bb, qd_rate=0.25)
assert info["removed_sa_layers"] > 0

decoder = get_decoder_module(model, bb)
sa_prefixes = ("sa_", "self_attn", "norm1", "gate_self_attn") if bb == "eatr" else ("sa_", "self_attn", "norm1")
sa_params = [
    (f"layer{idx}.{name}", par)
    for idx, layer in enumerate(decoder.layers)
    for name, par in layer.named_parameters()
    if name.startswith(sa_prefixes)
]
assert sa_params, f"Expected self-attention parameters on {bb}"
assert all(not par.requires_grad for _, par in sa_params)

items = [
    {
        "meta": {"qid": 10, "vid": "v1.mp4", "duration": 24.0, "relevant_windows": [[4.0, 12.0]]},
        "video": torch.randn(12, 2818),
        "query": torch.randn(6, 512),
        "spans": torch.tensor([[1.0 / 3.0, 1.0 / 3.0]], dtype=torch.float32),
        "masks": torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32),
        "saliency": torch.tensor([0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=torch.float32),
        "pos": [2, 5],
        "neg": [0, 11],
    },
    {
        "meta": {"qid": 11, "vid": "v2.mp4", "duration": 20.0, "relevant_windows": []},
        "video": torch.randn(10, 2818),
        "query": torch.randn(5, 512),
        "spans": torch.zeros((0, 2), dtype=torch.float32),
        "masks": torch.zeros((0, 10), dtype=torch.float32),
        "saliency": torch.zeros(10, dtype=torch.float32),
        "pos": [0, 0],
        "neg": [0, 9],
    },
]
metas, inputs, targets = collate(items)
inputs, targets = move(inputs, device), move(targets, device)
model.train()
criterion.train()
out = forward(model, bb, inputs, targets=targets, metas=metas, epoch=0)
loss, _ = criterion(out, targets, 0)
assert torch.isfinite(loss)
loss.backward()

for pname, par in sa_params:
    assert par.grad is None, f"Self-attention parameter {bb}.{pname} received a gradient!"

nonzero_trainable = sum(
    1 for par in model.parameters() if par.requires_grad and par.grad is not None and torch.isfinite(par.grad).all()
)
assert nonzero_trainable > 0
print(f"sa_qd_grad_check_{bb}_ok ({len(sa_params)} SA params frozen)")
"""
    # Covers all 3 patch_sa_only/patch_sa_qd branches: moment_detr, eatr, and rm_self_attn_decoder (qd_detr, bam_detr)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_run_py, worker_code, bb) for bb in ("moment_detr", "eatr", "qd_detr", "bam_detr")]
        for fut in as_completed(futs):
            assert "_ok" in fut.result()


@pytest.mark.assets
def test_train_sa_qd_smoke_steps_and_overwrite_guard(tmp_path: Path):
    """Run train_sa_qd(..., smoke_steps=2) end-to-end into tmp_path and check overwrite guard."""
    worker_code = """
import sys
from pathlib import Path
import torch
from unigmr import checkpoint as ck
from unigmr.training.ablations import train_sa_qd

out_dir = Path(sys.argv[1]) / "sa_qd_smoke"
device = "cuda:0" if torch.cuda.is_available() else "cpu"

summary = train_sa_qd(
    backbone="moment_detr",
    output=out_dir,
    device=device,
    max_epochs=2,
    patience=2,
    smoke_steps=2,
)
assert summary["variant"] == "sa_qd"
assert summary["backbone"] == "moment_detr"
assert summary["test_used_for_selection"] is False
assert (out_dir / "best.pt").is_file()
assert (out_dir / "summary.json").is_file()

saved = ck.load(out_dir / "best.pt", allow_legacy=False)
assert saved["test_used_for_selection"] is False

try:
    train_sa_qd(backbone="moment_detr", output=out_dir, device=device, max_epochs=2, patience=2, smoke_steps=0, resume=False)
except ValueError as err:
    assert "best.pt" in str(err) or "last.pt" in str(err) or "resume" in str(err).lower()
else:
    raise AssertionError("Expected overwrite guard ValueError for train_sa_qd")

print("train_sa_qd_smoke_ok")
"""
    out = _run_py(worker_code, str(tmp_path))
    assert "train_sa_qd_smoke_ok" in out


def test_amr_two_stage_weight_transfer_distill_losses_and_stage_normalization(tmp_path: Path):
    """Verify AMR pretrain->distill set_active_weights, loss_dill/loss_disc backward, and config_from_checkpoint."""
    worker_code = """
import sys
from pathlib import Path
import torch
from unigmr import checkpoint as ck
from unigmr.backbones.registry import build, forward
from unigmr.config import compose_config, config_from_checkpoint
from unigmr.data import collate, move
from unigmr.training.amr_stage2 import build_batch_neg_mask, set_active_weights
from unigmr.training.stage2_geq import state_digest

out_dir = Path(sys.argv[1])
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch.manual_seed(2023)

items = [
    {
        "meta": {"qid": 42, "vid": "amr_v1.mp4", "duration": 24.0, "relevant_windows": [[4.0, 10.0]]},
        "video": torch.randn(12, 2818),
        "query": torch.randn(6, 512),
        "spans": torch.tensor([[7.0 / 24.0, 6.0 / 24.0]], dtype=torch.float32),
        "masks": torch.tensor([[0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.float32),
        "saliency": torch.tensor([0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=torch.float32),
        "pos": [2, 4],
        "neg": [0, 11],
    },
    {
        "meta": {"qid": 43, "vid": "amr_v2.mp4", "duration": 20.0, "relevant_windows": []},
        "video": torch.randn(10, 2818),
        "query": torch.randn(5, 512),
        "spans": torch.zeros((0, 2), dtype=torch.float32),
        "masks": torch.zeros((0, 10), dtype=torch.float32),
        "saliency": torch.zeros(10, dtype=torch.float32),
        "pos": [0, 0],
        "neg": [0, 9],
    },
]
metas, inputs_cpu, targets_cpu = collate(items)
inputs, targets = move(inputs_cpu, device), move(targets_cpu, device)

# 1) Stage-1 Pretrain (K=10)
pre_cfg = compose_config("amr", experiment="dmma")
assert pre_cfg["architecture"]["stage"] == "pretrain"
teacher, pre_crit = build(pre_cfg, device=device)
teacher.train()
pre_crit.train()
opt_pre = torch.optim.AdamW([p for p in teacher.parameters() if p.requires_grad], lr=3e-5)
opt_pre.zero_grad(set_to_none=True)
pre_out = forward(teacher, "amr", inputs, targets=targets, metas=metas, epoch=0)
assert pre_out["hs"].shape[-2] == 10
assert pre_out["query_cgp_temporal_attention"].shape == (2, 10, 12)
pre_loss, _ = pre_crit(pre_out, targets, epoch=0)
assert torch.isfinite(pre_loss)
pre_loss.backward()
opt_pre.step()

pre_ckpt = out_dir / "amr_pretrain.pt"
ck.save(
    pre_ckpt,
    {
        "stage": "gmr",
        "amr_stage": "pretrain_dmma",
        "backbone": "amr",
        "config": pre_cfg,
        "epoch": 1,
        "model": teacher.state_dict(),
    },
)

# Freeze teacher
teacher.requires_grad_(False)
teacher.eval()
teacher_digest = state_digest(teacher)

# 2) Stage-2 Distill (K=20) weight transfer via set_active_weights
distill_cfg = compose_config("amr", experiment="amr_distill")
assert distill_cfg["architecture"]["stage"] == "distill"
student, distill_crit = build(distill_cfg, device=device)
missing, unexpected = student.load_state_dict(teacher.state_dict(), strict=False)
assert not unexpected, f"Unexpected keys loading pretrain into distill: {unexpected}"
assert len(missing) > 0, "Expected distill-only keys before set_active_weights"

set_active_weights(student)
pdict = dict(student.named_parameters())
copied_checks = 0
for name, par in student.named_parameters():
    if "_active" in name:
        src = name.replace("_active", "")
        if src in pdict and pdict[src].shape == par.shape:
            assert torch.equal(par.data, pdict[src].data), f"Mismatch for {name}"
            copied_checks += 1
    elif name.endswith(".new_query_embed.weight"):
        src = name.replace(".new_query_embed.weight", ".query_embed.weight")
        assert torch.equal(par.data, pdict[src].data), f"Mismatch for {name}"
        copied_checks += 1
assert copied_checks > 0

# 3) Distill forward + loss_dill + loss_disc + L_bind + backward
student.train()
distill_crit.train()
opt_distill = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=3e-5)
opt_distill.zero_grad(set_to_none=True)
targets["src_neg_mask"] = build_batch_neg_mask(metas, inputs, targets, {42: [[14.0, 20.0]], 43: []}, clip_seconds=2.0)
assert targets["src_neg_mask"][0].sum().item() > 0
assert targets["src_neg_mask"][1].sum().item() == 0

with torch.no_grad():
    teacher_out = forward(teacher, "amr", inputs, targets=targets, metas=metas, epoch=0)
student_out = forward(student, "amr", inputs, targets=targets, metas=metas, epoch=0)
assert student_out["query_cgp_temporal_attention"].shape == (2, 20, 12)
student_out["pretrain_hs"] = teacher_out["hs"]
distill_loss, loss_dict = distill_crit(student_out, targets, epoch=0)
assert torch.isfinite(distill_loss)
assert "loss_dill" in loss_dict and torch.isfinite(loss_dict["loss_dill"])
assert "loss_disc" in loss_dict and torch.isfinite(loss_dict["loss_disc"])
assert "loss_query_cgp_bind" in loss_dict and torch.isfinite(loss_dict["loss_query_cgp_bind"])
distill_loss.backward()
opt_distill.step()
assert state_digest(teacher) == teacher_digest, "Frozen AMR teacher mutated during distill step"

distill_ckpt = out_dir / "amr_distill.pt"
ck.save(
    distill_ckpt,
    {
        "stage": "gmr",
        "amr_stage": "distill_dmma",
        "backbone": "amr",
        "config": distill_cfg,
        "epoch": 1,
        "model": student.state_dict(),
    },
)

# 4) config_from_checkpoint stage normalization + strict reload
cfg_pre_loaded = config_from_checkpoint(pre_ckpt, backbone="amr")
cfg_dis_loaded = config_from_checkpoint(distill_ckpt, backbone="amr")
assert cfg_pre_loaded["architecture"]["stage"] == "pretrain"
assert cfg_dis_loaded["architecture"]["stage"] == "distill"

m_pre, _ = ck.load_trained_model("amr", pre_ckpt, device=device)
m_dis, _ = ck.load_trained_model("amr", distill_ckpt, device=device)
assert sum(p.numel() for p in m_dis.parameters()) > sum(p.numel() for p in m_pre.parameters())
print("amr_two_stage_smoke_ok")
"""
    out = _run_py(worker_code, str(tmp_path))
    assert "amr_two_stage_smoke_ok" in out


@pytest.mark.assets
def test_flashvtg_stage2_geq_smoke(tmp_path: Path):
    """Run FlashVTG-GMR Stage-2 GEQ smoke test (frozen encoder parity + GEQ-only update + 7-split check)."""
    worker_code = """
import sys
from pathlib import Path
import torch
from unigmr.flashvtg.runner import run_flashvtg_smoke

out_dir = Path(sys.argv[1]) / "flashvtg_smoke"
device = "cuda:0" if torch.cuda.is_available() else "cpu"
report = run_flashvtg_smoke(output_dir=out_dir, device=device)
assert report["passed"] is True
assert report["depth"] == 3
assert round(report["geq_params"] / 1e6, 2) == 2.11
assert report["max_txt_diff"] <= 1e-4
assert report["max_vid_diff"] <= 1e-4
assert (out_dir / "inputs.json").is_file()
print("flashvtg_smoke_ok")
"""
    out = _run_py(worker_code, str(tmp_path), timeout=600)
    assert "flashvtg_smoke_ok" in out


# ---------------------------------------------------------------------------
# 3. Non-editable wheel build & isolated import verification
# ---------------------------------------------------------------------------


def test_non_editable_wheel_build_and_isolated_imports(tmp_path: Path):
    """Build a .whl into tmp_path, extract to tmp_path/site, and verify isolated imports outside REPO_ROOT."""
    # Stage only package metadata + src/ so pip wheel never copies symlinked multi-GB asset dirs or pollutes REPO_ROOT
    stage_dir = tmp_path / "pkg_src"
    stage_dir.mkdir()
    for fname in ("pyproject.toml", "README.md", "LICENSE", "requirements.txt"):
        shutil.copy2(REPO_ROOT / fname, stage_dir / fname)
    shutil.copytree(
        REPO_ROOT / "src",
        stage_dir / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )

    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    proc = subprocess.run(
        [PY, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", str(stage_dir), "-w", str(wheel_dir)],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        check=False,
    )
    assert proc.returncode == 0, f"pip wheel failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    wheels = list(wheel_dir.glob("unigmr-*.whl"))
    assert len(wheels) == 1, f"Expected exactly 1 wheel, got {wheels}"
    whl_path = wheels[0]

    # Verify every file under src/unigmr/ is packaged in the wheel
    with zipfile.ZipFile(whl_path) as zf:
        packaged = set(zf.namelist())
        site_dir = tmp_path / "site"
        site_dir.mkdir()
        zf.extractall(site_dir)

    expected_src = {
        str(p.relative_to(REPO_ROOT / "src"))
        for p in (REPO_ROOT / "src").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")
    }
    missing = sorted(expected_src - packaged)
    assert not missing, f"Files under src/ missing from built wheel: {missing[:20]}"

    # Construct a strictly isolated environment pointing ONLY at tmp_path/site (outside REPO_ROOT)
    iso_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    iso_env["PYTHONPATH"] = str(site_dir)
    iso_env["PYTHONDONTWRITEBYTECODE"] = "1"
    run_cwd = tmp_path / "isolated_cwd"
    run_cwd.mkdir()

    # Subprocess A: import unigmr & activate a vendored DETR backbone from the extracted wheel
    detr_check = """
from importlib import import_module
from pathlib import Path
import sys
import unigmr
from unigmr.backbones.registry import activate

site = Path(sys.argv[1]).resolve()
assert Path(unigmr.__file__).resolve().is_relative_to(site), f"Imported outside wheel: {unigmr.__file__}"
activate("moment_detr")
mod = import_module("models.moment_detr_gmr.moment_detr")
assert Path(mod.__file__).resolve().is_relative_to(site), f"Vendored backbone outside wheel: {mod.__file__}"
assert hasattr(mod, "build_model")
print("wheel_detr_ok")
"""
    out_a = _run_py(detr_check, str(site_dir), env=iso_env, cwd=run_cwd)
    assert "wheel_detr_ok" in out_a

    # Subprocess B: import unigmr.flashvtg, unigmr.qvm2, unigmr.features & verify packaged runtime assets
    subsys_check = """
import gzip
import json
from pathlib import Path
import sys
import unigmr
import unigmr.cli
import unigmr.features
import unigmr.features.extract as feat_extract
import unigmr.flashvtg
import unigmr.flashvtg.runner as fvtg_runner
import unigmr.mllm
import unigmr.qvm2

site = Path(sys.argv[1]).resolve()
for mod in (unigmr, unigmr.flashvtg, unigmr.qvm2, unigmr.features, unigmr.mllm, unigmr.cli):
    assert Path(mod.__file__).resolve().is_relative_to(site), f"Module outside wheel: {mod.__file__}"

# Verify BPE vocab exists in wheel and is readable gzip text
bpe = Path(unigmr.features.__file__).resolve().parent / "clip_source" / "clip" / "bpe_simple_vocab_16e6.txt.gz"
assert bpe.is_file(), f"Missing BPE vocab in wheel: {bpe}"
with gzip.open(bpe, "rt", encoding="utf-8") as fh:
    first_line = fh.readline()
assert first_line.strip(), "Empty BPE vocab in wheel"
assert feat_extract.verify_vendored_assets()["bpe_vocab"].is_file()
assert feat_extract.source_hashes(), "Expected non-empty vendored feature source hashes"

# Verify QV-M^2 rotation_reference.json exists in wheel and parses as valid JSON
rot_ref = Path(unigmr.qvm2.__file__).resolve().parent / "rotation_reference.json"
assert rot_ref.is_file(), f"Missing rotation_reference.json in wheel: {rot_ref}"
rot_data = json.loads(rot_ref.read_text(encoding="utf-8"))
assert isinstance(rot_data, dict) and len(rot_data) > 0

# Verify FlashVTG upstream source & config exist in wheel
assert fvtg_runner.DEFAULT_FLASHVTG_CFG.is_file()
assert (fvtg_runner.DEFAULT_UPSTREAM_ROOT / "models" / "flash_vtg_gmr" / "model.py").is_file()
print("wheel_subsystems_ok")
"""
    out_b = _run_py(subsys_check, str(site_dir), env=iso_env, cwd=run_cwd)
    assert "wheel_subsystems_ok" in out_b


# ---------------------------------------------------------------------------
# 4. README.md link, conciseness, and command/flag audit
# ---------------------------------------------------------------------------


def test_readme_conciseness_links_and_commands():
    """Verify README.md is concise (<= 220 lines), all relative links exist, and all commands/flags are valid."""
    readme_path = REPO_ROOT / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) <= 220, f"README.md grew too long ({len(lines)} lines > 220)"

    # 1) Relative link & HTML img src audit
    md_links = re.findall(r"\[[^\]]*\]\(([^)]+)\)", text)
    img_srcs = re.findall(r'<img\s+[^>]*src="([^"]+)"', text)
    for target in (*md_links, *img_srcs):
        raw = target.strip()
        if raw.startswith(("http://", "https://", "mailto:", "#")):
            continue
        rel = raw.split("#", 1)[0]
        assert (REPO_ROOT / rel).exists(), f"Broken relative link in README.md: {raw!r}"

    # 2) Extract all ./reproduce.sh and python -m commands (both fenced code blocks and inline table backticks)
    reproduce_cmds: list[str] = []
    py_mod_cmds: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("./reproduce.sh "):
            reproduce_cmds.append(stripped.split("&&", 1)[0].strip())
        elif stripped.startswith(("python -m unigmr", "python3 -m unigmr")):
            py_mod_cmds.append(stripped.split("&&", 1)[0].strip())
        for inline in re.findall(r"`([^`]+)`", line):
            s_in = inline.strip()
            if s_in.startswith("./reproduce.sh "):
                reproduce_cmds.append(s_in.split("&&", 1)[0].strip())
            elif s_in.startswith(("python -m unigmr", "python3 -m unigmr")):
                py_mod_cmds.append(s_in.split("&&", 1)[0].strip())

    assert len(reproduce_cmds) >= 20, f"Expected >=20 ./reproduce.sh commands in README.md, found {len(reproduce_cmds)}"
    assert len(py_mod_cmds) >= 5, f"Expected >=5 python -m commands in README.md, found {len(py_mod_cmds)}"

    valid_wrapper_cmds = {
        "setup",
        "verify",
        "table1",
        "table2",
        "table3",
        "supp-diagnostics",
        "supp-benchmarks",
        "figures",
        "train",
        "eval",
        "fuse",
        "table",
        "diagnose",
        "latency",
        "visualize",
        "cli",
        "help",
    }
    cli_direct = {"train", "eval", "fuse", "table", "diagnose", "latency", "visualize"}
    cli_parser = build_parser()
    help_cache: dict[str, str] = {}

    def _get_wrapper_help(subcmd: str) -> str:
        if subcmd not in help_cache:
            env = {**os.environ, "UNIGMR_PYTHON": PY, "PYTHONDONTWRITEBYTECODE": "1"}
            proc = subprocess.run(
                ["bash", str(REPO_ROOT / "reproduce.sh"), subcmd, "--help"],
                capture_output=True,
                text=True,
                cwd=str(REPO_ROOT),
                env=env,
                check=False,
            )
            assert proc.returncode == 0, f"./reproduce.sh {subcmd} --help failed:\n{proc.stderr}"
            help_cache[subcmd] = proc.stdout + "\n" + proc.stderr
        return help_cache[subcmd]

    # Substitute shell loop variables to validate full argparse parsing on CLI commands
    shell_var_subs = {
        "$bb": "moment_detr",
        "$m": "abc-A",
        "$v": "mlp_adapter",
        "$mask": "A",
        "$UNIGMR_ASSETS": "/tmp/assets",
    }

    for cmd_str in reproduce_cmds:
        tokens = shlex.split(cmd_str)
        assert tokens[0] == "./reproduce.sh" and len(tokens) >= 2
        subcmd = tokens[1]
        assert subcmd in valid_wrapper_cmds, f"Unknown ./reproduce.sh subcommand in README.md: {cmd_str!r}"
        if subcmd == "setup":
            continue
        help_text = _get_wrapper_help(subcmd)
        flags = [tok.split("=", 1)[0] for tok in tokens[2:] if tok.startswith("--")]
        for flag in flags:
            assert flag in help_text, f"Flag {flag!r} not in `./reproduce.sh {subcmd} --help` (cmd: {cmd_str!r})"
        if subcmd in cli_direct:
            resolved_tokens = [subcmd]
            for tok in tokens[2:]:
                for var, val in shell_var_subs.items():
                    tok = tok.replace(var, val)
                resolved_tokens.append(tok)
            parsed = cli_parser.parse_args(resolved_tokens)
            assert parsed.command == subcmd

    # Validate every `python -m <module> ...` command
    mod_help_cache: dict[str, str] = {}
    for cmd_str in py_mod_cmds:
        tokens = shlex.split(cmd_str)
        assert len(tokens) >= 3 and tokens[1] == "-m"
        mod_name = tokens[2]
        if mod_name not in mod_help_cache:
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
            proc = subprocess.run(
                [PY, "-m", mod_name, "--help"],
                capture_output=True,
                text=True,
                cwd=str(REPO_ROOT),
                env=env,
                check=False,
            )
            assert proc.returncode == 0, f"python -m {mod_name} --help failed:\n{proc.stderr}"
            mod_help_cache[mod_name] = proc.stdout + "\n" + proc.stderr
        help_text = mod_help_cache[mod_name]
        for tok in tokens[3:]:
            if tok.startswith("--"):
                flag = tok.split("=", 1)[0]
                assert flag in help_text, f"Flag {flag!r} not in `python -m {mod_name} --help` (cmd: {cmd_str!r})"
            elif not tok.startswith("$") and "/" not in tok and tok not in ("cuda:0", "baseline", "dmma"):
                # Positional subcommand (e.g. `all` for unigmr.flashvtg.runner)
                assert tok in help_text, f"Arg {tok!r} not in `python -m {mod_name} --help` (cmd: {cmd_str!r})"


def test_configure_data_consistency_with_and_without_data_root(tmp_path: Path):
    """Verify configure_data populates all 8 splits consistently whether data_root is set or None."""
    from unigmr.config import compose_config, configure_data

    cfg_default = compose_config("moment_detr", experiment="dmma")
    expected_splits = {"train", "val", "test_standard", "test_full", *QUERY_STYLES}
    assert set(cfg_default["data"]["splits"].keys()) == expected_splits

    cfg_custom = compose_config("moment_detr", experiment="dmma")
    configure_data(cfg_custom, split="question", data_root=tmp_path)
    assert set(cfg_custom["data"]["splits"].keys()) == expected_splits
    assert str(tmp_path / "query_style_text_features" / "question") == cfg_custom["data"]["features"]["standard"]


def test_paths_dynamic_unigmr_assets_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify UNIGMR_ASSETS runtime overrides update dynamic path accessors without re-import."""
    import unigmr.paths as up

    monkeypatch.setenv("UNIGMR_ASSETS", str(tmp_path))
    resolved = tmp_path.resolve()
    assert up.get_assets_root() == resolved
    assert up.ASSETS_ROOT == resolved
    assert up.get_data_dir() == resolved / "data"
    assert up.DATA_DIR == resolved / "data"
    assert up.get_checkpoints_dir() == resolved / "checkpoints"
    assert up.CHECKPOINTS_DIR == resolved / "checkpoints"
    assert up.get_recorded_dir() == resolved / "recorded"
    assert up.RECORDED_DIR == resolved / "recorded"
