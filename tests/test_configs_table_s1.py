"""Verify all configs/ JSON files match v16 Table S1 training schedules and fusion specs."""
from __future__ import annotations

import pytest

from unigmr.config import compose_config, config_from_checkpoint, load_config
from unigmr.io import read_json, sha256
from unigmr.paths import BACKBONES, CONFIGS_DIR, DMMA_MASKS, REPO_ROOT, resolve_asset

# Exact v16 Supplement Table S1 per-backbone Stage-1 schedules:
#   backbone -> (baseline_bs, dmma_bs, lr, max_epochs, base_patience, dmma_patience, num_queries)
TABLE_S1_SCHEDULES: dict[str, tuple[int, int, float, int, int, int, int]] = {
    "moment_detr": (8, 8, 3e-5, 200, 50, 50, 10),
    "qd_detr": (8, 8, 3e-5, 200, 50, 50, 10),
    "cg_detr": (8, 8, 3e-5, 200, 50, 50, 10),
    "bam_detr": (8, 8, 3e-5, 200, 50, 50, 10),
    "uvcom": (8, 8, 3e-5, 200, 50, 20, 30),
    "sim_detr": (8, 8, 5e-5, 400, 50, 50, 10),
    "bm_detr": (8, 8, 3e-5, 200, 20, 20, 10),
    "eatr": (32, 8, 3e-5, 200, 20, 20, 10),
    "amr": (8, 8, 3e-5, 200, 50, 50, 10),
}


def test_backbone_config_directory_has_exact_nine_v16_backbones():
    found = sorted(p.stem for p in (CONFIGS_DIR / "backbones").glob("*.json"))
    assert found == sorted(BACKBONES)
    assert len(found) == 9


@pytest.mark.parametrize("backbone", BACKBONES)
def test_table_s1_baseline_and_dmma_schedules(backbone: str):
    base_bs, dmma_bs, lr, epochs, base_pat, dmma_pat, num_q = TABLE_S1_SCHEDULES[backbone]

    cfg_base = compose_config(backbone, experiment="baseline")
    p_base = cfg_base["protocol"]
    assert p_base["seed"] == 2023
    assert p_base["weight_decay"] == pytest.approx(1e-4)
    assert p_base["gradient_clip"] == pytest.approx(0.1)
    assert p_base["amp"] is False
    assert p_base["validation_every"] == 1
    assert p_base["batch_size"] == base_bs
    assert p_base["learning_rate"] == pytest.approx(lr)
    assert p_base["max_epochs"] == epochs
    assert p_base["patience"] == base_pat
    assert p_base["geq_max_epochs"] == 200
    assert p_base["geq_patience"] == 20
    assert p_base["geq_lr_head"] == pytest.approx(3e-5)
    assert cfg_base["architecture"]["hidden_dim"] == 256
    assert cfg_base["architecture"]["num_queries"] == num_q
    assert cfg_base["architecture"].get("interlayer_adapter_type") is None

    cfg_dmma = compose_config(backbone, experiment="dmma")
    p_dmma = cfg_dmma["protocol"]
    assert p_dmma["batch_size"] == dmma_bs
    assert p_dmma["learning_rate"] == pytest.approx(lr)
    assert p_dmma["max_epochs"] == epochs
    assert p_dmma["patience"] == dmma_pat
    arch = cfg_dmma["architecture"]
    assert arch["interlayer_adapter_type"] == "dmma"
    assert arch["dmma_active_modules"] == "ABC"
    assert arch["dmma_beta"] == pytest.approx(0.05)
    assert arch["dmma_lambda_nov"] == pytest.approx(0.2)
    assert arch["dmma_p_max"] == pytest.approx(0.25)
    assert arch["dmma_alpha"] == pytest.approx(0.25)
    assert arch["dmma_warmup"] == 5
    assert arch["dmma_ema_decay"] == pytest.approx(0.95)
    assert arch["dmma_loss_coef"] == pytest.approx(0.2)
    assert arch["use_query_cgp"] is False


def test_amr_two_stage_pretrain_to_distill_schedule():
    pretrain = compose_config("amr", experiment="dmma")
    assert pretrain["protocol"]["max_epochs"] == 200
    assert pretrain["protocol"]["patience"] == 50
    assert pretrain["protocol"]["batch_size"] == 8
    assert pretrain["protocol"]["learning_rate"] == pytest.approx(3e-5)
    assert pretrain["architecture"]["stage"] == "pretrain"
    assert pretrain["architecture"]["num_queries"] == 10

    distill = compose_config("amr", experiment="amr_distill")
    assert distill["protocol"]["max_epochs"] == 100
    assert distill["protocol"]["patience"] == 30
    assert distill["protocol"]["batch_size"] == 8
    assert distill["protocol"]["learning_rate"] == pytest.approx(3e-5)
    assert distill["architecture"]["stage"] == "distill"


def test_sim_detr_unified_200ep_abc_ablation_override():
    # Main Sim-DETR uses 400 ep, lr=5e-5; Table 2(a) unified ablation uses 200 ep, lr=3e-5, pat=50
    for mask in DMMA_MASKS:
        cfg = compose_config("sim_detr", experiment=f"abc-{mask}")
        assert cfg["protocol"]["max_epochs"] == 200
        assert cfg["protocol"]["learning_rate"] == pytest.approx(3e-5)
        assert cfg["protocol"]["patience"] == 50
        assert cfg["architecture"]["dmma_active_modules"] == mask


def test_all_experiment_configs_parse_and_validate():
    exp_dir = CONFIGS_DIR / "experiments"
    expected_top = {
        "amr_distill",
        "baseline",
        "capacity_lbind",
        "dmma",
        "flashvtg",
        "geq",
        "joint_ft",
        "qvm2",
        "sa_qd",
    }
    found_top = {p.stem for p in exp_dir.glob("*.json")}
    assert found_top == expected_top

    found_abc = {p.stem for p in (exp_dir / "abc").glob("*.json")}
    assert found_abc == set(DMMA_MASKS)

    # Stage-2 GEQ freezes Stage-1 and uses lr=3e-5, pat=20, C=0.01
    geq_cfg = compose_config("moment_detr", experiment="geq")
    assert geq_cfg["protocol"]["geq_lr_native"] == 0.0
    assert geq_cfg["protocol"]["geq_lr_head"] == pytest.approx(3e-5)
    assert geq_cfg["protocol"]["geq_patience"] == 20
    assert geq_cfg["extra"]["freeze_stage1"] is True
    assert geq_cfg["extra"]["fusion_c"] == pytest.approx(0.01)

    # Joint FT unfreezes Stage-1 with native lr=1e-5, head lr=3e-5
    jft_cfg = compose_config("moment_detr", experiment="joint_ft")
    assert jft_cfg["protocol"]["geq_lr_native"] == pytest.approx(1e-5)
    assert jft_cfg["protocol"]["geq_lr_head"] == pytest.approx(3e-5)
    assert jft_cfg["extra"]["freeze_stage1"] is False

    # Capacity & L_bind control definitions
    cap_raw = read_json(exp_dir / "capacity_lbind.json")
    assert set(cap_raw["extra"]["backbones"]) == {"moment_detr", "qd_detr", "bam_detr"}
    assert set(cap_raw["extra"]["variants"].keys()) == {
        "mlp_adapter",
        "rtr_noloss",
        "dmma_noloss",
        "baseline_native_lbind",
    }

    # QV-M2 and FlashVTG extra settings
    qvm2_raw = read_json(exp_dir / "qvm2.json")
    assert qvm2_raw["extra"]["backbones"] == ["moment_detr", "cg_detr", "sim_detr"]
    assert qvm2_raw["extra"]["num_splits"] == 17
    assert qvm2_raw["extra"]["tpr_target"] == pytest.approx(0.90)

    fvtg_raw = read_json(exp_dir / "flashvtg.json")
    assert fvtg_raw["extra"]["encoder_levels"] == 3
    assert fvtg_raw["extra"]["freeze_stage1"] is True
    assert fvtg_raw["extra"]["tpr_target"] == pytest.approx(0.85)


@pytest.mark.assets
def test_all_nine_fusion_configs_valid_and_match_checkpoints():
    fusion_dir = CONFIGS_DIR / "fusion"
    found = sorted(p.stem for p in fusion_dir.glob("*.json"))
    assert found == sorted(BACKBONES)

    for bb in BACKBONES:
        data = read_json(fusion_dir / f"{bb}.json")
        assert data["backbone"] == bb
        assert data["C"] == pytest.approx(0.01)
        assert data["w_dmma"] >= 0.0
        assert data["w_geq"] >= 0.0
        assert isinstance(data["intercept"], float)
        assert data["val_only"] is True
        assert data["test_used"] is False
        assert data["validation_queries"] == 465

        base_p = resolve_asset(data["base"], must_exist=True)
        geq_p = resolve_asset(data["geq_head"], must_exist=True)
        assert sha256(base_p) == data["dmma_sha256"]
        assert sha256(geq_p) == data["geq_sha256"]


def test_load_config_standalone_backbone_json():
    for bb in BACKBONES:
        cfg = load_config(CONFIGS_DIR / "backbones" / f"{bb}.json")
        assert cfg["backbone"] == bb
        assert "identity" in cfg


def test_sa_qd_per_backbone_schedules_match_released_protocol():
    for bb in BACKBONES:
        cfg = compose_config(bb, experiment="sa_qd")
        p = cfg["protocol"]
        expected_bs = 32 if bb == "eatr" else 8
        expected_lr = 5e-5 if bb == "sim_detr" else 3e-5
        expected_ep = 400 if bb == "sim_detr" else 200
        assert p["batch_size"] == expected_bs, bb
        assert p["learning_rate"] == pytest.approx(expected_lr), bb
        assert p["max_epochs"] == expected_ep, bb
        assert p["patience"] == 50, bb


def test_config_from_checkpoint_normalizes_embedded_amr_stage(tmp_path):
    import torch

    distill_cfg = compose_config("amr", experiment="amr_distill")
    ckpt_distill = tmp_path / "amr_distill.pt"
    torch.save({"format": 1, "amr_stage": "distill_dmma", "config": distill_cfg, "model": {}}, ckpt_distill)
    loaded_d = config_from_checkpoint(ckpt_distill, backbone="amr")
    assert loaded_d["architecture"]["stage"] == "distill"

    pre_cfg = compose_config("amr", experiment="dmma")
    ckpt_pre = tmp_path / "amr_pre.pt"
    torch.save({"format": 1, "amr_stage": "pretrain_sa_qd", "config": pre_cfg, "model": {}}, ckpt_pre)
    loaded_p = config_from_checkpoint(ckpt_pre, backbone="amr")
    assert loaded_p["architecture"]["stage"] == "pretrain"


def test_pyproject_package_data_covers_all_non_py_runtime_files():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10 fallback
        try:
            import tomli as tomllib  # type: ignore[no-redef]
        except ModuleNotFoundError:
            from setuptools._vendor import tomli as tomllib  # type: ignore[no-redef]

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pkg_data: dict[str, list[str]] = pyproject["tool"]["setuptools"]["package-data"]
    src_root = REPO_ROOT / "src" / "unigmr"

    covered: set[str] = set()
    for subpkg, patterns in pkg_data.items():
        sub_dir = src_root / subpkg.split(".", 1)[1]
        for pat in patterns:
            for hit in sub_dir.glob(pat):
                if hit.is_file():
                    covered.add(str(hit.relative_to(REPO_ROOT)))

    uncovered: list[str] = []
    for fpath in sorted(src_root.rglob("*")):
        if not fpath.is_file() or fpath.suffix == ".py" or "__pycache__" in fpath.parts:
            continue
        rel = str(fpath.relative_to(REPO_ROOT))
        if rel not in covered:
            uncovered.append(rel)
    assert not uncovered, f"Non-Python runtime files missing from pyproject.toml package-data: {uncovered}"
