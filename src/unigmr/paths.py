"""Central path resolution and canonical identifiers for UniGMR.

All large binary assets (datasets, pre-extracted features, checkpoints, archived
benchmark records) are resolved relative to the repository root (via local
symlinks created by ``scripts/setup_symlinks.sh``) or ``$UNIGMR_ASSETS``.
No machine-specific absolute paths are embedded anywhere.
"""
from __future__ import annotations

import os
from pathlib import Path

def _detect_repo_root() -> Path:
    """Detect repository root for both editable/source checkouts and wheel installs."""
    src_parent = Path(__file__).resolve().parents[2]
    if (src_parent / "configs").is_dir():
        return src_parent
    cwd = Path.cwd().resolve()
    if (cwd / "configs" / "backbones").is_dir() and (cwd / "pyproject.toml").is_file():
        return cwd
    return src_parent


REPO_ROOT: Path = _detect_repo_root()
CONFIGS_DIR: Path = REPO_ROOT / "configs"
RESULTS_DIR: Path = REPO_ROOT / "results"
RUNS_DIR: Path = REPO_ROOT / "runs"

# All 9 v16 DETR backbones in canonical order.
BACKBONES: tuple[str, ...] = (
    "moment_detr",
    "qd_detr",
    "cg_detr",
    "sim_detr",
    "eatr",
    "bm_detr",
    "bam_detr",
    "uvcom",
    "amr",
)

BACKBONE_DISPLAY_NAMES: dict[str, str] = {
    "moment_detr": "M-DETR",
    "qd_detr": "QD-DETR",
    "cg_detr": "CG-DETR",
    "sim_detr": "Sim-DETR",
    "eatr": "EaTR",
    "bm_detr": "BM-DETR",
    "bam_detr": "BAM-DETR",
    "uvcom": "UVCOM",
    "amr": "AMR",
}

QVM2_BACKBONES: tuple[str, ...] = ("moment_detr", "cg_detr", "sim_detr")
CAPACITY_ABLATION_BACKBONES: tuple[str, ...] = ("moment_detr", "qd_detr", "bam_detr")

QUERY_STYLES: tuple[str, ...] = ("question", "noun_phrase", "keyword", "verbose")
TEST_SPLITS: tuple[str, ...] = ("test_standard", "test_full", *QUERY_STYLES)

# 2^3 DMMA ablation masks (A = RTR, B = GSD, C = DQR).
DMMA_MASKS: tuple[str, ...] = ("none", "A", "B", "C", "BC", "AC", "AB", "ABC")
DMMA_PAPER_NAMES: dict[str, str] = {
    "none": "Baseline",
    "A": "RTR",
    "B": "GSD",
    "C": "DQR",
    "AB": "RTR+GSD",
    "AC": "RTR+DQR",
    "BC": "DQR+GSD",
    "ABC": "Full DMMA",
}

_BASELINE_ORIGINAL_FILES: dict[str, str] = {
    "moment_detr": "best.ckpt",
    "eatr": "best.ckpt",
    "sim_detr": "model_best.ckpt",
    "qd_detr": "best.pt",
    "cg_detr": "best.pt",
    "bm_detr": "best.pt",
    "bam_detr": "best.pt",
    "uvcom": "best.pt",
}


def _env_assets_root() -> Path | None:
    raw = os.environ.get("UNIGMR_ASSETS")
    if raw:
        return Path(raw).expanduser().resolve()
    return None


def get_assets_root() -> Path:
    """Return external asset root from ``$UNIGMR_ASSETS`` or default to ``REPO_ROOT``."""
    env_root = _env_assets_root()
    return env_root if env_root is not None else REPO_ROOT


def get_configs_dir() -> Path:
    """Return configs directory (local ``REPO_ROOT/configs`` or ``$UNIGMR_ASSETS/configs``)."""
    if CONFIGS_DIR.is_dir():
        return CONFIGS_DIR
    env_root = _env_assets_root()
    if env_root is not None and (env_root / "configs").is_dir():
        return env_root / "configs"
    return CONFIGS_DIR


def get_data_dir() -> Path:
    """Return dataset root directory (``$UNIGMR_ASSETS/data`` if set, else ``REPO_ROOT/data``)."""
    env_root = _env_assets_root()
    if env_root is not None:
        return env_root / "data"
    return REPO_ROOT / "data"


def get_checkpoints_dir() -> Path:
    """Return checkpoints root directory (``$UNIGMR_ASSETS/checkpoints`` if set, else ``REPO_ROOT/checkpoints``)."""
    env_root = _env_assets_root()
    if env_root is not None:
        return env_root / "checkpoints"
    return REPO_ROOT / "checkpoints"


def get_recorded_dir() -> Path:
    """Return archived records directory (``$UNIGMR_ASSETS/recorded`` if set, else ``REPO_ROOT/recorded``)."""
    env_root = _env_assets_root()
    if env_root is not None:
        return env_root / "recorded"
    return REPO_ROOT / "recorded"


def get_runs_dir() -> Path:
    """Return default local outputs root ``runs/``."""
    return RUNS_DIR


_DYNAMIC_PATH_GETTERS = {
    "ASSETS_ROOT": get_assets_root,
    "DATA_DIR": get_data_dir,
    "CHECKPOINTS_DIR": get_checkpoints_dir,
    "RECORDED_DIR": get_recorded_dir,
}


def __getattr__(name: str) -> Path:
    """Dynamically resolve legacy module-level path constants against ``$UNIGMR_ASSETS``."""
    getter = _DYNAMIC_PATH_GETTERS.get(name)
    if getter is not None:
        return getter()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_DYNAMIC_PATH_GETTERS))


def resolve_asset(rel_path: str | Path, must_exist: bool = True) -> Path:
    """Resolve an asset path against ``$UNIGMR_ASSETS``, ``REPO_ROOT``, or direct path.

    Also handles AMR two-stage fallback ``checkpoints/amr[_stage2]/...`` ->
    ``runs/new_backbones/amr[_stage2]/...`` when ``UNIGMR_ASSETS`` points to a
    source bundle without symlinks.
    """
    p = Path(rel_path)
    if p.is_absolute():
        if must_exist and not p.exists():
            raise FileNotFoundError(f"Required asset not found: {p}")
        return p

    env_root = _env_assets_root()
    assets_root = env_root if env_root is not None else REPO_ROOT
    candidates = [assets_root / p]
    parts = p.parts
    if len(parts) >= 2 and parts[0] == "checkpoints" and parts[1] in ("amr", "amr_stage2"):
        tail = Path(*parts[1:])
        candidates.append(assets_root / "runs" / "new_backbones" / tail)

    for candidate in candidates:
        if candidate.exists():
            return candidate

    if must_exist:
        raise FileNotFoundError(
            f"Required asset not found: {rel_path}. "
            f"Run `bash scripts/setup_symlinks.sh <assets_root>` or set UNIGMR_ASSETS."
        )
    return candidates[0]


def label_path(split: str, data_dir: str | Path | None = None) -> Path:
    """Resolve Soccer-GMR JSONL label path for a split."""
    base_dir = Path(data_dir).expanduser().resolve() if data_dir is not None else get_data_dir()
    name = "stage2_train" if split == "train" else split
    primary = base_dir / "labels" / f"{name}.jsonl"
    if primary.exists():
        return primary
    fallback_map = {
        "stage2_train": base_dir / "SoccerGMR_release_data_20261113/labels/Standard/train.jsonl",
        "val": base_dir / "SoccerGMR_release_data_20261113/labels/Standard/val.jsonl",
        "test_standard": base_dir / "SoccerGMR_release_data_20261113/labels/Standard/test.jsonl",
        "test_full": base_dir / "SoccerGMR_release_data_20261113/labels/Full/test.jsonl",
    }
    if name in fallback_map and fallback_map[name].exists():
        return fallback_map[name]
    return primary


def feature_root(split: str = "test_standard", data_dir: str | Path | None = None) -> Path:
    """Resolve Soccer-GMR feature root directory for Standard, Full, or Query-Style splits."""
    base_dir = Path(data_dir).expanduser().resolve() if data_dir is not None else get_data_dir()
    if split in QUERY_STYLES:
        return base_dir / "query_style_text_features" / split
    base = base_dir / "SoccerGMR_release_data_20261113/features"
    if split == "test_full":
        env = os.environ.get("UNIGMR_FULL_FEATURES") if data_dir is None else None
        return Path(env).expanduser().resolve() if env else (base / "Full")
    env = os.environ.get("UNIGMR_STANDARD_FEATURES") if data_dir is None else None
    return Path(env).expanduser().resolve() if env else (base / "Standard")


def qvm2_data_dir() -> Path:
    """Return QV-M²-GMR data root."""
    return get_data_dir() / "qvm2_gmr"


def fusion_config_path(backbone: str) -> Path:
    """Return validation-fitted non-negative fusion JSON path for a DETR backbone."""
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r}; expected one of {BACKBONES}")
    return get_configs_dir() / "fusion" / f"{backbone}.json"


def checkpoint_path(backbone: str, method: str, must_exist: bool = False) -> Path:
    """Return canonical checkpoint path for any of the 148 published v16 checkpoints.

    Supported ``method`` values:
      - ``"baseline"``: Stage-1 GMR Baseline (for AMR, 2-stage distill baseline)
      - ``"dmma"``: Stage-1 +DMMA (for AMR, 2-stage distill +DMMA)
      - ``"dmma_geq"`` / ``"geq"``: Stage-2 Frozen GEQ head on +DMMA
      - ``"baseline_geq"``: Stage-2 Frozen GEQ head on Baseline
      - ``"joint_ft"``: Joint fine-tuning UniGMR checkpoint
      - ``"abc-{mask}"``: 2^3 DMMA component ablation (``mask`` in ``none,A,B,C,AB,AC,BC,ABC``)
      - ``"mlp_adapter"``, ``"rtr_noloss"``, ``"dmma_noloss"``, ``"baseline_native_lbind"``:
            Table 2(b) / S2 capacity & L_bind controls
      - ``"sa_qd"``: Table S3(a) ``-SA+QD`` checkpoint
      - ``"amr_pretrain_baseline"``, ``"amr_pretrain_dmma"``, ``"amr_pretrain_abc-{mask}"``,
        ``"amr_pretrain_sa_qd"``: AMR Stage-1 pretrain teachers
      - ``"qvm2_stage1_baseline"``, ``"qvm2_stage1_dmma"``,
        ``"qvm2_stage2_baseline"``, ``"qvm2_stage2_dmma"``: QV-M²-GMR checkpoints
      - ``"flashvtg_baseline"``, ``"flashvtg_geq"``: FlashVTG-GMR checkpoints
    """
    m = method.strip().lower().replace("-", "_")

    if m == "flashvtg_baseline":
        return resolve_asset("checkpoints/flashvtg/baseline.ckpt", must_exist=must_exist)
    if m == "flashvtg_geq":
        return resolve_asset("checkpoints/flashvtg/best_auroc.pt", must_exist=must_exist)

    if m.startswith("qvm2_"):
        parts = m.split("_")
        if len(parts) != 3 or parts[1] not in ("stage1", "stage2") or parts[2] not in ("baseline", "dmma"):
            raise ValueError(f"Invalid QV-M² checkpoint method: {method!r}")
        return resolve_asset(f"checkpoints/qvm2/{parts[1]}/{backbone}/{parts[2]}/best.pt", must_exist=must_exist)

    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r}; expected one of {BACKBONES}")

    # AMR two-stage canonical mapping
    if backbone == "amr":
        if m in ("baseline", "baseline_original"):
            rel = "checkpoints/amr_stage2/baseline/best.pt"
        elif m in ("dmma", "dmma_main"):
            rel = "checkpoints/amr_stage2/dmma/best.pt"
        elif m in ("dmma_geq", "geq"):
            rel = "checkpoints/amr_stage2/geq/best_auroc.pt"
        elif m == "baseline_geq":
            rel = "checkpoints/amr_stage2/base_geq/best_auroc.pt"
        elif m == "joint_ft":
            rel = "checkpoints/amr_stage2/joint_ft/best.pt"
        elif m == "sa_qd":
            rel = "checkpoints/amr_stage2/sa_qd/best.pt"
        elif m == "amr_pretrain_baseline":
            rel = "checkpoints/amr/baseline/best.pt"
        elif m == "amr_pretrain_dmma":
            rel = "checkpoints/amr/dmma/best.pt"
        elif m == "amr_pretrain_sa_qd":
            rel = "checkpoints/amr_stage2/sa_qd_stage1/best.pt"
        elif m.startswith("amr_pretrain_abc_"):
            mask = method.split("-")[-1] if "-" in method else method.split("_")[-1]
            mask = mask.upper() if mask.lower() != "none" else "none"
            rel = f"checkpoints/amr_stage2/abc_{mask}_stage1/best.pt"
        elif m.startswith("abc_"):
            mask = method[4:]
            mask_norm = "none" if mask.lower() == "none" else mask.upper()
            if mask_norm == "none":
                rel = "checkpoints/amr_stage2/baseline/best.pt"
            elif mask_norm == "ABC":
                rel = "checkpoints/amr_stage2/dmma/best.pt"
            else:
                rel = f"checkpoints/amr_stage2/abc_{mask_norm}/best.pt"
        else:
            raise ValueError(f"Unsupported checkpoint method {method!r} for backbone 'amr'")
        return resolve_asset(rel, must_exist=must_exist)

    # 8 standard DETR backbones
    if m in ("baseline", "baseline_original"):
        rel = f"checkpoints/baseline_original/{backbone}/{_BASELINE_ORIGINAL_FILES[backbone]}"
    elif m in ("dmma", "dmma_main"):
        rel = f"checkpoints/dmma_main/{backbone}/best.pt"
    elif m in ("dmma_geq", "geq"):
        rel = f"checkpoints/dmma_geq_auroc/{backbone}/best_head.pt"
    elif m == "baseline_geq":
        rel = f"checkpoints/baseline_geq_auroc/{backbone}/best_head.pt"
    elif m == "joint_ft":
        rel = f"checkpoints/dmma_joint_ft/{backbone}/best.pt"
    elif m == "sa_qd":
        rel = f"checkpoints/ablation_sa_qd/{backbone}/best.pt"
    elif m in ("mlp_adapter", "rtr_noloss", "dmma_noloss", "baseline_native_lbind"):
        rel = f"checkpoints/ablation_capacity_lbind/{m}/{backbone}/best.pt"
    elif m.startswith("abc_"):
        mask = method[4:]
        mask_norm = "none" if mask.lower() == "none" else mask.upper()
        if mask_norm == "ABC" and backbone != "sim_detr":
            rel = f"checkpoints/dmma_main/{backbone}/best.pt"
        else:
            rel = f"checkpoints/dmma_abc/{mask_norm}/{backbone}/best.pt"
    else:
        raise ValueError(f"Unsupported checkpoint method {method!r} for backbone {backbone!r}")
    return resolve_asset(rel, must_exist=must_exist)


def ensure_output_dir(requested: str | Path | None, default_name: str) -> Path:
    """Validate and create a run output directory (defaulting inside ``runs/``)."""
    path = (Path(requested) if requested is not None else (RUNS_DIR / default_name)).resolve()
    if path == REPO_ROOT or REPO_ROOT.is_relative_to(path):
        raise ValueError(f"Refusing to write outputs to repository root or parent: {path}")
    if path.is_relative_to(REPO_ROOT) and not path.is_relative_to(RUNS_DIR):
        raise ValueError(f"Outputs inside the repository must be placed under runs/: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path
