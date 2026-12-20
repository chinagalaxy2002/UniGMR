#!/usr/bin/env bash
# Link external datasets, checkpoints, and archived benchmark records into the
# local UniGMR workspace without copying large binary assets.
#
# Usage:
#   bash scripts/setup_symlinks.sh /path/to/unigmr_assets
#   UNIGMR_ASSETS=/path/to/unigmr_assets bash scripts/setup_symlinks.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ASSETS_ROOT="${1:-${UNIGMR_ASSETS:-}}"
if [[ -z "${ASSETS_ROOT}" ]]; then
    echo "Usage: $0 <assets_root>   (or set UNIGMR_ASSETS)" >&2
    exit 1
fi

if [[ ! -d "${ASSETS_ROOT}" ]]; then
    echo "Error: assets root does not exist: ${ASSETS_ROOT}" >&2
    exit 1
fi

ASSETS_ROOT="$(cd "${ASSETS_ROOT}" && pwd)"

if [[ "${ASSETS_ROOT}" == "${REPO_ROOT}" ]]; then
    echo "Assets root is already the repository root (${REPO_ROOT}); no symlinks needed."
    exit 0
fi

link_if_exists() {
    local src="$1"
    local dst="$2"
    if [[ -e "${src}" ]]; then
        if [[ -e "${dst}" && "${src}" -ef "${dst}" ]]; then
            echo "Already linked/same path: ${dst} -> ${src}"
            return
        fi
        if [[ -d "${dst}" && ! -L "${dst}" ]]; then
            echo "Skipping non-symlink directory: ${dst}" >&2
            return
        fi
        ln -sfn "${src}" "${dst}"
        echo "Linked ${dst} -> ${src}"
    fi
}

# 1. Datasets and archived MLLM / diagnostic records
link_if_exists "${ASSETS_ROOT}/data" "${REPO_ROOT}/data"
link_if_exists "${ASSETS_ROOT}/recorded" "${REPO_ROOT}/recorded"

# 2. Checkpoints directory (local gitignored folder aggregating checkpoint groups)
if [[ -L "${REPO_ROOT}/checkpoints" ]]; then
    rm -f "${REPO_ROOT}/checkpoints"
fi
mkdir -p "${REPO_ROOT}/checkpoints"

CHECKPOINT_GROUPS=(
    "baseline_original"
    "dmma_main"
    "dmma_geq_auroc"
    "baseline_geq_auroc"
    "dmma_joint_ft"
    "dmma_abc"
    "ablation_capacity_lbind"
    "ablation_sa_qd"
    "qvm2"
    "flashvtg"
    "amr"
    "amr_stage2"
)

for group in "${CHECKPOINT_GROUPS[@]}"; do
    if [[ -d "${ASSETS_ROOT}/checkpoints/${group}" ]]; then
        link_if_exists "${ASSETS_ROOT}/checkpoints/${group}" "${REPO_ROOT}/checkpoints/${group}"
    fi
done

# Support layouts where AMR two-stage weights reside under runs/new_backbones/
if [[ ! -e "${REPO_ROOT}/checkpoints/amr" && -d "${ASSETS_ROOT}/runs/new_backbones/amr" ]]; then
    link_if_exists "${ASSETS_ROOT}/runs/new_backbones/amr" "${REPO_ROOT}/checkpoints/amr"
fi
if [[ ! -e "${REPO_ROOT}/checkpoints/amr_stage2" && -d "${ASSETS_ROOT}/runs/new_backbones/amr_stage2" ]]; then
    link_if_exists "${ASSETS_ROOT}/runs/new_backbones/amr_stage2" "${REPO_ROOT}/checkpoints/amr_stage2"
fi

echo "Symlink setup complete for ${REPO_ROOT}."
