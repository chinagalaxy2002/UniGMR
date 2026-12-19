#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1

PYTHON_BIN="${UNIGMR_PYTHON:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
    if [[ -x "${REPO}/.venv/bin/python" ]]; then
        PYTHON_BIN="${REPO}/.venv/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="python3"
    else
        PYTHON_BIN="python"
    fi
fi

usage() {
    cat <<'EOF'
UniGMR Reproduction Wrapper

Usage:
  ./reproduce.sh <command> [arguments...]

Setup & Verification:
  setup [ASSETS_DIR]          Create symlinks for data/, checkpoints/, recorded/
  verify [args]               Verify checkpoints manifest, splits, and optional parity

Paper Tables:
  table1 [args]               Table 1: 9-BB Soccer-GMR (Standard & Full-Decodable)
  table2 [args]               Table 2(a) 9-BB 2^3 DMMA + Table 2(b)/S2 Capacity & L_bind
  table3 [args]               Table 3(a)/S8 QV-M2-GMR + Table 3(b) FlashVTG-GMR
  supp-diagnostics [args]     Table S3(a)/(b) Slot/Probing Diagnostics + Table S4 GEQ/Fusion/Joint FT
  supp-benchmarks [args]      Table S5 Video MLLMs + Table S6 Latency + Table S7 Query-Style

Figures:
  figures [args]              Generate Fig. 1, Fig. 3, and Fig. S1

Direct CLI Subcommands (unigmr):
  train [args]                Train Stage-1, Stage-2 Frozen GEQ, Joint FT, Ablations, or AMR 2-Stage
  eval [args]                 Evaluate a single backbone/method across splits
  fuse [args]                 Fit val-only non-negative local-global fusion (C=0.01) & CV sweep
  diagnose [args]             Run Stage-1 3-way slot decomposition or DMMA probing diagnostics
  latency [args]              Profile 3-stage single-GPU latency & parameter breakdown
  cli [args]                  Invoke `python -m unigmr.cli` directly

Parallel GPU Examples:
  ./reproduce.sh table1 --devices cuda:0,cuda:1 --jobs-per-device 4 --verify
  ./reproduce.sh supp-diagnostics --devices cuda:0,cuda:1 --jobs-per-device 4 --verify
EOF
}

cmd="${1:-help}"
if [[ $# -gt 0 ]]; then
    shift
fi

case "${cmd}" in
    setup)
        exec bash "${REPO}/scripts/setup_symlinks.sh" "$@"
        ;;
    verify)
        exec "${PYTHON_BIN}" "${REPO}/scripts/verify_checkpoints.py" "$@"
        ;;
    table1)
        exec "${PYTHON_BIN}" "${REPO}/scripts/run_table1_main.py" "$@"
        ;;
    table2)
        exec "${PYTHON_BIN}" "${REPO}/scripts/run_table2_ablations.py" "$@"
        ;;
    table3)
        exec "${PYTHON_BIN}" "${REPO}/scripts/run_table3_transfer.py" "$@"
        ;;
    supp-diagnostics)
        exec "${PYTHON_BIN}" "${REPO}/scripts/run_supp_diagnostics.py" "$@"
        ;;
    supp-benchmarks)
        exec "${PYTHON_BIN}" "${REPO}/scripts/run_supp_benchmarks.py" "$@"
        ;;
    figures)
        exec "${PYTHON_BIN}" "${REPO}/scripts/generate_figures.py" "$@"
        ;;
    train|eval|fuse|table|diagnose|latency|visualize)
        exec "${PYTHON_BIN}" -m unigmr.cli "${cmd}" "$@"
        ;;
    cli)
        exec "${PYTHON_BIN}" -m unigmr.cli "$@"
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        printf 'Unknown command: %s\n\n' "${cmd}" >&2
        usage >&2
        exit 2
        ;;
esac
