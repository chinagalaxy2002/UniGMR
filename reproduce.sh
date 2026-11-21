#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${SOCCERGMR_PYTHON:-$repo/.venv/bin/python}"
if [[ -z "${SOCCERGMR_PYTHON:-}" && ! -x "$python_bin" ]]; then
    python_bin=python3
fi
if [[ -d "$repo/.runtime/bin" ]]; then
    export PATH="$repo/.runtime/bin:$PATH"
fi
export PYTHONDONTWRITEBYTECODE=1
case "${1:-help}" in
    report) shift; exec "$python_bin" "$repo/repro/report.py" "$@" ;;
    features) shift; exec "$python_bin" "$repo/repro/features.py" "$@" ;;
    verify) shift; exec "$python_bin" "$repo/repro/verify.py" "$@" ;;
    appendix-fusion) shift; exec "$python_bin" "$repo/repro/appendix_fusion.py" "$@" ;;
    flashvtg) shift; exec "$python_bin" "$repo/repro/flashvtg.py" "$@" ;;
    final-tables) shift; exec "$python_bin" "$repo/repro/final_tables.py" "$@" ;;
    threshold-curves) shift; exec "$python_bin" "$repo/repro/threshold_curves.py" "$@" ;;
    latency) shift; exec "$python_bin" "$repo/repro/latency.py" "$@" ;;
    infer) shift; exec "$python_bin" "$repo/repro/inference.py" "$@" ;;
    train) shift; exec "$python_bin" "$repo/repro/training.py" "$@" ;;
    continue-baseline) shift; exec "$python_bin" "$repo/repro/continue_baseline.py" "$@" ;;
    operating-points) shift; exec "$python_bin" "$repo/repro/operating_points.py" "$@" ;;
    fusion) shift; exec "$python_bin" "$repo/repro/fusion.py" "$@" ;;
    mllm) shift; exec "$python_bin" "$repo/repro/mllm.py" "$@" ;;
    help|-h|--help)
        printf '%s\n' 'Usage: reproduce.sh {report|verify|features|appendix-fusion|final-tables|threshold-curves|flashvtg|latency|infer|train|continue-baseline|operating-points|fusion|mllm} [arguments]'
        ;;
    *) printf 'Unknown command: %s\n' "$1" >&2; exit 2 ;;
esac
