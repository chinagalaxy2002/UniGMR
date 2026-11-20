#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${SOCCERGMR_PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
case "${1:-help}" in
    report) shift; exec "$python_bin" "$repo/repro/report.py" "$@" ;;
    verify) shift; exec "$python_bin" "$repo/repro/verify.py" "$@" ;;
    appendix-fusion) shift; exec "$python_bin" "$repo/repro/appendix_fusion.py" "$@" ;;
    infer) shift; exec "$python_bin" "$repo/repro/inference.py" "$@" ;;
    train) shift; exec "$python_bin" "$repo/repro/training.py" "$@" ;;
    continue-baseline) shift; exec "$python_bin" "$repo/repro/continue_baseline.py" "$@" ;;
    operating-points) shift; exec "$python_bin" "$repo/repro/operating_points.py" "$@" ;;
    fusion) shift; exec "$python_bin" "$repo/repro/fusion.py" "$@" ;;
    mllm) shift; exec "$python_bin" "$repo/repro/mllm.py" "$@" ;;
    help|-h|--help)
        printf '%s\n' 'Usage: reproduce.sh {report|verify|appendix-fusion|infer|train|continue-baseline|operating-points|fusion|mllm} [arguments]'
        ;;
    *) printf 'Unknown command: %s\n' "$1" >&2; exit 2 ;;
esac
