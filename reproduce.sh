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
    main-tables) shift; exec "$python_bin" "$repo/repro/main_tables.py" "$@" ;;
    appendix-tables) shift; exec "$python_bin" "$repo/repro/appendix_tables.py" "$@" ;;
    features) shift; exec "$python_bin" "$repo/repro/features.py" "$@" ;;
    verify) shift; exec "$python_bin" "$repo/repro/verify.py" "$@" ;;
    appendix-fusion) shift; exec "$python_bin" "$repo/repro/appendix_fusion.py" "$@" ;;
    flashvtg) shift; exec "$python_bin" "$repo/repro/flashvtg.py" "$@" ;;
    final-tables) shift; exec "$python_bin" "$repo/repro/final_tables.py" "$@" ;;
    threshold-curves) shift; exec "$python_bin" "$repo/repro/threshold_curves.py" "$@" ;;
    latency) shift; exec "$python_bin" "$repo/repro/latency.py" "$@" ;;
    infer) shift; exec "$python_bin" "$repo/repro/inference.py" "$@" ;;
    train) shift; exec "$python_bin" "$repo/repro/training.py" "$@" ;;
    train-official-recipe) shift; exec "$python_bin" "$repo/repro/train_official_recipe.py" "$@" ;;
    train-capacity-ablation) shift; exec "$python_bin" "$repo/repro/train_capacity_lbind_ablation.py" "$@" ;;
    train-sa-qd) shift; exec "$python_bin" "$repo/repro/train_sa_qd_ablation.py" "$@" ;;
    continue-baseline) shift; exec "$python_bin" "$repo/repro/continue_baseline.py" "$@" ;;
    operating-points) shift; exec "$python_bin" "$repo/repro/operating_points.py" "$@" ;;
    fusion) shift; exec "$python_bin" "$repo/repro/fusion.py" "$@" ;;
    qvm2)
        shift
        action="${1:-help}"
        case "$action" in
            prepare) entry=prepare_data.py ;;
            features) entry=features.py ;;
            train) entry=pipeline.py ;;
            stage1) entry=run_stage1.py ;;
            stage2) entry=run_stage2_geq.py ;;
            test) entry=checkpoint_test.py ;;
            table4) entry=eval_table4.py ;;
            summarize) entry=evaluate_and_summarize.py ;;
            rotation-prepare) entry=rotation/prepare.py ;;
            rotation-eval) entry=rotation/evaluate.py ;;
            help|-h|--help)
                printf '%s\n' 'Usage: reproduce.sh qvm2 {prepare|features|train|stage1|stage2|test|table4|summarize|rotation-prepare|rotation-eval} [arguments]'
                exit 0 ;;
            *) printf 'Unknown QV-M²-GMR command: %s\n' "$action" >&2; exit 2 ;;
        esac
        shift
        exec "$python_bin" "$repo/repro/qvm2/$entry" "$@"
        ;;
    mllm) shift; exec "$python_bin" "$repo/repro/mllm.py" "$@" ;;
    help|-h|--help)
        printf '%s\n' 'Usage: reproduce.sh {main-tables|report|verify|features|appendix-fusion|final-tables|threshold-curves|flashvtg|latency|infer|train|continue-baseline|operating-points|fusion|mllm|qvm2} [arguments]'
        ;;
    *) printf 'Unknown command: %s\n' "$1" >&2; exit 2 ;;
esac
