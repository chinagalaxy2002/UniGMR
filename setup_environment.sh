#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
runtime="$root/.runtime"
wheelhouse="$runtime/wheels"
lock="$root/environment/requirements-linux-x86_64-cu124.lock"

case "${1:-auto}" in
    auto|--offline|--online) mode="${1:-auto}" ;;
    -h|--help)
        printf '%s\n' "Usage: ./setup_environment.sh [--offline|--online]" \
            "Install the pinned Linux x86_64, CPython 3.10, CUDA 12.4 environment in .venv." \
            "By default use .runtime/wheels when its checksum manifest is present."
        exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
esac
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    printf 'The pinned environment requires Linux x86_64.\n' >&2
    exit 1
fi
if [[ "$mode" == auto ]]; then
    mode=--online
    if [[ -f "$wheelhouse/SHA256SUMS" ]]; then mode=--offline; fi
fi
python_bin="${UNIGMR_BOOTSTRAP_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
    for candidate in "$runtime"/python/cpython-3.10.*-linux-x86_64-gnu/bin/python3.10; do
        if [[ -x "$candidate" ]]; then
            python_bin="$candidate"
            break
        fi
    done
fi
if [[ -z "$python_bin" ]]; then python_bin=python3.10; fi
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 10), "Expected Python 3.10"'
if [[ "$mode" == --offline ]]; then
    if [[ ! -f "$wheelhouse/SHA256SUMS" ]]; then
        printf 'Missing offline wheelhouse at %s\n' "$wheelhouse" >&2
        exit 1
    fi
    (cd "$wheelhouse" && sha256sum --quiet --check SHA256SUMS)
    export PIP_NO_INDEX=1
    installer=(--no-index --find-links "$wheelhouse")
else
    installer=(--index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu124)
fi

"$python_bin" -m venv "$root/.venv"
relative_python="${python_bin#"$root/"}"
if [[ "$relative_python" == .runtime/* && -L "$root/.venv/bin/python3.10" ]]; then
    ln -sfn "../../$relative_python" "$root/.venv/bin/python3.10"
fi
venv_python="$root/.venv/bin/python"
"$venv_python" -m pip --disable-pip-version-check install "${installer[@]}" --requirement "$lock"
"$venv_python" -m pip --disable-pip-version-check install --no-index --no-build-isolation --no-deps --editable "$root"
"$venv_python" -m pip check
"$venv_python" - <<'PY'
import sys
import torch
import torchvision
import nncore
import ffmpeg
print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | torchvision {torchvision.__version__} | nncore {nncore.__version__}")
print(f"CUDA runtime {torch.version.cuda} | GPU available: {torch.cuda.is_available()}")
PY
