# Reference environment

The installer creates an editable UniGMR environment in `.venv/`, targeting
CPython 3.10 on Linux x86_64 and the PyTorch 2.6.0 CUDA 12.4 wheels. The resolved
lock covers training, CUDA inference, plots, FlashVTG and Lighthouse extraction.

```bash
./setup_environment.sh --offline
./reproduce.sh verify --sha256
```

The local delivery carries 78 wheels and a wheel SHA-256 manifest in
`.runtime/wheels/`, a CPython 3.10.20 runtime in `.runtime/python/`, and
FFmpeg 6.1.1 tools in `.runtime/bin/`. It also carries the two feature encoder
checkpoints. A Linux host driver is required for CUDA. Run the installer again after moving the directory to refresh the editable installation paths.

In a source-only checkout, install with `./setup_environment.sh --online`
using Python 3.10. Feature extraction from raw inputs additionally uses FFmpeg,
FFprobe and the encoder checkpoints identified in the feature protocol.

[Resolved lock](requirements-linux-x86_64-cu124.lock) · [PyTorch wheel source](https://docs.pytorch.org/get-started/previous-versions/) · [Python runtime source](https://docs.astral.sh/uv/concepts/python-versions/) · [Feature setup](../docs/features.md)
