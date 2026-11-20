"""Evaluate the three local video MLLMs from the archived prediction shards."""

import argparse
import subprocess
import sys
from pathlib import Path

from common import ASSETS, RECORDED, ROOT, label, output_dir, read

MODELS = {
    "VideoJev-4B": ("videojev", ""),
    "Video-ORA-4B": ("video_ora", "_ora"),
    "TimeLens2-4B": ("timelens2", "_timelens2"),
}
SCRIPTS = ROOT / "code/video_mllm"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("all", *MODELS), default="all")
    parser.add_argument("--split", choices=("all", "standard", "full"), default="all")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = output_dir(args.output, "video_mllm_replay")
    for model in (MODELS if args.model == "all" else (args.model,)):
        script, suffix = MODELS[model]
        for split in (("standard", "full") if args.split == "all" else (args.split,)):
            folder = output / model / split
            folder.mkdir(parents=True, exist_ok=True)
            tag = "_videojev" if split == "full" and script == "videojev" else suffix
            shards = [RECORDED / "video_mllm" / f"eval_results_{split}{tag}" / f"shard_{index}.jsonl"
                      for index in (0, 1)]
            if not all(shard.is_file() for shard in shards):
                raise RuntimeError(f"Expected two archived prediction shards for {model}/{split}")
            subprocess.run([sys.executable, str(SCRIPTS / "evaluate_benchmark_results.py"),
                            "--shard_files", *map(str, shards), "--ground_truth", str(label(f"test_{split}")),
                            "--output_dir", str(folder), "--score_type", "max", "--model_name", model,
                            "--split_name", split.title()], check=True)
            ref = read(ASSETS / "evidence/external_mllm" / model / split / "evaluation_summary_max.json")
            result = read(folder / "evaluation_summary_max.json")
            if any(result["primary_metrics"].get(key) != value
                   for key, value in ref["primary_metrics"].items() if key != "Gmiou@1_AUC"):
                raise RuntimeError(f"Video MLLM metric mismatch: {model}/{split}")


if __name__ == "__main__":
    main()
