"""Validate local checkpoint and feature coverage against the public manifests."""

import argparse
from pathlib import Path

from common import DATA, RESULTS, asset, feature_root, read, read_lines, rows, sha


def check(path, size=None, digest=None):
    if not path.is_file():
        raise FileNotFoundError(path)
    if size is not None and path.stat().st_size != int(size):
        raise ValueError(f"Unexpected size: {path}")
    if digest is not None and sha(path) != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha256", action="store_true", help="Hash the local checkpoint and feature files")
    args = parser.parse_args()
    checkpoints = rows(RESULTS / "checkpoints.csv")
    for row in checkpoints:
        check(asset(row["artifact"]), row["bytes"], row["sha256"] if args.sha256 else None)
    splits = rows(RESULTS / "data_splits.csv")
    for split in splits:
        label = asset(split["label"])
        check(label, digest=split["sha256"])
        labels = read_lines(label)
        if len(labels) != int(split["queries"]) or len({row["qid"] for row in labels}) != len(labels):
            raise ValueError(f"Unexpected query count or duplicate qid: {label}")
        features = feature_root(split["split"])
        for row in labels:
            clip = Path(row["vid"]).stem
            for kind in ("clip", "slowfast"):
                check(features / kind / f"{clip}.npz")
            check(features / "clip_text" / f"qid{row['qid']}.npz")
    if args.sha256:
        release = DATA / "SoccerGMR_release_data_20261113"
        for file, spec in read(release / "MANIFEST.json")["files"].items():
            parts = Path(file).parts
            if parts[0] == "features":
                split = "test_full" if parts[1] == "Full" else "test_standard"
                path = feature_root(split).joinpath(*parts[2:])
            else:
                path = release / file
            check(path, spec["size"], spec["sha256"])
        for row in rows(DATA / "query_style_text_features/manifest.csv"):
            check(asset(row["artifact"]), row["bytes"], row["sha256"])
    print(f"Verified {len(checkpoints)} checkpoints and {len(splits)} data splits (SHA-256: {args.sha256}).")


if __name__ == "__main__":
    main()
