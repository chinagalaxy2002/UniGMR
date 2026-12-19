"""Repository hygiene, anonymization, scope cleanliness, and gitignore verification."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess

from unigmr.paths import REPO_ROOT

# Construct forbidden patterns dynamically so this test file itself contains zero literal hits.
VENUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z])" + "ic" + "me" + r"(?:[-_ ]?20\d\d)?(?![A-Za-z])", re.IGNORECASE),
    re.compile("ic" + "me2027", re.IGNORECASE),
    re.compile("multimedia" + r"\s+and\s+" + "expo", re.IGNORECASE),
)

USER_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile("/" + "home/"),
    re.compile("/" + "Users/"),
    re.compile("guoxiang" + "yu", re.IGNORECASE),
)

DROPPED_BACKBONE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsg" + r"_detr\b", re.IGNORECASE),
    re.compile(r"\bla_qd" + r"_detr\b", re.IGNORECASE),
    re.compile(r"\bla_tr" + r"_detr\b", re.IGNORECASE),
    re.compile(r"\bla" + r"_uvcom\b", re.IGNORECASE),
    re.compile(r"\bla" + r"_detr_adapter\b", re.IGNORECASE),
)

LEGACY_CODE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsoccer" + r"gmr\b"),
    re.compile("experiments/" + r"[a-zA-Z0-9_]+_2026" + "1119"),
    re.compile("_2026" + "1119"),
)

CREDENTIAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile("gh" + "p_[A-Za-z0-9]{20,}"),
    re.compile("github_" + "pat_[A-Za-z0-9_]{20,}"),
    re.compile("AI" + "za[0-9A-Za-z_-]{35}"),
    re.compile("BEGIN " + "(RSA |OPENSSH |EC )?PRIVATE KEY"),
)

FORBIDDEN_EXTENSIONS: set[str] = {
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".pkl",
    ".npz",
    ".npy",
    ".jsonl",
    ".mp4",
    ".zip",
}

MAX_TRACKED_FILE_BYTES: int = 5 * 1024 * 1024  # 5 MiB


def _candidate_repo_files() -> list[Path]:
    """Return all git-tracked and untracked-unignored files inside REPO_ROOT."""
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        check=True,
        capture_output=True,
    )
    rel_paths = [p for p in proc.stdout.decode("utf-8").split("\x00") if p]
    return [REPO_ROOT / rel for rel in sorted(set(rel_paths)) if (REPO_ROOT / rel).is_file()]


def _iter_text_files() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for path in _candidate_repo_files():
        rel = str(path.relative_to(REPO_ROOT))
        raw = path.read_bytes()
        if b"\x00" in raw[:8192]:
            continue  # binary file (PNG, gzipped BPE vocab, etc.)
        out.append((rel, raw.decode("utf-8", errors="replace")))
    return out


def _scan_patterns(patterns: tuple[re.Pattern[str], ...]) -> list[str]:
    hits: list[str] = []
    for rel, text in _iter_text_files():
        for lineno, line in enumerate(text.splitlines(), start=1):
            for pat in patterns:
                m = pat.search(line)
                if m:
                    hits.append(f"{rel}:{lineno}: matched {m.group(0)!r}")
    return hits


def test_zero_venue_strings():
    hits = _scan_patterns(VENUE_PATTERNS)
    assert not hits, "Found forbidden venue strings:\n" + "\n".join(hits[:20])


def test_zero_hardcoded_home_or_user_paths():
    hits = _scan_patterns(USER_PATH_PATTERNS)
    assert not hits, "Found hardcoded user/home paths:\n" + "\n".join(hits[:20])


def test_zero_dropped_backbones():
    hits = _scan_patterns(DROPPED_BACKBONE_PATTERNS)
    assert not hits, "Found references to dropped backbones:\n" + "\n".join(hits[:20])


def test_zero_legacy_imports_or_dated_experiments():
    hits = _scan_patterns(LEGACY_CODE_PATTERNS)
    assert not hits, "Found legacy package or dated experiment references:\n" + "\n".join(hits[:20])


def test_zero_credentials_or_secrets():
    hits = _scan_patterns(CREDENTIAL_PATTERNS)
    assert not hits, "Found potential credential/secret strings:\n" + "\n".join(hits[:20])


def test_no_large_binaries_or_ignored_asset_dirs_tracked():
    files = _candidate_repo_files()
    assert files, "Repository file scan returned empty list"

    bad_ext = [
        str(p.relative_to(REPO_ROOT))
        for p in files
        if p.suffix.lower() in FORBIDDEN_EXTENSIONS or p.name.endswith(".tar.gz")
    ]
    assert not bad_ext, f"Found forbidden binary/data artifacts in tracked/unignored files: {bad_ext[:20]}"

    oversized = [
        f"{p.relative_to(REPO_ROOT)} ({p.stat().st_size:,} B)"
        for p in files
        if p.stat().st_size > MAX_TRACKED_FILE_BYTES
    ]
    assert not oversized, f"Found oversized tracked/unignored files (>5 MiB): {oversized}"

    # Ensure large asset dirs are NOT included in tracked/unignored files and ARE gitignored
    for asset_dir in ("data", "checkpoints", "recorded", "runs"):
        leaked = [str(p.relative_to(REPO_ROOT)) for p in files if p.relative_to(REPO_ROOT).parts[0] == asset_dir]
        assert not leaked, f"Asset directory {asset_dir!r} leaked into git file list: {leaked[:10]}"
        res = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "check-ignore", "-q", asset_dir],
            check=False,
        )
        assert res.returncode == 0, f"Directory {asset_dir!r} is NOT gitignored!"


def test_readme_exists_and_is_clean():
    readme = REPO_ROOT / "README.md"
    assert readme.is_file(), "README.md is missing (waiting for docs-results-builder to finalize)"
    text = readme.read_text(encoding="utf-8")
    assert len(text.strip()) > 200
    for pat in (*VENUE_PATTERNS, *USER_PATH_PATTERNS, *DROPPED_BACKBONE_PATTERNS, *LEGACY_CODE_PATTERNS):
        assert not pat.search(text), f"README.md matched forbidden pattern {pat.pattern!r}"
