"""语义化版本发布辅助脚本（SemVer Release Helper）。

用法：
    python scripts/release.py patch --dry-run
    python scripts/release.py minor -m "feat: add C5GAME read-only sync"
    python scripts/release.py major
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION_FILE = ROOT / "VERSION"
PYPROJECT_FILE = ROOT / "pyproject.toml"


def _parse_version(text: str) -> tuple[int, int, int]:
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", text.strip())
    if not m:
        raise ValueError(f"Invalid SemVer version: {text!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _bump(ver: tuple[int, int, int], part: str) -> str:
    major, minor, patch = ver
    if part == "major":
        return f"{major + 1}.0.0"
    if part == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=check)


def main() -> int:
    parser = argparse.ArgumentParser(description="Bump SemVer version and create annotated Git tag.")
    parser.add_argument("part", choices=("patch", "minor", "major"))
    parser.add_argument("-m", "--message", default="", help="Tag/commit message summary")
    parser.add_argument("--dry-run", action="store_true", help="Print planned changes without writing or tagging")
    parser.add_argument("--push", action="store_true", help="Also push main branch and tag to origin")
    args = parser.parse_args()

    cur_raw = VERSION_FILE.read_text(encoding="utf-8").strip()
    cur = _parse_version(cur_raw)
    nxt = _bump(cur, args.part)
    tag = f"v{nxt}"
    msg = args.message.strip() or f"release: {tag}"

    print(f"Current version: {cur_raw}  ->  Next version: {nxt} (tag: {tag})")
    if args.dry_run:
        print("[dry-run] No files modified and no Git commit/tag created.")
        return 0

    VERSION_FILE.write_text(f"{nxt}\n", encoding="utf-8")
    pyproj = PYPROJECT_FILE.read_text(encoding="utf-8")
    new_pyproj = re.sub(
        r'^version\s*=\s*"[^"]+"',
        f'version = "{nxt}"',
        pyproj,
        count=1,
        flags=re.MULTILINE,
    )
    PYPROJECT_FILE.write_text(new_pyproj, encoding="utf-8")

    _run(["git", "add", "VERSION", "pyproject.toml", "CHANGELOG.md"])
    _run(["git", "commit", "-m", f"chore(release): {tag} - {msg}"])
    _run(["git", "tag", "-a", tag, "-m", msg])
    print(f"Created commit and annotated tag {tag}.")

    if args.push:
        _run(["git", "push", "origin", "main", "--tags"])
        print("Pushed main and tags to origin.")
    else:
        print(f"Tip: run 'git push origin main && git push origin {tag}' when ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
