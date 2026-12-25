"""应用内版本查询、GitHub 更新检测与安全一键更新服务。

支持：
  - 读取当前 `VERSION` 与本地 Git 提交信息；
  - 检测 GitHub 仓库（`https://github.com/Messersson/CS`）最新 Release Tag 与 `main` 分支提交；
  - 在工作区干净且具备 `.git` 时执行安全的 `git pull --ff-only origin main` 并在返回响应后平滑重启。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from . import __version__
from .config import ROOT_DIR

DEFAULT_REPO_URL = "https://github.com/Messersson/CS"
GITHUB_LATEST_RELEASE_API = "https://api.github.com/repos/Messersson/CS/releases/latest"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_semver(text: str | None) -> tuple[int, int, int] | None:
    if not text:
        return None
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", str(text).strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _read_version_file() -> str:
    ver_file = ROOT_DIR / "VERSION"
    if ver_file.exists():
        t = ver_file.read_text(encoding="utf-8").strip()
        if t:
            return t
    return __version__


def _git(args: list[str], timeout: int = 12) -> tuple[int, str, str]:
    try:
        cp = subprocess.run(
            ["git", *args],
            cwd=ROOT_DIR,
            text=True,
            capture_output=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        return cp.returncode, (cp.stdout or "").strip(), (cp.stderr or "").strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, "", str(exc)


def get_local_version_info() -> dict[str, Any]:
    has_git = (ROOT_DIR / ".git").exists()
    commit = ""
    commit_full = ""
    branch = ""
    dirty = False
    repo_url = DEFAULT_REPO_URL
    if has_git:
        rc, out, _ = _git(["rev-parse", "--short", "HEAD"])
        if rc == 0:
            commit = out
        rc, out, _ = _git(["rev-parse", "HEAD"])
        if rc == 0:
            commit_full = out
        rc, out, _ = _git(["rev-parse", "--abbrev-ref", "HEAD"])
        if rc == 0:
            branch = out
        rc, out, _ = _git(["status", "--porcelain"])
        if rc == 0:
            dirty = bool(out.strip())
        rc, out, _ = _git(["remote", "get-url", "origin"])
        if rc == 0 and out:
            repo_url = out[:-4] if out.endswith(".git") else out
    return {
        "current_version": _read_version_file(),
        "local_commit": commit,
        "local_commit_full": commit_full,
        "branch": branch or "main",
        "has_git": has_git,
        "dirty": dirty,
        "repo_url": repo_url,
    }


def _fetch_latest_release() -> dict[str, Any] | None:
    req = Request(
        GITHUB_LATEST_RELEASE_API,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"cs-skin-quant/{_read_version_file()}",
        },
    )
    try:
        with urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        if isinstance(data, dict) and data.get("tag_name"):
            return {
                "tag_name": str(data["tag_name"]),
                "name": str(data.get("name") or data["tag_name"]),
                "body": str(data.get("body") or "")[:800],
                "html_url": str(data.get("html_url") or DEFAULT_REPO_URL),
                "published_at": str(data.get("published_at") or ""),
            }
    except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None
    return None


def _ls_remote_refs() -> tuple[bool, str, list[str], str]:
    rc, out, err = _git(["ls-remote", "origin", "refs/heads/main", "refs/tags/v*"], timeout=12)
    if rc != 0:
        return False, "", [], err or "无法连接远端仓库"
    remote_main = ""
    tags: list[str] = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        sha, ref = parts[0], parts[1]
        if ref == "refs/heads/main":
            remote_main = sha
        elif ref.startswith("refs/tags/v") and not ref.endswith("^{}"):
            tags.append(ref.removeprefix("refs/tags/"))
    return True, remote_main, tags, ""


def check_for_updates() -> dict[str, Any]:
    local = get_local_version_info()
    cur_ver = local["current_version"]
    cur_sem = _parse_semver(cur_ver) or (0, 0, 0)
    local_full = local["local_commit_full"]

    release = _fetch_latest_release()
    ls_ok, remote_main_full, remote_tags, ls_err = _ls_remote_refs()

    if release is None and not ls_ok:
        return {
            **local,
            "checked_at": _now_iso(),
            "status": "unreachable",
            "has_update": False,
            "latest_version": cur_ver,
            "remote_commit": "",
            "update_type": "none",
            "message": f"暂时无法连接 GitHub 检查更新（{ls_err or '网络超时或不可达'}）",
        }

    # 计算最新远端版本号（优先 Release，其次 Tag）
    latest_tag = release["tag_name"] if release else ""
    best_sem = cur_sem
    for t in [latest_tag, *remote_tags]:
        sv = _parse_semver(t)
        if sv and sv > best_sem:
            best_sem = sv
            latest_tag = t
    latest_ver = f"{best_sem[0]}.{best_sem[1]}.{best_sem[2]}" if best_sem > cur_sem else (latest_tag.lstrip("v") if latest_tag else cur_ver)

    has_release_update = best_sem > cur_sem
    remote_short = remote_main_full[:7] if remote_main_full else ""
    # 只有当远端确实存在本地没有的提交时才提示可更新（避免本地领先远端时误报！）
    has_commit_update = False
    ahead_of_remote = False
    if ls_ok and remote_main_full and local_full:
        if remote_main_full == local_full:
            has_commit_update = False
        else:
            # 判断远端提交是否已经是本地祖先（即本地领先远端）
            rc_anc, _, _ = _git(["merge-base", "--is-ancestor", remote_main_full, local_full])
            if rc_anc == 0:
                ahead_of_remote = True
            else:
                has_commit_update = True

    has_update = bool(has_release_update or has_commit_update)
    if has_release_update:
        utype = "release"
        msg = f"发现新版本 {latest_tag}（当前 v{cur_ver}），可点击「立即更新」"
    elif has_commit_update:
        utype = "commit"
        msg = f"发现远端新提交 {remote_short}（当前 {local['local_commit']}），可点击「立即更新」"
    elif ahead_of_remote:
        utype = "ahead"
        msg = f"当前已是最新版 v{cur_ver}（本地提交 {local['local_commit']} 领先远端，待推送）"
    else:
        utype = "none"
        msg = f"当前已是最新版本 v{cur_ver}"
    if has_update and local.get("dirty"):
        msg += "（注意：本地有未提交修改，更新前请先提交或暂存）"

    return {
        **local,
        "checked_at": _now_iso(),
        "status": "update_available" if has_update else "up_to_date",
        "has_update": has_update,
        "ahead_of_remote": ahead_of_remote,
        "latest_version": latest_ver.lstrip("v"),
        "latest_tag": latest_tag,
        "remote_commit": remote_short,
        "update_type": utype,
        "release_notes": (release or {}).get("body", ""),
        "release_url": (release or {}).get("html_url", local["repo_url"]),
        "message": msg,
    }


def _schedule_process_restart(delay_sec: float = 1.2) -> None:
    def _do_restart() -> None:
        time.sleep(delay_sec)
        try:
            if os.name == "nt":
                subprocess.Popen(
                    [sys.executable, *sys.argv],
                    cwd=str(ROOT_DIR),
                    close_fds=True,
                )
                os._exit(0)
            os.execv(sys.executable, [sys.executable, *sys.argv])
        except OSError:
            os._exit(0)

    threading.Thread(target=_do_restart, name="cs-quant-self-restart", daemon=True).start()


def apply_update(*, restart: bool = True) -> dict[str, Any]:
    local = get_local_version_info()
    if not local["has_git"]:
        return {
            "ok": False,
            "updated": False,
            "message": "当前运行环境不含 .git 目录（如 Docker 容器），请在宿主机执行：bash deploy/update.sh",
            **local,
        }
    if local["dirty"]:
        return {
            "ok": False,
            "updated": False,
            "message": "检测到本地有未提交的修改，为防止覆盖代码已中止自动更新，请先提交或暂存修改。",
            **local,
        }

    rc_f, _, err_f = _git(["fetch", "origin", "main", "--tags"], timeout=30)
    if rc_f != 0:
        return {
            "ok": False,
            "updated": False,
            "message": f"拉取远端更新失败：{err_f or '无法连接 GitHub'}",
            **local,
        }

    prev_commit = local["local_commit"]
    prev_ver = local["current_version"]
    rc_p, out_p, err_p = _git(["pull", "--ff-only", "origin", "main"], timeout=30)
    if rc_p != 0:
        return {
            "ok": False,
            "updated": False,
            "message": f"无法快进更新（可能存在分叉提交）：{err_p or out_p}",
            **local,
        }

    after = get_local_version_info()
    changed = (after["local_commit"] != prev_commit) or (after["current_version"] != prev_ver)
    if changed and restart:
        _schedule_process_restart(1.2)
    return {
        "ok": True,
        "updated": changed,
        "previous_version": prev_ver,
        "previous_commit": prev_commit,
        "restart_scheduled": bool(changed and restart),
        "message": (
            f"已更新至 v{after['current_version']} ({after['local_commit']})，正在平滑重启服务..."
            if changed
            else f"当前已是最新版本 v{after['current_version']} ({after['local_commit']})"
        ),
        **after,
    }
