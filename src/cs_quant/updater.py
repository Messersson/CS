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
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from concurrent.futures import ThreadPoolExecutor
from . import __version__
from .config import ROOT_DIR

DEFAULT_REPO_URL = "https://github.com/Messersson/CS"
GITHUB_LATEST_RELEASE_API = "https://api.github.com/repos/Messersson/CS/releases/latest"
GITHUB_TAGS_API = "https://api.github.com/repos/Messersson/CS/tags?per_page=20"
GITHUB_MAIN_COMMIT_API = "https://api.github.com/repos/Messersson/CS/commits/main"


def _host_updater_config() -> tuple[str, str]:
    """读取可选的宿主机轻量更新代理配置（方案二：零 docker.sock 挂载）。"""
    url = os.environ.get("HOST_UPDATE_WEBHOOK_URL", "").strip()
    token = os.environ.get("HOST_UPDATE_WEBHOOK_TOKEN", "").strip()
    if not (url.startswith("http://") or url.startswith("https://")) or len(token) < 16:
        return "", ""
    return url, token


def host_updater_configured() -> bool:
    url, token = _host_updater_config()
    return bool(url and token)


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
        "host_updater_configured": host_updater_configured(),
    }


def _github_get_json(url: str, timeout: int = 8) -> Any | None:
    req = Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"cs-skin-quant/{_read_version_file()}",
        },
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None


def _fetch_latest_release() -> dict[str, Any] | None:
    data = _github_get_json(GITHUB_LATEST_RELEASE_API, timeout=7)
    if isinstance(data, dict) and data.get("tag_name"):
        return {
            "tag_name": str(data["tag_name"]),
            "name": str(data.get("name") or data["tag_name"]),
            "body": str(data.get("body") or "")[:800],
            "html_url": str(data.get("html_url") or DEFAULT_REPO_URL),
            "published_at": str(data.get("published_at") or ""),
        }
    return None


def _fetch_remote_refs_api() -> tuple[bool, str, list[str]]:
    """通过 GitHub REST API 获取远端 main 最新提交与 tags（作为 git ls-remote 超时兜底）。"""
    commit_data = _github_get_json(GITHUB_MAIN_COMMIT_API, timeout=7)
    tags_data = _github_get_json(GITHUB_TAGS_API, timeout=7)
    sha = str(commit_data.get("sha") or "") if isinstance(commit_data, dict) else ""
    tags: list[str] = []
    if isinstance(tags_data, list):
        for row in tags_data:
            if isinstance(row, dict) and str(row.get("name") or "").startswith("v"):
                tags.append(str(row["name"]))
    return bool(sha or tags), sha, tags


def _friendly_net_error(raw: str) -> str:
    s = str(raw or "")
    low = s.lower()
    if "no such file or directory" in low or "not found" in low:
        return "当前环境未安装 git（如 Docker 容器），请在宿主机执行 git pull && docker compose up -d --build"
    if "timed out" in low or "timeout" in low:
        return "GitHub 连接超时（网络抖动，请稍后重试或检查代理）"
    if "reset" in low or "could not connect" in low or "unable to access" in low:
        return "GitHub 直连被重置或暂时不可达（请稍后重试或检查代理）"
    return "网络不可达，请稍后重试"


def _ls_remote_refs() -> tuple[bool, str, list[str], str]:
    rc, out, err = _git(["ls-remote", "origin", "refs/heads/main", "refs/tags/v*"], timeout=10)
    if rc != 0:
        return False, "", [], _friendly_net_error(err)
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

    # 并行请求 Release 与远端引用（无 git 或无 .git 时直接走 GitHub REST API）
    use_git_ls = bool(local["has_git"] and shutil.which("git"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_rel = pool.submit(_fetch_latest_release)
        fut_ls = pool.submit(_ls_remote_refs) if use_git_ls else pool.submit(lambda: (False, "", [], "no_git"))
        release = fut_rel.result()
        ls_ok, remote_main_full, remote_tags, ls_err = fut_ls.result()

    # 若 git ls-remote 临时超时，自动回退 GitHub REST API 查询 main 提交与 tags
    if not ls_ok:
        api_ok, api_sha, api_tags = _fetch_remote_refs_api()
        if api_ok:
            ls_ok = True
            remote_main_full = api_sha
            remote_tags = api_tags
            ls_err = ""

    if release is None and not ls_ok:
        return {
            **local,
            "checked_at": _now_iso(),
            "status": "unreachable",
            "has_update": False,
            "latest_version": cur_ver,
            "remote_commit": "",
            "update_type": "none",
            "message": f"暂时无法连接 GitHub 检查更新：{ls_err or '网络超时或不可达'}",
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
        if not use_git_ls:
            if local.get("host_updater_configured"):
                msg = f"发现新版本 {latest_tag}（当前 v{cur_ver}），可点击「立即更新」（经宿主机安全更新代理自动重建容器）"
            else:
                msg = f"发现新版本 {latest_tag}（当前 v{cur_ver}）— 当前环境为 Docker/无 git 部署，请在宿主机执行：git pull && docker compose up -d --build（或部署宿主机更新代理 deploy/install_host_updater.sh）"
        else:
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


def _trigger_host_updater(url: str, token: str, local: dict[str, Any]) -> dict[str, Any]:
    """向宿主机轻量更新代理发送受 Bearer Token 保护的更新触发请求（绝不回显密钥）。"""
    req = Request(
        url,
        data=b"{}",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "User-Agent": f"cs-skin-quant/{local.get('current_version', __version__)}",
        },
        method="POST",
    )
    try:
        with urlopen(req, timeout=12) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw) if raw.strip() else {}
            ok = 200 <= resp.status < 300 and bool(data.get("ok", True))
            return {
                "ok": ok,
                "updated": ok,
                "mode": "host_webhook",
                "restart_scheduled": ok,
                "message": str(
                    data.get("message")
                    or "已通知宿主机更新代理拉取代码并重建容器，预计 30~90 秒后自动恢复，请稍后刷新页面"
                ),
                **local,
            }
    except HTTPError as exc:
        err_msg = ""
        try:
            body = json.loads(exc.read().decode("utf-8", errors="replace"))
            err_msg = str(body.get("message") or body.get("error") or "")
        except Exception:
            err_msg = ""
        if exc.code in {401, 403}:
            msg = "宿主机更新代理鉴权失败（请核对 .env 中的 HOST_UPDATE_WEBHOOK_TOKEN 与宿主机 .host_updater.env 是否一致）"
        elif exc.code == 409:
            msg = err_msg or "宿主机正在执行更新重建，请稍候再刷新查看"
        elif exc.code == 429:
            msg = err_msg or "更新请求过于频繁，请稍后再试"
        else:
            msg = f"宿主机更新代理返回 HTTP {exc.code}{('：' + err_msg) if err_msg else ''}"
        return {"ok": False, "updated": False, "mode": "host_webhook", "message": msg, **local}
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        safe_err = str(exc).replace(token, "***")[:160]
        return {
            "ok": False,
            "updated": False,
            "mode": "host_webhook",
            "message": f"无法连接宿主机更新代理（请确认 cs-quant-updater 服务已启动且网络可达）：{safe_err}",
            **local,
        }


def apply_update(*, restart: bool = True) -> dict[str, Any]:
    local = get_local_version_info()
    if not local["has_git"] or not shutil.which("git"):
        hook_url, hook_token = _host_updater_config()
        if hook_url and hook_token:
            return _trigger_host_updater(hook_url, hook_token, local)
        return {
            "ok": False,
            "updated": False,
            "message": "当前运行环境不含 .git 或未安装 git（如 Docker 容器），请在宿主机执行：git pull && docker compose up -d --build（或在宿主机运行 sudo bash deploy/install_host_updater.sh 启用网页一键重建）",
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
            "message": f"拉取远端更新失败：{_friendly_net_error(err_f)}",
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
