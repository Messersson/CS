#!/usr/bin/env python3
"""CS QUANT PRO 宿主机轻量安全更新代理（零 Docker socket 挂载）。

用途：
  当 Web 主服务运行在无 ``.git`` / 无 ``git`` 的 Docker 容器内时，在**宿主机**
  单独运行本极简代理（仅监听 ``127.0.0.1`` 或 Docker 网桥地址 ``172.17.0.1``，
  禁止直接暴露公网）。前端点击「立即更新」后，容器内的 ``updater.py`` 携带独立
  Bearer Token 通知本代理执行 ``deploy/update.sh`` 完成代码拉取与容器重建。

安全边界：
  - 仅支持 ``GET /health`` 与 ``POST /update`` 两个接口；
  - 强制要求 ``HOST_UPDATER_TOKEN``（≥16 字符），使用 ``hmac.compare_digest`` 恒定时间校验；
  - 只执行启动时指定的固定更新脚本（默认 ``<repo>/deploy/update.sh``），不接受请求体命令/参数；
  - 串行锁 + 冷却期防重入并发重建（更新中返回 409，冷却期内返回 429）。
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SCRIPT = ROOT_DIR / "deploy" / "update.sh"
DEFAULT_LOG = ROOT_DIR / "logs" / "host_updater.log"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class UpdaterRunner:
    """串行化执行固定更新脚本并维护健康状态。"""

    def __init__(
        self,
        *,
        token: str,
        script_path: Path = DEFAULT_SCRIPT,
        log_path: Path = DEFAULT_LOG,
        cooldown_sec: float = 60.0,
        command_fn: Callable[[], tuple[int, str]] | None = None,
    ) -> None:
        if len(str(token or "").strip()) < 16:
            raise ValueError("HOST_UPDATER_TOKEN 长度必须至少 16 位")
        self.token = str(token).strip()
        self.script_path = Path(script_path).resolve()
        self.log_path = Path(log_path)
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self._command_fn = command_fn
        self._lock = threading.Lock()
        self._busy = False
        self._last_trigger_mono = 0.0
        self._last_run_at: str | None = None
        self._last_finished_at: str | None = None
        self._last_status: str = "idle"
        self._last_exit_code: int | None = None
        self._last_message: str = ""

    def verify_token(self, headers: Any) -> bool:
        auth = str(headers.get("Authorization") or "").strip()
        candidate = ""
        if auth.lower().startswith("bearer "):
            candidate = auth[7:].strip()
        if not candidate:
            candidate = str(headers.get("X-Updater-Token") or "").strip()
        if not candidate:
            return False
        return hmac.compare_digest(candidate.encode("utf-8"), self.token.encode("utf-8"))

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "service": "cs-quant-host-updater",
                "busy": self._busy,
                "last_status": self._last_status,
                "last_exit_code": self._last_exit_code,
                "last_run_at": self._last_run_at,
                "last_finished_at": self._last_finished_at,
                "last_message": self._last_message,
            }

    def _run_script_default(self) -> tuple[int, str]:
        if not self.script_path.exists():
            return 127, f"更新脚本不存在：{self.script_path}"
        bash = shutil.which("bash") or "bash"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8", errors="replace") as log_fh:
            log_fh.write(f"\n===== [{_now_iso()}] triggered {self.script_path} =====\n")
            log_fh.flush()
            cp = subprocess.run(
                [bash, str(self.script_path)],
                cwd=str(self.script_path.parent.parent if self.script_path.parent.name == "deploy" else self.script_path.parent),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                timeout=900,
                check=False,
            )
        return int(cp.returncode), "更新完成" if cp.returncode == 0 else f"脚本退出码 {cp.returncode}，详见 {self.log_path}"

    def trigger(self) -> tuple[int, dict[str, Any]]:
        now_m = time.monotonic()
        with self._lock:
            if self._busy:
                return 409, {"ok": False, "status": "busy", "message": "宿主机正在执行更新重建，请稍候再试"}
            if self._last_trigger_mono > 0 and (now_m - self._last_trigger_mono) < self.cooldown_sec:
                wait = int(self.cooldown_sec - (now_m - self._last_trigger_mono)) + 1
                return 429, {"ok": False, "status": "cooldown", "message": f"更新请求过于频繁，请在 {wait} 秒后重试"}
            self._busy = True
            self._last_trigger_mono = now_m
            self._last_run_at = _now_iso()
            self._last_status = "running"
            self._last_exit_code = None
            self._last_message = "正在拉取代码并重建容器..."

        def _worker() -> None:
            rc = 1
            msg = ""
            try:
                fn = self._command_fn or self._run_script_default
                rc, msg = fn()
            except Exception as exc:
                rc = 1
                msg = f"执行异常：{str(exc)[:200]}"
            with self._lock:
                self._busy = False
                self._last_finished_at = _now_iso()
                self._last_exit_code = rc
                self._last_status = "ok" if rc == 0 else "failed"
                self._last_message = msg

        threading.Thread(target=_worker, name="host-updater-worker", daemon=True).start()
        return 202, {
            "ok": True,
            "status": "accepted",
            "message": "宿主机已接收更新任务，正在执行拉取与重建（预计 30~90 秒恢复）",
            "triggered_at": self._last_run_at,
        }


def make_handler(runner: UpdaterRunner) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        server_version = "CSQuantHostUpdater/1.0"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] == "/health":
                self._send_json(runner.health(), status=200)
                return
            self._send_json({"ok": False, "error": "Not found"}, status=404)

        def do_POST(self) -> None:
            if self.path.split("?", 1)[0] != "/update":
                self._send_json({"ok": False, "error": "Not found"}, status=404)
                return
            if not runner.verify_token(self.headers):
                self._send_json({"ok": False, "error": "Unauthorized"}, status=401)
                return
            code, payload = runner.trigger()
            self._send_json(payload, status=code)

    return _Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CS QUANT PRO host updater webhook daemon")
    parser.add_argument("--host", default=os.environ.get("HOST_UPDATER_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("HOST_UPDATER_PORT", "8766")))
    parser.add_argument("--script", default=os.environ.get("HOST_UPDATER_SCRIPT", str(DEFAULT_SCRIPT)))
    parser.add_argument("--log", default=os.environ.get("HOST_UPDATER_LOG", str(DEFAULT_LOG)))
    parser.add_argument("--cooldown", type=float, default=float(os.environ.get("HOST_UPDATER_COOLDOWN", "60")))
    parser.add_argument("--print-token", action="store_true", help="生成随机强密钥并退出")
    args = parser.parse_args(argv)

    if args.print_token:
        print(secrets.token_urlsafe(32))
        return 0

    token = os.environ.get("HOST_UPDATER_TOKEN", "").strip()
    if len(token) < 16:
        print("ERROR: 请设置 HOST_UPDATER_TOKEN（至少 16 位随机字符串；可用 --print-token 生成）", file=sys.stderr)
        return 2

    runner = UpdaterRunner(
        token=token,
        script_path=Path(args.script),
        log_path=Path(args.log),
        cooldown_sec=args.cooldown,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runner))
    print(f"CS Quant Host Updater listening on http://{args.host}:{args.port} -> {runner.script_path}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
