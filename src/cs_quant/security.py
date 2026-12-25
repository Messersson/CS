"""状态写入并发锁与写接口访问控制。

1. ``locked_state``：模拟账户 / AI 托管账户采用「读-改-写」JSON 文件，
   ThreadingHTTPServer 下手动点击、后台同步、前端轮询可能并发，需要进程内重入锁避免互相覆盖。
2. ``check_write_access``：所有 POST 写接口
   - 浏览器跨站请求（Origin 与 Host 不一致）一律拒绝，防 CSRF；
   - 若设置了环境变量 ``CS_QUANT_API_TOKEN``，必须携带 ``X-API-Token`` 或
     ``Authorization: Bearer <token>``，适用于服务器公网/内网部署。
"""

from __future__ import annotations

import functools
import hmac
import os
import threading
from typing import Any, Callable, Mapping
from urllib.parse import urlparse

STATE_LOCK = threading.RLock()


def locked_state(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        with STATE_LOCK:
            return fn(*args, **kwargs)

    return _wrapper


def api_token() -> str:
    return os.environ.get("CS_QUANT_API_TOKEN", "").strip()


def check_write_access(headers: Mapping[str, str]) -> tuple[bool, int, str]:
    """返回 (是否放行, HTTP 状态码, 拒绝原因)。"""
    origin = (headers.get("Origin") or "").strip()
    host = (headers.get("Host") or "").strip().lower()
    if origin and origin.lower() != "null":
        origin_host = (urlparse(origin).netloc or "").lower()
        if origin_host != host:
            return False, 403, "拒绝跨站写请求（Origin 与 Host 不一致）"

    token = api_token()
    if token:
        supplied = (headers.get("X-API-Token") or "").strip()
        auth = (headers.get("Authorization") or "").strip()
        if not supplied and auth.lower().startswith("bearer "):
            supplied = auth[7:].strip()
        if not supplied or not hmac.compare_digest(supplied, token):
            return False, 401, "需要有效的 API Token（请求头 X-API-Token）"
    return True, 200, ""
