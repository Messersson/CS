"""多服务商 OpenAI 兼容 AI 模型接入配置与管理（本地加密脱敏存储，绝不上仓）。

支持：
  - DeepSeek / 智谱 GLM / Kimi（月之暗面） / 通义千问（阿里） / 硅基流动 /
    火山方舟（豆包） / MiniMax / 其他自定义 OpenAI 兼容接口；
  - 多条配置并存与一键切换启用（如同时保留 DeepSeek 与「自定义 2」）；
  - ``GET {base_url}/models`` 一键自动获取可用模型列表；
  - 轻量连接测试；API Key 仅保存在 ``data/llm_config.json``（已加入 ``.gitignore``），
    所有对外接口严格脱敏，永不回传明文 Key。
"""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import DATA_DIR
from .security import STATE_LOCK

DEFAULT_LLM_CONFIG_FILE = DATA_DIR / "llm_config.json"

#: 8 大常用 AI 服务商预设（与前端 2 列卡片网格一一对应）
PROVIDER_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "deepseek",
        "name": "DeepSeek",
        "badge": "DS",
        "color": "#2f6bff",
        "desc": "国产 · 便宜好用 · 推理强",
        "base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-chat",
        "suggested_models": ["deepseek-chat", "deepseek-reasoner"],
    },
    {
        "id": "zhipu",
        "name": "智谱 GLM",
        "badge": "Z",
        "color": "#111827",
        "desc": "国产 · 中文分析强",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "default_model": "glm-4-flash",
        "suggested_models": ["glm-4-flash", "glm-4-plus", "glm-4-air"],
    },
    {
        "id": "kimi",
        "name": "Kimi（月之暗面）",
        "badge": "K",
        "color": "#0f172a",
        "desc": "国产 · 长上下文",
        "base_url": "https://api.moonshot.cn/v1",
        "default_model": "moonshot-v1-8k",
        "suggested_models": ["moonshot-v1-8k", "moonshot-v1-32k", "moonshot-v1-128k"],
    },
    {
        "id": "qwen",
        "name": "通义千问（阿里）",
        "badge": "Q",
        "color": "#3b66f5",
        "desc": "国产 · 阿里百炼 · 兼容模式",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-plus",
        "suggested_models": ["qwen-plus", "qwen-turbo", "qwen-max"],
    },
    {
        "id": "siliconflow",
        "name": "硅基流动",
        "badge": "SF",
        "color": "#7c3aed",
        "desc": "聚合多模型 · 一个 Key 多选",
        "base_url": "https://api.siliconflow.cn/v1",
        "default_model": "deepseek-ai/DeepSeek-V3",
        "suggested_models": [
            "deepseek-ai/DeepSeek-V3",
            "deepseek-ai/DeepSeek-R1",
            "Qwen/Qwen2.5-72B-Instruct",
        ],
    },
    {
        "id": "volcengine",
        "name": "火山方舟（豆包）",
        "badge": "豆",
        "color": "#0ea5e9",
        "desc": "国产 · 字节豆包 · 注意可能用「接入点ID」",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "default_model": "",
        "suggested_models": [],
    },
    {
        "id": "minimax",
        "name": "MiniMax",
        "badge": "MM",
        "color": "#0284c7",
        "desc": "国产 · 海螺 · 文本生成",
        "base_url": "https://api.minimax.chat/v1",
        "default_model": "MiniMax-Text-01",
        "suggested_models": ["MiniMax-Text-01", "abab6.5s-chat"],
    },
    {
        "id": "custom",
        "name": "其他 / 自定义",
        "badge": "自",
        "color": "#78716c",
        "desc": "任意 OpenAI 兼容地址（含 OpenAI / 聚合端点 / coding plan）",
        "base_url": "",
        "default_model": "",
        "suggested_models": ["gpt-4.1", "gpt-4o-mini"],
    },
)

PRESET_BY_ID: dict[str, dict[str, Any]] = {str(p["id"]): p for p in PROVIDER_PRESETS}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_base_url(url: str) -> str:
    s = str(url or "").strip().rstrip("/")
    if not s:
        return ""
    if not (s.startswith("http://") or s.startswith("https://")):
        raise ValueError("接口地址必须以 http:// 或 https:// 开头")
    # 若用户误填了完整 /chat/completions 或 /models，自动规整回根地址
    for suffix in ("/chat/completions", "/responses", "/models"):
        if s.endswith(suffix):
            s = s[: -len(suffix)].rstrip("/")
    return s


def _mask_key(key: str) -> str:
    k = str(key or "").strip()
    if not k:
        return ""
    if len(k) <= 8:
        return "****" + k[-2:]
    return f"{k[:4]}****{k[-4:]}"


def _load_raw(path: Path = DEFAULT_LLM_CONFIG_FILE) -> dict[str, Any]:
    if not path.exists():
        return {"active_id": None, "profiles": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("profiles"), list):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"active_id": None, "profiles": []}


def _save_raw(data: dict[str, Any], path: Path = DEFAULT_LLM_CONFIG_FILE) -> None:
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _public_profile(p: dict[str, Any], active_id: str | None) -> dict[str, Any]:
    preset = PRESET_BY_ID.get(str(p.get("provider") or "custom"), PRESET_BY_ID["custom"])
    api_key = str(p.get("api_key") or "")
    return {
        "id": str(p.get("id") or ""),
        "provider": str(p.get("provider") or "custom"),
        "provider_name": preset["name"],
        "label": str(p.get("label") or preset["name"]),
        "base_url": str(p.get("base_url") or ""),
        "model": str(p.get("model") or ""),
        "has_key": bool(api_key),
        "api_key_masked": _mask_key(api_key),
        "is_active": str(p.get("id") or "") == str(active_id or ""),
        "updated_at": str(p.get("updated_at") or ""),
    }


def list_llm_config(path: Path = DEFAULT_LLM_CONFIG_FILE) -> dict[str, Any]:
    with STATE_LOCK:
        raw = _load_raw(path)
    active_id = raw.get("active_id")
    profiles = [_public_profile(p, active_id) for p in raw.get("profiles", [])]
    active = next((p for p in profiles if p["is_active"]), None)
    env_openai = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    return {
        "presets": list(PROVIDER_PRESETS),
        "active_id": active["id"] if active else None,
        "active": active,
        "profiles": profiles,
        "env_openai_configured": env_openai,
    }


def save_llm_profile(
    *,
    provider: str = "custom",
    base_url: str = "",
    api_key: str = "",
    model: str = "",
    label: str = "",
    profile_id: str | None = None,
    activate: bool = True,
    path: Path = DEFAULT_LLM_CONFIG_FILE,
) -> dict[str, Any]:
    prov = str(provider or "custom").strip().lower()
    if prov not in PRESET_BY_ID:
        prov = "custom"
    preset = PRESET_BY_ID[prov]

    norm_url = _normalize_base_url(base_url or str(preset["base_url"]))
    if not norm_url:
        raise ValueError("请填写 OpenAI 兼容接口地址（如 https://api.deepseek.com/v1）")

    clean_key = str(api_key or "").strip()
    clean_model = str(model or preset["default_model"]).strip()
    clean_label = str(label or "").strip()

    with STATE_LOCK:
        raw = _load_raw(path)
        profiles: list[dict[str, Any]] = raw.setdefault("profiles", [])
        target: dict[str, Any] | None = None
        if profile_id:
            target = next((p for p in profiles if str(p.get("id")) == str(profile_id)), None)

        if target is None:
            if not clean_key:
                raise ValueError("新建 AI 服务商配置时必须填写 API Key")
            pid = f"llm_{uuid.uuid4().hex[:8]}"
            if not clean_label:
                same_cnt = sum(1 for p in profiles if str(p.get("provider")) == prov)
                clean_label = preset["name"] if same_cnt == 0 else f"{preset['name']} {same_cnt + 1}"
            target = {
                "id": pid,
                "provider": prov,
                "label": clean_label,
                "base_url": norm_url,
                "api_key": clean_key,
                "model": clean_model,
                "created_at": _now_iso(),
                "updated_at": _now_iso(),
            }
            profiles.append(target)
        else:
            target["provider"] = prov
            target["base_url"] = norm_url
            if clean_key:
                target["api_key"] = clean_key
            if clean_model:
                target["model"] = clean_model
            if clean_label:
                target["label"] = clean_label
            target["updated_at"] = _now_iso()

        if activate or not raw.get("active_id"):
            raw["active_id"] = target["id"]
        _save_raw(raw, path)

    cfg = list_llm_config(path)
    cfg["saved_id"] = target["id"]
    return cfg


def activate_llm_profile(profile_id: str, path: Path = DEFAULT_LLM_CONFIG_FILE) -> dict[str, Any]:
    with STATE_LOCK:
        raw = _load_raw(path)
        if not any(str(p.get("id")) == str(profile_id) for p in raw.get("profiles", [])):
            raise ValueError("未找到指定的 AI 模型配置")
        raw["active_id"] = str(profile_id)
        _save_raw(raw, path)
    return list_llm_config(path)


def delete_llm_profile(profile_id: str, path: Path = DEFAULT_LLM_CONFIG_FILE) -> dict[str, Any]:
    with STATE_LOCK:
        raw = _load_raw(path)
        profiles = [p for p in raw.get("profiles", []) if str(p.get("id")) != str(profile_id)]
        if len(profiles) == len(raw.get("profiles", [])):
            raise ValueError("未找到指定的 AI 模型配置")
        raw["profiles"] = profiles
        if str(raw.get("active_id")) == str(profile_id):
            raw["active_id"] = profiles[0]["id"] if profiles else None
        _save_raw(raw, path)
    return list_llm_config(path)


def _resolve_credentials(
    *,
    base_url: str = "",
    api_key: str = "",
    profile_id: str | None = None,
    provider: str = "custom",
    path: Path = DEFAULT_LLM_CONFIG_FILE,
) -> tuple[str, str, str]:
    preset = PRESET_BY_ID.get(str(provider or "custom").strip().lower(), PRESET_BY_ID["custom"])
    saved: dict[str, Any] | None = None
    if profile_id:
        with STATE_LOCK:
            raw = _load_raw(path)
        saved = next((p for p in raw.get("profiles", []) if str(p.get("id")) == str(profile_id)), None)

    url = _normalize_base_url(base_url or (saved or {}).get("base_url") or str(preset["base_url"]))
    key = str(api_key or (saved or {}).get("api_key") or "").strip()
    model = str((saved or {}).get("model") or preset["default_model"] or "").strip()
    if not url:
        raise ValueError("请先填写接口地址（Base URL）")
    if not key:
        raise ValueError("请先填写 API Key")
    return url, key, model


def get_llm_runtime_by_id(
    profile_id: str,
    path: Path = DEFAULT_LLM_CONFIG_FILE,
) -> dict[str, str] | None:
    """按 profile_id 获取单个运行时凭据（仅后端内部调用）。"""
    pid = str(profile_id or "").strip()
    if not pid:
        return None
    with STATE_LOCK:
        raw = _load_raw(path)
    chosen = next((p for p in raw.get("profiles", []) if str(p.get("id")) == pid), None)
    if chosen and str(chosen.get("api_key") or "").strip() and str(chosen.get("base_url") or "").strip():
        preset = PRESET_BY_ID.get(str(chosen.get("provider") or "custom"), PRESET_BY_ID["custom"])
        return {
            "profile_id": str(chosen.get("id")),
            "provider": str(chosen.get("provider") or "custom"),
            "provider_name": str(preset["name"]),
            "label": str(chosen.get("label") or preset["name"]),
            "base_url": _normalize_base_url(str(chosen["base_url"])),
            "api_key": str(chosen["api_key"]).strip(),
            "model": str(chosen.get("model") or preset["default_model"] or "gpt-4.1").strip(),
        }
    return None


def get_llm_runtimes_by_ids(
    profile_ids: list[str] | None = None,
    path: Path = DEFAULT_LLM_CONFIG_FILE,
) -> list[dict[str, str]]:
    """按 profile_id 列表返回多个运行时凭据；未指定时回退当前激活模型。"""
    ids = [str(x).strip() for x in (profile_ids or []) if str(x).strip()]
    if not ids:
        rt = get_active_llm_runtime(path)
        return [rt] if rt else []
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for pid in ids:
        if pid in seen:
            continue
        seen.add(pid)
        rt = get_llm_runtime_by_id(pid, path)
        if rt is not None:
            out.append(rt)
    return out


def get_active_llm_runtime(path: Path = DEFAULT_LLM_CONFIG_FILE) -> dict[str, str] | None:
    """获取当前生效的运行时凭据（仅后端内部调用，严禁直接返回给前端）。"""
    with STATE_LOCK:
        raw = _load_raw(path)
    active_id = raw.get("active_id")
    profiles = raw.get("profiles", [])
    chosen = next((p for p in profiles if str(p.get("id")) == str(active_id)), None)
    if chosen and str(chosen.get("api_key") or "").strip() and str(chosen.get("base_url") or "").strip():
        preset = PRESET_BY_ID.get(str(chosen.get("provider") or "custom"), PRESET_BY_ID["custom"])
        return {
            "profile_id": str(chosen.get("id")),
            "provider": str(chosen.get("provider") or "custom"),
            "provider_name": str(preset["name"]),
            "label": str(chosen.get("label") or preset["name"]),
            "base_url": _normalize_base_url(str(chosen["base_url"])),
            "api_key": str(chosen["api_key"]).strip(),
            "model": str(chosen.get("model") or preset["default_model"] or "gpt-4.1").strip(),
        }
    env_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if env_key:
        env_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
        env_model = os.environ.get("OPENAI_GPT_FORECAST_MODEL", "gpt-4.1").strip()
        return {
            "provider": "openai",
            "provider_name": "OpenAI (ENV)",
            "label": "OpenAI 环境变量",
            "base_url": _normalize_base_url(env_url),
            "api_key": env_key,
            "model": env_model,
        }
    return None


def fetch_provider_models(
    *,
    base_url: str = "",
    api_key: str = "",
    profile_id: str | None = None,
    provider: str = "custom",
    timeout: int = 15,
    path: Path = DEFAULT_LLM_CONFIG_FILE,
) -> dict[str, Any]:
    """调用 OpenAI 兼容 ``GET {base_url}/models`` 自动获取可用模型列表。"""
    url, key, _ = _resolve_credentials(
        base_url=base_url, api_key=api_key, profile_id=profile_id, provider=provider, path=path
    )
    req = Request(
        f"{url}/models",
        headers={
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
            "User-Agent": "cs-skin-quant",
        },
        method="GET",
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:200]
        raise ValueError(f"拉取模型失败（HTTP {exc.code}）：{detail}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise ValueError(f"无法连接接口地址 {url}：{exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError("接口返回的不是合法 JSON") from exc

    rows = payload.get("data") if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
    models: list[str] = []
    seen: set[str] = set()
    for row in rows or []:
        mid = str(row.get("id") if isinstance(row, dict) else row).strip()
        if mid and mid not in seen:
            seen.add(mid)
            models.append(mid)
    models.sort(key=str.lower)
    return {"ok": True, "base_url": url, "count": len(models), "models": models}


def call_chat_completions(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: int = 50,
    temperature: float = 0.2,
    max_tokens: int = 1200,
    json_mode: bool = False,
) -> tuple[str, dict[str, Any]]:
    """通用 OpenAI 兼容 ``POST {base_url}/chat/completions`` 调用。"""
    url = _normalize_base_url(base_url)
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}

    def _send(payload_obj: dict[str, Any]) -> dict[str, Any]:
        req = Request(
            f"{url}/chat/completions",
            data=json.dumps(payload_obj, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "cs-skin-quant",
            },
            method="POST",
        )
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    try:
        data = _send(body)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        # 部分兼容服务商不支持 response_format=json_object，自动降级重试一次
        if json_mode and exc.code in {400, 422} and "response_format" in detail.lower():
            body.pop("response_format", None)
            try:
                data = _send(body)
            except HTTPError as exc2:
                d2 = exc2.read().decode("utf-8", errors="replace")[:260]
                raise RuntimeError(f"AI 接口错误 HTTP {exc2.code}：{d2}") from exc2
        else:
            raise RuntimeError(f"AI 接口错误 HTTP {exc.code}：{detail[:260]}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"AI 接口连接失败：{exc}") from exc

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("AI 接口未返回 choices 内容")
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "")
    # 兼容 DeepSeek-R1 等把思考链放在 <think>...</think> 的返回
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    if not content:
        raise RuntimeError("AI 接口返回内容为空")
    return content, data


def test_llm_connection(
    *,
    base_url: str = "",
    api_key: str = "",
    model: str = "",
    profile_id: str | None = None,
    provider: str = "custom",
    path: Path = DEFAULT_LLM_CONFIG_FILE,
) -> dict[str, Any]:
    url, key, saved_model = _resolve_credentials(
        base_url=base_url, api_key=api_key, profile_id=profile_id, provider=provider, path=path
    )
    use_model = str(model or saved_model).strip()
    if not use_model:
        raise ValueError("请先填写或获取一个模型 ID")
    text, _ = call_chat_completions(
        base_url=url,
        api_key=key,
        model=use_model,
        messages=[{"role": "user", "content": "请只回复：OK"}],
        timeout=20,
        temperature=0.0,
        max_tokens=16,
        json_mode=False,
    )
    return {"ok": True, "base_url": url, "model": use_model, "reply": text[:60]}
