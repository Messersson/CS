from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import DEFAULT_DATA_FILE, DEFAULT_HORIZON
from .llm_providers import call_chat_completions, get_active_llm_runtime
from .pipeline import forecast_item


OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_GPT_MODEL = "gpt-4.1"


class GPTForecastError(RuntimeError):
    def __init__(self, message: str, status: int = 500) -> None:
        super().__init__(message)
        self.status = status


def _response_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "summary": {"type": "string"},
            "action": {"type": "string", "enum": ["BUY", "HOLD", "SELL"]},
            "plan_status": {
                "type": "string",
                "enum": ["READY", "WATCH", "REDUCE", "BLOCKED"],
            },
            "risk_level": {"type": "string", "enum": ["LOW", "MEDIUM", "HIGH"]},
            "confidence": {"type": "number"},
            "expected_return": {"type": "number"},
            "target_price": {"type": "number"},
            "position_fraction": {"type": "number"},
            "thesis": {"type": "string"},
            "key_drivers": {"type": "array", "items": {"type": "string"}},
            "risk_flags": {"type": "array", "items": {"type": "string"}},
            "invalidation_conditions": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "summary",
            "action",
            "plan_status",
            "risk_level",
            "confidence",
            "expected_return",
            "target_price",
            "position_fraction",
            "thesis",
            "key_drivers",
            "risk_flags",
            "invalidation_conditions",
        ],
    }


def _compact_quant_payload(payload: dict[str, Any]) -> dict[str, Any]:
    best_model = payload["models"][0] if payload.get("models") else {}
    ranked_models = []
    for model in payload.get("models", [])[:6]:
        forecast = model.get("forecast") or []
        ranked_models.append(
            {
                "model_id": model.get("model_id"),
                "name": model.get("name"),
                "target_price": forecast[-1]["price"] if forecast else None,
                "expected_return": model.get("signal", {}).get("expected_return"),
                "trade_plan": model.get("trade_plan"),
                "metrics": model.get("metrics"),
                "layout_phase": model.get("layout", {}).get("phase"),
            }
        )

    history = payload.get("history", [])[-45:]
    return {
        "item_id": payload.get("item_id"),
        "generated_at": payload.get("generated_at"),
        "data_source": payload.get("data_source"),
        "horizon": payload.get("horizon"),
        "last_price": payload.get("last_price"),
        "best_model_id": payload.get("best_model_id"),
        "best_model": {
            "name": best_model.get("name"),
            "signal": best_model.get("signal"),
            "trade_plan": best_model.get("trade_plan"),
            "metrics": best_model.get("metrics"),
        },
        "main_force_layout": payload.get("main_force_layout"),
        "ranked_models": ranked_models,
        "recent_history": [
            {
                "date": row.get("date"),
                "price": row.get("price"),
                "volume": row.get("volume"),
                "supply": row.get("supply"),
                "return_1d": row.get("return_1d"),
                "momentum_7": row.get("momentum_7"),
                "momentum_30": row.get("momentum_30"),
                "volatility_14": row.get("volatility_14"),
                "liquidity_score": row.get("liquidity_score"),
            }
            for row in history
        ],
        "steamdt_snapshot": payload.get("steamdt_snapshot"),
    }


def _extract_output_text(response: dict[str, Any]) -> str:
    if isinstance(response.get("output_text"), str):
        return response["output_text"]
    chunks: list[str] = []
    for item in response.get("output", []):
        if not isinstance(item, dict):
            continue
        for content in item.get("content", []):
            if not isinstance(content, dict):
                continue
            text = content.get("text")
            if isinstance(text, str):
                chunks.append(text)
    if chunks:
        return "\n".join(chunks)
    raise GPTForecastError("OpenAI response did not contain text output")


def call_openai_forecast(
    compact_payload: dict[str, Any],
    *,
    model: str,
    timeout: int = 45,
) -> dict[str, Any]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise GPTForecastError("OPENAI_API_KEY is not configured", status=503)

    body = {
        "model": model,
        "instructions": (
            "你是 CS2 饰品量化研究员。只能基于输入的本地量化结果、历史数据、"
            "盘口指标和风控计划做二次研判，不要编造外部实时价格。输出必须是中文，"
            "且不构成投资建议。"
        ),
        "input": (
            "请对以下 CS2 饰品预测结果进行 GPT 大模型复核，并给出结构化交易研判：\n"
            + json.dumps(compact_payload, ensure_ascii=False)
        ),
        "text": {
            "format": {
                "type": "json_schema",
                "name": "cs_skin_gpt_forecast",
                "strict": True,
                "schema": _response_schema(),
            }
        },
    }
    request = Request(
        OPENAI_RESPONSES_URL,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise GPTForecastError(f"OpenAI API error {exc.code}: {detail}", status=502) from exc
    except URLError as exc:
        raise GPTForecastError(f"OpenAI API request failed: {exc.reason}", status=502) from exc

    response_payload = json.loads(raw)
    output_text = _extract_output_text(response_payload)
    try:
        analysis = json.loads(output_text)
    except json.JSONDecodeError as exc:
        raise GPTForecastError("OpenAI response was not valid JSON", status=502) from exc
    analysis["model"] = model
    analysis["response_id"] = response_payload.get("id")
    analysis["generated_at"] = datetime.now(timezone.utc).isoformat()
    return analysis


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    s = raw_text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise GPTForecastError("AI 返回内容不是合法 JSON 结构，请尝试更换支持 JSON 输出的模型", status=502)


def call_configured_llm_forecast(
    compact_payload: dict[str, Any],
    *,
    model_override: str | None = None,
    timeout: int = 55,
) -> dict[str, Any]:
    """使用用户在界面中配置并启用的任意 OpenAI 兼容服务商执行量化二次复核。"""
    rt = get_active_llm_runtime()
    if rt is None:
        raise GPTForecastError(
            "尚未配置 AI 服务商：请先点击「配置 AI 模型」选择 DeepSeek / 智谱 / Kimi / 通义千问 或自定义接口并填写 API Key",
            status=503,
        )
    use_model = str(model_override or rt["model"]).strip()
    sys_prompt = (
        "你是 CS2 饰品量化研究员。只能基于输入的本地量化结果、历史价格、威科夫曲线指标与风控计划做二次研判，"
        "严禁编造外部实时价格。必须严格只返回一个 JSON 对象（不要多余说明），字段为："
        '{"summary":"一句中文总结","action":"BUY|HOLD|SELL","plan_status":"READY|WATCH|REDUCE|BLOCKED",'
        '"risk_level":"LOW|MEDIUM|HIGH","confidence":0.0到1.0数字,"expected_return":小数,'
        '"target_price":数字,"position_fraction":0.0到0.5数字,"thesis":"详细中文分析理由",'
        '"key_drivers":["驱动因素1","驱动因素2"],"risk_flags":["风险1"],'
        '"invalidation_conditions":["失效条件1"]}。不构成投资建议。'
    )
    user_prompt = (
        "请对以下 CS2 饰品量化预测结果进行二次复核，并严格按要求输出 JSON：\n"
        + json.dumps(compact_payload, ensure_ascii=False)
    )
    try:
        content, raw_resp = call_chat_completions(
            base_url=rt["base_url"],
            api_key=rt["api_key"],
            model=use_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            timeout=timeout,
            temperature=0.2,
            max_tokens=1200,
            json_mode=True,
        )
    except RuntimeError as exc:
        raise GPTForecastError(str(exc), status=502) from exc

    analysis = _parse_json_object(content)
    analysis.setdefault("action", "HOLD")
    analysis.setdefault("plan_status", "WATCH")
    analysis.setdefault("risk_level", "MEDIUM")
    analysis.setdefault("key_drivers", [])
    analysis.setdefault("risk_flags", [])
    analysis.setdefault("invalidation_conditions", [])
    analysis["model"] = use_model
    analysis["provider"] = rt["provider"]
    analysis["provider_name"] = rt["provider_name"]
    analysis["label"] = rt["label"]
    analysis["response_id"] = raw_resp.get("id")
    analysis["generated_at"] = datetime.now(timezone.utc).isoformat()
    return analysis


def gpt_forecast_item(
    item_id: str,
    data_file: Path | str = DEFAULT_DATA_FILE,
    horizon: int = DEFAULT_HORIZON,
    selected_models: list[str] | None = None,
    use_live: bool = False,
    gpt_model: str | None = None,
) -> dict[str, Any]:
    quant_payload = forecast_item(
        item_id,
        data_file=data_file,
        horizon=horizon,
        selected_models=selected_models,
        use_live=use_live,
    )
    compact_payload = _compact_quant_payload(quant_payload)
    analysis = call_configured_llm_forecast(compact_payload, model_override=gpt_model)
    return {
        "item_id": item_id,
        "horizon": quant_payload["horizon"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "quant": compact_payload,
        "gpt_forecast": analysis,
    }
