from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import DEFAULT_DATA_FILE, DEFAULT_HORIZON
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
    model = gpt_model or os.environ.get("OPENAI_GPT_FORECAST_MODEL") or DEFAULT_GPT_MODEL
    gpt_analysis = call_openai_forecast(compact_payload, model=model)
    return {
        "item_id": item_id,
        "horizon": quant_payload["horizon"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "quant": compact_payload,
        "gpt_forecast": gpt_analysis,
    }
