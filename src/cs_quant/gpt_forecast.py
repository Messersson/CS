from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from concurrent.futures import ThreadPoolExecutor, as_completed

from .config import DEFAULT_DATA_FILE, DEFAULT_HORIZON
from .costs import sell_fee_only_model
from .llm_providers import (
    call_chat_completions,
    get_active_llm_runtime,
    get_llm_runtimes_by_ids,
)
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


def _align_ai_price_curve(
    raw_curve: Any,
    *,
    last_price: float,
    target_dates: list[str],
    fallback_target: float | None = None,
) -> list[dict[str, Any]]:
    """把 AI 输出的价格数组规整并对齐到未来 H 个交易日，防止缺项或异常极端值炸图。"""
    h = len(target_dates)
    if h <= 0 or last_price <= 0:
        return []
    lo_cap = max(0.01, last_price * 0.65)
    hi_cap = max(lo_cap + 0.01, last_price * 1.35)

    vals: list[float] = []
    if isinstance(raw_curve, list):
        for item in raw_curve:
            raw_p = item.get("price") if isinstance(item, dict) else item
            try:
                v = float(raw_p)
            except (TypeError, ValueError):
                continue
            if v > 0:
                vals.append(max(lo_cap, min(hi_cap, v)))

    if not vals:
        # 兜底：若模型未给数组则用目标价从 last_price 平滑线性插值
        try:
            tgt = float(fallback_target) if fallback_target is not None else last_price
        except (TypeError, ValueError):
            tgt = last_price
        tgt = max(lo_cap, min(hi_cap, tgt if tgt > 0 else last_price))
        vals = [last_price + (tgt - last_price) * ((i + 1) / h) for i in range(h)]
    elif len(vals) < h:
        # 等距重采样或末尾补平至 H 步
        src = vals
        out_v: list[float] = []
        for i in range(h):
            pos = (i / max(h - 1, 1)) * (len(src) - 1) if len(src) > 1 else 0.0
            i0 = int(pos)
            i1 = min(len(src) - 1, i0 + 1)
            frac = pos - i0
            out_v.append(src[i0] + (src[i1] - src[i0]) * frac)
        vals = out_v
    elif len(vals) > h:
        vals = vals[:h]

    return [
        {"step": i + 1, "date": target_dates[i], "price": round(vals[i], 2)}
        for i in range(h)
    ]


def _forecast_dates_from_payload(payload: dict[str, Any], horizon: int) -> list[str]:
    models = payload.get("models") or []
    for m in models:
        fc = m.get("forecast") or []
        if len(fc) >= horizon and all(isinstance(pt, dict) and pt.get("date") for pt in fc[:horizon]):
            return [str(pt["date"])[:10] for pt in fc[:horizon]]
    base_date_str = str(payload.get("as_of_price_date") or "")[:10]
    try:
        base_d = datetime.strptime(base_date_str, "%Y-%m-%d").date()
    except ValueError:
        base_d = datetime.now(timezone.utc).date()
    return [(base_d + timedelta(days=i + 1)).isoformat() for i in range(horizon)]


def call_configured_llm_forecast(
    compact_payload: dict[str, Any],
    *,
    target_dates: list[str] | None = None,
    platform: str = "buff",
    model_override: str | None = None,
    runtime_override: dict[str, str] | None = None,
    timeout: int = 60,
) -> dict[str, Any]:
    """使用用户在界面中配置并启用的任意 OpenAI 兼容服务商生成 AI 预测曲线 + 主力态度 + 购买建议。"""
    rt = runtime_override if runtime_override is not None else get_active_llm_runtime()
    if rt is None:
        raise GPTForecastError(
            "尚未配置 AI 服务商：请先点击「配置 AI 模型」选择 DeepSeek / 智谱 / Kimi / 通义千问 或自定义接口并填写 API Key",
            status=503,
        )
    use_model = str(model_override or rt["model"]).strip()
    last_price = float(compact_payload.get("last_price") or 0.0)
    horizon = int(compact_payload.get("horizon") or 14)
    if not target_dates:
        target_dates = [f"T+{i + 1}" for i in range(horizon)]

    sell_cm = sell_fee_only_model(platform)
    fee_pct = round(sell_cm.fee_rate * 100.0, 2)

    sys_prompt = (
        "你是资深 CS2 饰品量化与威科夫盘口研究员。只能基于输入的真实历史行情、多模型量化预测、"
        "主力资金曲线指标与风控数据做独立研判，严禁编造外部实时价格。"
        f"必须严格遵守市场规则：CS2 买入 0% 手续费、卖出仅扣 {platform.upper()} 平台手续费 {fee_pct}%、买入后强制 T+7 锁定 7 天内禁止卖出。"
        "必须严格只返回一个 JSON 对象（不要任何多余说明），字段如下：\n"
        '{"summary":"一句中文总结结论",'
        '"action":"BUY|HOLD|SELL",'
        '"plan_status":"READY|WATCH|REDUCE|BLOCKED",'
        '"risk_level":"LOW|MEDIUM|HIGH",'
        '"confidence":0.0到1.0的数字,'
        f'"price_curve":[恰好{horizon}个未来每日预测价格数字，如 [1520.5, 1528.0, ...]],'
        '"expected_return":期末相对当前价的毛涨跌幅小数(如0.032表示+3.2%),'
        '"target_price":期末目标价数字,'
        '"entry_low":建议挂单买入价下沿数字,'
        '"entry_high":建议挂单买入价上沿数字,'
        '"take_profit":建议止盈卖出价数字,'
        '"stop_loss":建议止损价格数字,'
        '"position_fraction":建议占总资金仓位比例0.0到0.3,'
        '"trend_analysis":"2到4句大白话分析未来价格走向、节奏与关键支撑/压力位",'
        '"smart_money_attitude":"主力态度标签（例如：低位吸筹 / 洗盘承接 / 拉升试探 / 高位派发 / 中性观望）",'
        '"smart_money_analysis":"2到3句结合CLV、影线、波动收敛、走势节奏分析主力资金在该饰品上的态度",'
        '"buy_advice":"切实可行的中文购买建议（明确说现在该不该买、分几批挂单、拿到多久、必须注意T+7锁定风险）",'
        '"thesis":"综合核心论据",'
        '"key_drivers":["驱动因素1","驱动因素2","驱动因素3"],'
        '"risk_flags":["风险1","风险2"],'
        '"invalidation_conditions":["判断失效条件1"]}。不构成投资建议。'
    )
    user_prompt = (
        f"当前饰品：{compact_payload.get('item_id')}，当前真实价格：¥{last_price:.2f}，预测未来 {horizon} 天。\n"
        "请结合以下真实历史行情与量化指标给出 AI 预测价格曲线、价格走向分析、主力资金态度与切实购买建议（严格只返回 JSON）：\n"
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
            temperature=0.25,
            max_tokens=1600,
            json_mode=True,
        )
    except RuntimeError as exc:
        raise GPTForecastError(str(exc), status=502) from exc

    analysis = _parse_json_object(content)
    curve = _align_ai_price_curve(
        analysis.get("price_curve"),
        last_price=last_price,
        target_dates=target_dates,
        fallback_target=analysis.get("target_price"),
    )
    end_price = float(curve[-1]["price"]) if curve else last_price
    gross_ret = (end_price - last_price) / last_price if last_price > 0 else 0.0
    net_ret_sell_only = sell_cm.net_return(gross_ret, horizon)

    analysis["forecast_curve"] = curve
    analysis["target_price"] = round(end_price, 2)
    analysis["expected_return"] = round(gross_ret, 4)
    analysis["net_return_sell_fee_only"] = round(net_ret_sell_only, 4)
    analysis["sell_fee_rate"] = round(sell_cm.fee_rate, 4)
    analysis["platform"] = sell_cm.platform
    analysis.setdefault("action", "HOLD")
    analysis.setdefault("plan_status", "WATCH")
    analysis.setdefault("risk_level", "MEDIUM")
    analysis.setdefault("smart_money_attitude", "中性观望")
    analysis.setdefault("trend_analysis", str(analysis.get("thesis") or analysis.get("summary") or ""))
    analysis.setdefault("smart_money_analysis", "")
    analysis.setdefault("buy_advice", str(analysis.get("summary") or ""))
    analysis.setdefault("key_drivers", [])
    analysis.setdefault("risk_flags", [])
    analysis.setdefault("invalidation_conditions", [])
    analysis["profile_id"] = rt.get("profile_id") or rt["provider"]
    analysis["model"] = use_model
    analysis["provider"] = rt["provider"]
    analysis["provider_name"] = rt["provider_name"]
    analysis["label"] = rt["label"]
    analysis["response_id"] = raw_resp.get("id")
    analysis["generated_at"] = datetime.now(timezone.utc).isoformat()
    return analysis


def _build_consensus_analysis(
    analyses: list[dict[str, Any]],
    *,
    last_price: float,
    horizon: int,
    platform: str,
) -> dict[str, Any]:
    """多模型成功时计算逐日均值共识曲线与多数投票结论。"""
    if len(analyses) == 1:
        return analyses[0]
    n_pts = min(len(a.get("forecast_curve") or []) for a in analyses)
    curve: list[dict[str, Any]] = []
    for i in range(n_pts):
        dt = (analyses[0]["forecast_curve"][i] or {}).get("date")
        avg_p = sum(float(a["forecast_curve"][i]["price"]) for a in analyses) / len(analyses)
        curve.append({"date": dt, "price": round(avg_p, 2)})
    end_price = float(curve[-1]["price"]) if curve else last_price
    gross_ret = (end_price - last_price) / last_price if last_price > 0 else 0.0
    sell_cm = sell_fee_only_model(platform)
    net_ret = sell_cm.net_return(gross_ret, horizon)
    votes: dict[str, int] = {"BUY": 0, "HOLD": 0, "SELL": 0}
    for a in analyses:
        act = str(a.get("action") or "HOLD").upper()
        votes[act] = votes.get(act, 0) + 1
    top_action = max(votes.items(), key=lambda kv: (kv[1], 1 if kv[0] == "HOLD" else 0))[0]
    confs = [float(a["confidence"]) for a in analyses if a.get("confidence") is not None]
    pos_vals = [float(a["position_fraction"]) for a in analyses if a.get("position_fraction") is not None]
    tp_vals = [float(a["take_profit"]) for a in analyses if a.get("take_profit") is not None]
    sl_vals = [float(a["stop_loss"]) for a in analyses if a.get("stop_loss") is not None]
    lo_vals = [float(a["entry_low"]) for a in analyses if a.get("entry_low") is not None]
    hi_vals = [float(a["entry_high"]) for a in analyses if a.get("entry_high") is not None]
    names = "、".join(f"{a.get('label') or a.get('provider_name')}" for a in analyses)
    vote_txt = f"买入 {votes.get('BUY', 0)} / 观望 {votes.get('HOLD', 0)} / 卖出 {votes.get('SELL', 0)}"
    return {
        "profile_id": "__consensus__",
        "provider": "consensus",
        "provider_name": f"{len(analyses)} 模型共识",
        "label": f"{len(analyses)} 模型均值",
        "model": "Consensus",
        "summary": f"{len(analyses)} 个模型投票：{vote_txt}（{names}）",
        "action": top_action,
        "confidence": round(sum(confs) / len(confs), 3) if confs else None,
        "position_fraction": round(sum(pos_vals) / len(pos_vals), 3) if pos_vals else None,
        "entry_low": round(sum(lo_vals) / len(lo_vals), 2) if lo_vals else None,
        "entry_high": round(sum(hi_vals) / len(hi_vals), 2) if hi_vals else None,
        "take_profit": round(sum(tp_vals) / len(tp_vals), 2) if tp_vals else None,
        "stop_loss": round(sum(sl_vals) / len(sl_vals), 2) if sl_vals else None,
        "forecast_curve": curve,
        "target_price": round(end_price, 2),
        "expected_return": round(gross_ret, 4),
        "net_return_sell_fee_only": round(net_ret, 4),
        "sell_fee_rate": round(sell_cm.fee_rate, 4),
        "platform": sell_cm.platform,
        "smart_money_attitude": " · ".join(
            dict.fromkeys(str(a.get("smart_money_attitude") or "中性观望") for a in analyses)
        ),
        "trend_analysis": " / ".join(
            f"[{a.get('label')}] {str(a.get('trend_analysis') or a.get('summary') or '').strip()}"
            for a in analyses
        ),
        "smart_money_analysis": " / ".join(
            f"[{a.get('label')}] {str(a.get('smart_money_analysis') or '').strip()}"
            for a in analyses
            if str(a.get("smart_money_analysis") or "").strip()
        ),
        "buy_advice": f"多模型共识（{vote_txt}）：" + "；".join(
            f"[{a.get('label')}] {a.get('buy_advice') or a.get('summary') or ''}"
            for a in analyses
        ),
        "key_drivers": [f"[{a.get('label')}] {d}" for a in analyses for d in (a.get("key_drivers") or [])[:2]],
        "risk_flags": [f"[{a.get('label')}] {d}" for a in analyses for d in (a.get("risk_flags") or [])[:1]],
        "invalidation_conditions": [],
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def gpt_forecast_item_multi(
    item_id: str,
    data_file: Path | str = DEFAULT_DATA_FILE,
    horizon: int = DEFAULT_HORIZON,
    selected_models: list[str] | None = None,
    use_live: bool = False,
    profile_ids: list[str] | None = None,
    platform: str = "buff",
) -> dict[str, Any]:
    """并发调用多个已配置 AI 大模型生成对比预测曲线与研判（单模型失败不影响其余）。"""
    runtimes = get_llm_runtimes_by_ids(profile_ids)
    if not runtimes:
        raise GPTForecastError(
            "尚未配置 AI 服务商：请先点击「配置 AI 模型」选择 DeepSeek / 智谱 / Kimi / 通义千问 或自定义接口并填写 API Key",
            status=503,
        )
    quant_payload = forecast_item(
        item_id,
        data_file=data_file,
        horizon=horizon,
        selected_models=selected_models,
        use_live=use_live,
    )
    compact_payload = _compact_quant_payload(quant_payload)
    target_dates = _forecast_dates_from_payload(quant_payload, int(quant_payload["horizon"]))
    last_price = float(quant_payload["last_price"])
    hz = int(quant_payload["horizon"])

    def _run_one(idx: int, rt: dict[str, str]) -> tuple[int, dict[str, Any] | None, dict[str, str] | None]:
        try:
            res = call_configured_llm_forecast(
                compact_payload,
                target_dates=target_dates,
                platform=platform,
                runtime_override=rt,
            )
            return idx, res, None
        except Exception as exc:
            return idx, None, {
                "profile_id": str(rt.get("profile_id") or rt["provider"]),
                "label": str(rt.get("label") or rt["provider_name"]),
                "model": str(rt.get("model") or ""),
                "error": str(exc),
            }

    results_by_idx: dict[int, dict[str, Any]] = {}
    failed: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(len(runtimes), 5))) as ex:
        futs = [ex.submit(_run_one, i, rt) for i, rt in enumerate(runtimes)]
        for fut in as_completed(futs):
            idx, res, err = fut.result()
            if res is not None:
                results_by_idx[idx] = res
            elif err is not None:
                failed.append(err)

    analyses = [results_by_idx[i] for i in sorted(results_by_idx)]
    if not analyses:
        err_msg = "；".join(f"{f['label']}({f['model']}): {f['error']}" for f in failed) or "全部 AI 模型调用失败"
        raise GPTForecastError(err_msg, status=502)

    consensus = (
        _build_consensus_analysis(analyses, last_price=last_price, horizon=hz, platform=platform)
        if len(analyses) >= 2
        else None
    )
    return {
        "item_id": item_id,
        "horizon": hz,
        "last_price": last_price,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "quant": compact_payload,
        "gpt_forecast": consensus or analyses[0],
        "gpt_forecasts": analyses,
        "consensus": consensus,
        "failed_models": failed,
    }


def gpt_forecast_item(
    item_id: str,
    data_file: Path | str = DEFAULT_DATA_FILE,
    horizon: int = DEFAULT_HORIZON,
    selected_models: list[str] | None = None,
    use_live: bool = False,
    gpt_model: str | None = None,
    platform: str = "buff",
) -> dict[str, Any]:
    quant_payload = forecast_item(
        item_id,
        data_file=data_file,
        horizon=horizon,
        selected_models=selected_models,
        use_live=use_live,
    )
    compact_payload = _compact_quant_payload(quant_payload)
    target_dates = _forecast_dates_from_payload(quant_payload, int(quant_payload["horizon"]))
    analysis = call_configured_llm_forecast(
        compact_payload,
        target_dates=target_dates,
        platform=platform,
        model_override=gpt_model,
    )
    return {
        "item_id": item_id,
        "horizon": quant_payload["horizon"],
        "last_price": quant_payload["last_price"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "quant": compact_payload,
        "gpt_forecast": analysis,
    }
