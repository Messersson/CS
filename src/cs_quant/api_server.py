from __future__ import annotations

import argparse
import gzip
import json
import mimetypes
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from .auto_sync import get_sync_status, start_auto_sync_worker, trigger_sync_async
from .config import DEFAULT_DATA_FILE, DEFAULT_HORIZON, ROOT_DIR, WEB_DIR
from .costs import DEFAULT_COST_MODEL, CostModel, describe_cost_presets, get_cost_preset, sell_fee_only_model
from .ai_committee import (
    get_committee_settings,
    predict_items_committee,
    save_committee_settings,
    summarize_committee_status,
)
from .gpt_forecast import GPTForecastError, gpt_forecast_item, gpt_forecast_item_multi
from .monthly_ai_trainer import (
    apply_monthly_proposal,
    get_monthly_training_status,
    rollback_monthly_proposal,
    run_monthly_ai_training,
)
from .panel_ml import (
    detect_ml_backends,
    get_panel_ranking_latest,
    load_saved_benchmark,
    load_saved_horizon_sweep,
    predict_panel_quantiles_latest,
    run_panel_horizon_sweep,
    run_panel_ml_benchmark,
)
from .llm_providers import (
    activate_llm_profile,
    delete_llm_profile,
    fetch_provider_models,
    list_llm_config,
    save_llm_profile,
    test_llm_connection,
)
from .data import group_by_item, load_market_data
from . import __version__
from .security import api_token, check_write_access
from .updater import apply_update, check_for_updates, get_local_version_info
from .ai_autopilot import (
    build_autopilot_snapshot,
    deposit_to_autopilot,
    item_category,
    item_matches_focus,
    load_autopilot_account,
    mark_autopilot_live,
    reset_autopilot_account,
    run_autopilot_simulation,
    step_autopilot_live,
    update_autopilot_config,
    withdraw_from_autopilot,
)
from .market_boards import evaluate_board_forecasts
from .market_overview import fetch_broad_market_index, get_market_overview
from .platform_compare import (
    analyze_platform_quotes,
    compare_item_platforms,
    fetch_batch_platform_quotes,
    get_cached_platform_quotes,
)
from .arbitrage import build_item_arbitrage, screen_arbitrage
from .real_desk import (
    add_manual_holding,
    build_real_desk_snapshot,
    cancel_ticket,
    clear_c5_api_key,
    clear_pending_tickets,
    clear_webhook_config,
    confirm_ticket_execution,
    delete_holding_manual,
    export_real_fills_csv,
    fetch_c5_balance_readonly,
    generate_real_tickets,
    import_holdings_csv,
    save_c5_api_key,
    save_webhook_config,
    sell_holding_manual,
    send_webhook_alert,
    sync_c5_balance_to_ledger,
    transfer_real_wallet,
    update_platform_balances,
    update_real_strategy,
)
from .training_manifest import build_training_data_inventory

_NAMES_CACHE: tuple[float, dict[str, str]] | None = None
_ITEMS_CACHE: dict[tuple[bool, int], tuple[float, list[dict[str, object]]]] = {}
_NAMES_CACHE_TTL = 120.0
_DIR_SCAN_CACHE: dict[tuple[int, float, str, int, str], tuple[float, dict[str, object]]] = {}
_DIR_SCAN_CACHE_TTL = 120.0
_STATIC_CACHE: dict[str, tuple[int, int, bytes, bytes, str]] = {}
_RESPONSE_CACHE_LOCK = threading.RLock()
from .secret_store import (
    clear_steamdt_api_key,
    get_steamdt_key_status,
    migrate_legacy_steamdt_key,
    save_steamdt_api_key,
)
from .market_report import build_market_flow_report
from .auto_optimizer import (
    backfill_ledger_from_records,
    get_auto_opt_schedule,
    load_model_state,
    load_optimizer_history,
    run_optimization_cycle,
)
from .buy_ranking import build_buy_ranking, build_horizon_comparison, build_real_buy_ranking
from .direction_model import predict_direction_signal
from .forecast_history_30m import (
    get_30m_forecast_history,
    record_30m_forecast_snapshot,
    touch_watched_item,
)
from .forecast_tracker import (
    DEFAULT_RETENTION_DAYS,
    list_comparisons,
    retention_status,
    summarize_tracking,
    sync_two_week_retention,
)
from .paper_trading import (
    account_snapshot,
    load_account,
    mark_to_market,
    place_paper_order,
    reset_account,
)
from .pipeline import _load_grouped_data_cached, available_items, forecast_item, model_catalog
from .portfolio import portfolio_forecast, suggest_weights, suggest_weights_from_records
from .real_data import (
    REAL_CSV_FILE,
    get_chinese_name_map,
    load_real_kline_dataset,
    pull_real_item,
    real_data_status,
    search_full_catalog,
)
from .trade_journal import (
    export_trade_journal_csv,
    export_trade_journal_jsonl,
    load_trade_journal,
    trade_journal_stats,
)
from .risk import full_risk_report
from .steamdt import fetch_snapshot, snapshot_to_json
from .steamdt_openapi import SteamDTOpenAPIError
from .strategy_backtest import run_strategy_backtest
from .vnpy_bridge import build_vnpy_status, run_vnpy_market_report, run_vnpy_replay


def _json_bytes(payload: object) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _q_float(params: dict[str, list[str]], name: str, default: float | None) -> float | None:
    if name not in params or not params.get(name):
        return default
    try:
        return float(params[name][0])
    except (TypeError, ValueError):
        return default


def _q_int(params: dict[str, list[str]], name: str, default: int) -> int:
    value = _q_float(params, name, float(default))
    try:
        return int(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _q_bool(params: dict[str, list[str]], name: str, default: bool = False) -> bool:
    if name not in params or not params.get(name):
        return default
    return str(params[name][0]).strip().lower() in {"1", "true", "yes", "on"}


def _q_list(params: dict[str, list[str]], name: str) -> list[str]:
    raw = unquote(params.get(name, [""])[0] or "").strip()
    if not raw:
        return []
    # 兼容英文逗号与中文逗号
    return [part.strip() for part in raw.replace("，", ",").split(",") if part.strip()]


def _cost_model_from(params: dict[str, list[str]]) -> CostModel:
    """允许前端/调用方通过 platform 预设或显式参数覆盖成本假设。

    默认对齐全站统一口径 ``cost_mode="fee_only"``（买入 0% 费、0% 滑点，卖出仅扣平台交易手续费）；
    如需研究保守吃单模型，可显式传 ``cost_mode=conservative``。
    """
    platform = params.get("platform", [""])[0].strip().lower()
    cost_mode = params.get("cost_mode", ["fee_only"])[0].strip().lower()
    if cost_mode == "conservative":
        base = get_cost_preset(platform) if platform else DEFAULT_COST_MODEL
    else:
        base = sell_fee_only_model(platform or None)

    def _read(name: str, default: float) -> float:
        try:
            return max(0.0, float(params.get(name, [default])[0]))
        except (TypeError, ValueError):
            return default

    def _read_int(name: str, default: int) -> int:
        try:
            return max(0, int(params.get(name, [default])[0]))
        except (TypeError, ValueError):
            return default

    return CostModel(
        platform=base.platform,
        fee_rate=_read("fee", base.fee_rate),
        withdraw_fee_rate=_read("withdraw", base.withdraw_fee_rate),
        half_spread=_read("spread", base.half_spread),
        slippage=_read("slippage", base.slippage),
        capital_rate_annual=_read("capital", base.capital_rate_annual),
        trade_lock_days=_read_int("trade_lock_days", base.trade_lock_days),
    )


def _latest_real_quotes() -> tuple[dict[str, float], str]:
    """服务器端真实行情最新收盘价（仅保留最新交易日有真实报价的标的）。

    模拟实盘的一切成交与估值都必须由后端从这里取价，绝不接受前端传入的价格或日期。
    """
    grouped, _ = load_real_kline_dataset()
    dated: list[tuple[str, str, float]] = []
    for item_id, records in grouped.items():
        if records and records[-1].price > 0:
            dated.append((records[-1].date.isoformat(), item_id, float(records[-1].price)))
    if not dated:
        return {}, ""
    latest = max(d for d, _, _ in dated)
    quotes = {iid: px for d, iid, px in dated if d == latest}
    return quotes, latest


def _autopilot_cfg_from_body(body: dict[str, object]) -> dict[str, object]:
    keys = (
        "initial_capital",
        "platform",
        "cost_mode",
        "fee_rate",
        "withdraw_fee_rate",
        "engine",
        "focus",
        "horizon",
        "lookback_days",
        "rebalance_every",
        "refit_every",
        "max_positions",
        "max_single_weight",
        "cash_reserve",
        "buy_threshold",
        "stop_loss",
        "take_profit",
        "max_hold_days",
        "max_drawdown_limit",
        "sizing_mode",
        "diversify_tiers",
        "cost_stress_check",
        "max_category_weight",
        "max_pair_correlation",
        "dd_throttle_start",
        "capacity_check",
        "max_liquidity_participation",
    )
    out: dict[str, object] = {}
    for k in keys:
        if k in body and body[k] not in {None, ""}:
            out[k] = body[k]
    return out


class QuantRequestHandler(BaseHTTPRequestHandler):
    server_version = f"CSSkinQuant/{__version__}"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/health":
                self._send_json(
                    {
                        "ok": True,
                        "service": "cs-skin-quant",
                        "version": __version__,
                        "write_auth_required": bool(api_token()),
                    }
                )
            elif parsed.path == "/api/system/version":
                self._send_json(get_local_version_info())
            elif parsed.path == "/api/system/check-update":
                self._send_json(check_for_updates())
            elif parsed.path == "/api/items":
                self._handle_items(parsed.query)
            elif parsed.path == "/api/items/search":
                params = parse_qs(parsed.query)
                q = unquote(params.get("q", [""])[0]).strip()
                lim = max(1, min(100, int(params.get("limit", [50])[0])))
                self._send_json(search_full_catalog(q, limit=lim))
            elif parsed.path == "/api/items/names":
                self._handle_item_names(parsed.query)
            elif parsed.path == "/api/models":
                self._send_json({"models": model_catalog()})
            elif parsed.path == "/api/steamdt":
                self._handle_steamdt(parsed.query)
            elif parsed.path == "/api/forecast":
                self._handle_forecast(parsed.query)
            elif parsed.path == "/api/costs":
                self._handle_cost_estimate(parsed.query)
            elif parsed.path == "/api/costs/presets":
                self._send_json({"presets": describe_cost_presets()})
            elif parsed.path == "/api/data/real-status":
                self._send_json({"real_data": real_data_status()})
            elif parsed.path == "/api/data/sync-status":
                self._send_json({"sync": get_sync_status()})
            elif parsed.path == "/api/risk/assessment":
                self._handle_risk_assessment(parsed.query)
            elif parsed.path == "/api/strategy/backtest":
                self._handle_strategy_backtest(parsed.query)
            elif parsed.path == "/api/paper/status":
                self._handle_paper_status()
            elif parsed.path == "/api/autopilot/account":
                self._send_json({"autopilot": build_autopilot_snapshot(load_autopilot_account())})
            elif parsed.path == "/api/real-desk/status":
                self._send_json({"ok": True, "desk": build_real_desk_snapshot()})
            elif parsed.path == "/api/real-desk/fills/export":
                raw = ("\ufeff" + export_real_fills_csv()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="real_account_fills.csv"')
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif parsed.path == "/api/real-desk/reconcile/template":
                from .execution_reconcile import reconcile_csv_template

                self._send_json({"ok": True, "template": reconcile_csv_template()})
            elif parsed.path == "/api/calibration/monitor":
                params = parse_qs(parsed.query)
                window_days = max(7, min(365, int(params.get("window_days", ["90"])[0])))
                exp_limit = max(1, min(50, int(params.get("limit", ["12"])[0])))
                from .calibration_registry import summarize_calibration_state
                from .model_monitor import evaluate_direction_monitor, list_experiments

                grouped_live, _ = load_real_kline_dataset()
                monitor = evaluate_direction_monitor(grouped=grouped_live, window_days=window_days)
                self._send_json(
                    {
                        "ok": True,
                        "monitor": monitor,
                        "experiments": list_experiments(limit=exp_limit),
                        "calibrator": summarize_calibration_state(),
                    }
                )
            elif parsed.path == "/api/autopilot/journal":
                params = parse_qs(parsed.query)
                action = params.get("action", [""])[0].strip() or None
                mode = params.get("mode", [""])[0].strip() or None
                item_q = unquote(params.get("item", [""])[0]).strip() or None
                limit = max(1, min(500, int(params.get("limit", [120])[0])))
                self._send_json(
                    {
                        "stats": trade_journal_stats(),
                        "entries": load_trade_journal(action=action, account_mode=mode, item_id=item_q, limit=limit),
                    }
                )
            elif parsed.path == "/api/autopilot/journal/export":
                params = parse_qs(parsed.query)
                fmt = params.get("format", ["csv"])[0].strip().lower()
                action = params.get("action", [""])[0].strip() or None
                mode = params.get("mode", [""])[0].strip() or None
                if fmt == "jsonl":
                    raw = export_trade_journal_jsonl(action=action, account_mode=mode).encode("utf-8")
                    ctype = "application/x-ndjson; charset=utf-8"
                    fname = "ai_trade_journal_training.jsonl"
                else:
                    raw = ("\ufeff" + export_trade_journal_csv(action=action, account_mode=mode)).encode("utf-8")
                    ctype = "text/csv; charset=utf-8"
                    fname = "ai_trade_journal_training.csv"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif parsed.path == "/api/tracker/summary":
                self._handle_tracker_summary(parsed.query)
            elif parsed.path == "/api/tracker/compare":
                self._handle_tracker_compare(parsed.query)
            elif parsed.path == "/api/tracker/retention":
                self._send_json(
                    {
                        "retention": retention_status(),
                        "training_inventory": build_training_data_inventory(save_manifest=False),
                    }
                )
            elif parsed.path == "/api/tracker/history-30m":
                params = parse_qs(parsed.query)
                item = unquote(params.get("item", [""])[0]).strip()
                limit = max(1, min(48, int(params.get("limit", [8])[0])))
                h_raw = params.get("horizon", [""])[0].strip()
                h_val = int(h_raw) if h_raw.isdigit() else None
                curves = get_30m_forecast_history(item, limit=limit, horizon=h_val)
                self._send_json({"item_id": item, "count": len(curves), "curves": curves})
            elif parsed.path == "/api/direction/scan":
                self._handle_direction_scan(parsed.query)
            elif parsed.path == "/api/portfolio":
                self._handle_portfolio(parsed.query)
            elif parsed.path == "/api/gpt-forecast":
                self._handle_gpt_forecast(parsed.query)
            elif parsed.path == "/api/llm/config":
                self._send_json(list_llm_config())
            elif parsed.path == "/api/ai-committee/settings":
                self._send_json({"settings": get_committee_settings()})
            elif parsed.path == "/api/ai-committee/status":
                self._send_json(summarize_committee_status())
            elif parsed.path == "/api/trainer/monthly/status":
                self._send_json(get_monthly_training_status())
            elif parsed.path == "/api/panel-ml/status":
                self._send_json(
                    {
                        "backends": detect_ml_backends(),
                        "benchmark": load_saved_benchmark(),
                        "horizon_sweep": load_saved_horizon_sweep(),
                    }
                )
            elif parsed.path == "/api/panel-ml/horizons":
                self._send_json({"horizon_sweep": load_saved_horizon_sweep()})
            elif parsed.path == "/api/panel-ml/ranking":
                params = parse_qs(parsed.query)
                hz = int(params.get("horizon", ["14"])[0])
                lim = min(200, max(1, int(params.get("limit", ["60"])[0])))
                self._send_json({"items": get_panel_ranking_latest(horizon=hz, limit=lim)})
            elif parsed.path == "/api/panel-ml/predict":
                params = parse_qs(query := parsed.query)
                item = unquote(params.get("item", [""])[0]).strip()
                hz = int(params.get("horizon", ["14"])[0])
                if not item:
                    raise ValueError("item parameter is required")
                self._send_json({"prediction": predict_panel_quantiles_latest(item, horizon=hz)})
            elif parsed.path == "/api/market/report":
                self._handle_market_report(parsed.query)
            elif parsed.path == "/api/market/overview":
                params = parse_qs(parsed.query)
                ref = params.get("refresh", ["0"])[0] in {"1", "true", "yes", "on"}
                self._send_json({"overview": get_market_overview(refresh=ref, top_n=10)})
            elif parsed.path == "/api/market/boards/history":
                self._send_json({"tracking": evaluate_board_forecasts()})
            elif parsed.path == "/api/market/platform-compare":
                params = parse_qs(parsed.query)
                item = unquote(params.get("item", [""])[0]).strip()
                if not item:
                    raise ValueError("item parameter is required")
                ref = params.get("refresh", ["0"])[0] in {"1", "true", "yes", "on"}
                try:
                    exp_r = float(params.get("exp_ret", ["0"])[0])
                except (TypeError, ValueError):
                    exp_r = 0.0
                self._send_json({"compare": compare_item_platforms(item, expected_return=exp_r, refresh=ref)})
            elif parsed.path == "/api/market/arbitrage":
                params = parse_qs(parsed.query)
                raw_items = unquote(params.get("items", [""])[0]).strip()
                item_list = [x.strip() for x in raw_items.split(",") if x.strip()][:200]
                refresh = _q_bool(params, "refresh", False)
                if item_list:
                    quotes_map = fetch_batch_platform_quotes(item_list, refresh=refresh)
                else:
                    quotes_map = get_cached_platform_quotes()
                try:
                    grouped_real, _ = load_real_kline_dataset()
                except Exception:
                    grouped_real = {}
                max_age = _q_float(params, "max_age_minutes", None) if "max_age_minutes" in params else None
                result = screen_arbitrage(
                    quotes_map,
                    grouped_real,
                    min_profit=float(_q_float(params, "min_profit", 0.0) or 0.0),
                    min_roi=float(_q_float(params, "min_roi", 0.0) or 0.0),
                    liquidity=_q_list(params, "liquidity") or None,
                    buy_platforms=_q_list(params, "buy_platforms") or None,
                    sell_platforms=_q_list(params, "sell_platforms") or None,
                    limit=_q_int(params, "limit", 50),
                    include_steam=_q_bool(params, "include_steam", False),
                    lock_days=_q_int(params, "lock_days", 7),
                    lookback_days=_q_int(params, "lookback_days", 90),
                    max_age_minutes=max_age,
                    sort_by=params.get("sort_by", ["profit"])[0],
                )
                self._send_json({"arbitrage": result})
            elif parsed.path == "/api/market/arbitrage/item":
                params = parse_qs(parsed.query)
                item = unquote(params.get("item", [""])[0]).strip()
                if not item:
                    raise ValueError("item parameter is required")
                ref = _q_bool(params, "refresh", False)
                quotes_map = fetch_batch_platform_quotes([item], refresh=ref)
                try:
                    grouped_real, _ = load_real_kline_dataset()
                except Exception:
                    grouped_real = {}
                result = build_item_arbitrage(
                    item,
                    quotes_map.get(item, []),
                    records=grouped_real.get(item),
                    lock_days=_q_int(params, "lock_days", 7),
                    lookback_days=_q_int(params, "lookback_days", 90),
                    include_steam=_q_bool(params, "include_steam", False),
                )
                self._send_json({"arbitrage": result})
            elif parsed.path == "/api/steamdt/config":
                self._send_json({"ok": True, "steamdt": get_steamdt_key_status()})
            elif parsed.path == "/api/market/buy-ranking":
                self._handle_buy_ranking(parsed.query)
            elif parsed.path == "/api/market/horizon-comparison":
                self._handle_horizon_comparison(parsed.query)
            elif parsed.path == "/api/vnpy/status":
                self._send_json({"vnpy": build_vnpy_status(DEFAULT_DATA_FILE)})
            elif parsed.path == "/api/vnpy/replay":
                self._handle_vnpy_replay(parsed.query)
            elif parsed.path == "/api/vnpy/market-report":
                self._handle_vnpy_market_report(parsed.query)
            else:
                self._send_static(parsed.path, parsed.query)
        except GPTForecastError as exc:
            self._send_json({"error": str(exc)}, status=exc.status)
        except SteamDTOpenAPIError as exc:
            self._send_json({"error": str(exc), "source": "steamdt_openapi"}, status=502)
        except (ValueError, KeyError) as exc:
            self._send_json({"error": str(exc)}, status=400)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        allowed, deny_status, deny_msg = check_write_access(self.headers)
        if not allowed:
            self._send_json({"error": deny_msg}, status=deny_status)
            return
        try:
            body = self._read_json_body()
            if parsed.path == "/api/paper/order":
                self._handle_paper_order(body)
            elif parsed.path == "/api/items/pull":
                item_id = str(body.get("item_id") or "").strip()
                refresh = bool(body.get("refresh", False))
                self._send_json(pull_real_item(item_id, refresh=refresh))
            elif parsed.path == "/api/data/sync-now":
                include_hourly = bool(body.get("include_hourly", True))
                self._send_json({"ok": True, "sync": trigger_sync_async(include_hourly=include_hourly)})
            elif parsed.path == "/api/system/update":
                res = apply_update(restart=bool(body.get("restart", True)))
                self._send_json(res, status=200 if res.get("ok") else 400)
            elif parsed.path == "/api/steamdt/config":
                raw_key = str(body.get("api_key") or "")
                slot = str(body.get("slot") or "primary").strip().lower()
                status = save_steamdt_api_key(raw_key, slot=slot, remove_legacy=(slot == "primary"))
                sync_state = None
                try:
                    if status.get("configured") or (status.get("backup") or {}).get("configured"):
                        sync_state = trigger_sync_async(include_hourly=True)
                except Exception:
                    sync_state = None
                self._send_json({"ok": True, "steamdt": status, "sync": sync_state})
            elif parsed.path == "/api/steamdt/config/migrate":
                status = migrate_legacy_steamdt_key()
                sync_state = None
                try:
                    if status.get("configured"):
                        sync_state = trigger_sync_async(include_hourly=True)
                except Exception:
                    sync_state = None
                self._send_json({"ok": True, "steamdt": status, "sync": sync_state})
            elif parsed.path == "/api/steamdt/config/delete":
                slot = str(body.get("slot") or "primary").strip().lower()
                status = clear_steamdt_api_key(slot=slot)
                self._send_json({"ok": True, "steamdt": status})
            elif parsed.path == "/api/real-desk/balances":
                sync_cap = bool(body.get("sync_capital", True))
                self._send_json({"ok": True, "desk": update_platform_balances(body.get("balances") or {}, sync_capital=sync_cap)})
            elif parsed.path == "/api/real-desk/strategy":
                self._send_json({"ok": True, "desk": update_real_strategy(body)})
            elif parsed.path == "/api/real-desk/wallet/transfer":
                self._send_json(
                    {
                        "ok": True,
                        "desk": transfer_real_wallet(
                            direction=str(body.get("direction") or ""),
                            platform=str(body.get("platform") or "BUFF"),
                            amount=float(body.get("amount", 0.0)),
                            note=str(body.get("note") or ""),
                        ),
                    }
                )
            elif parsed.path == "/api/real-desk/tickets/generate":
                strat_ov = body.get("strategy") if isinstance(body.get("strategy"), dict) else None
                max_bt = int(body["max_buy_tickets"]) if body.get("max_buy_tickets") not in (None, "") else None
                self._send_json({"ok": True, "desk": generate_real_tickets(max_buy_tickets=max_bt, strategy_overrides=strat_ov)})
            elif parsed.path == "/api/real-desk/tickets/clear":
                self._send_json({"ok": True, "desk": clear_pending_tickets()})
            elif parsed.path == "/api/real-desk/tickets/confirm":
                self._send_json(
                    {
                        "ok": True,
                        "desk": confirm_ticket_execution(
                            str(body.get("ticket_id") or ""),
                            float(body.get("actual_price", 0.0)),
                            actual_qty=int(body["actual_qty"]) if body.get("actual_qty") else None,
                            actual_platform=str(body.get("actual_platform") or "") or None,
                            note=str(body.get("note") or ""),
                        ),
                    }
                )
            elif parsed.path == "/api/real-desk/tickets/cancel":
                self._send_json({"ok": True, "desk": cancel_ticket(str(body.get("ticket_id") or ""))})
            elif parsed.path == "/api/real-desk/holdings/add":
                self._send_json(
                    {
                        "ok": True,
                        "desk": add_manual_holding(
                            platform=str(body.get("platform") or "BUFF"),
                            item_id=str(body.get("item_id") or ""),
                            qty=int(body.get("qty", 1)),
                            buy_price=float(body.get("buy_price", 0.0)),
                            buy_date=str(body.get("buy_date") or "") or None,
                            note=str(body.get("note") or ""),
                            deduct_cash=bool(body.get("deduct_cash", False)),
                        ),
                    }
                )
            elif parsed.path == "/api/real-desk/holdings/import":
                snap = import_holdings_csv(str(body.get("csv_text") or ""))
                self._send_json({"ok": True, "imported_count": snap.get("imported_count", 0), "desk": snap})
            elif parsed.path == "/api/real-desk/reconcile":
                from .execution_reconcile import reconcile_real_account
                from .real_desk import load_real_accounts

                csv_text = str(body.get("csv") or body.get("csv_text") or "")
                if not csv_text.strip():
                    raise ValueError(
                        "缺少平台成交 CSV 内容（字段：date,platform,action,item_id,qty,price,fee,order_id）"
                    )
                report = reconcile_real_account(load_real_accounts(), csv_text)
                self._send_json({"ok": True, "reconcile": report})
            elif parsed.path == "/api/real-desk/broker-import":
                from .broker_import import import_broker_fills

                csv_text = str(body.get("csv") or body.get("csv_text") or "")
                if not csv_text.strip():
                    raise ValueError(
                        "缺少平台成交 CSV 内容（字段：date,platform,action,item_id,qty,price,fee,order_id）"
                    )
                result = import_broker_fills(
                    csv_text,
                    apply=bool(body.get("apply", False)),
                    update_balances=bool(body.get("update_balances", True)),
                    allow_negative_balance=bool(body.get("allow_negative_balance", False)),
                    allow_duplicates=bool(body.get("allow_duplicates", False)),
                )
                payload: dict[str, object] = {"ok": bool(result.get("ok")), "broker_import": result}
                if result.get("applied"):
                    payload["desk"] = build_real_desk_snapshot()
                self._send_json(payload, status=200 if result.get("ok") else 400)
            elif parsed.path == "/api/real-desk/holdings/sell":
                self._send_json(
                    {
                        "ok": True,
                        "desk": sell_holding_manual(
                            str(body.get("lot_id") or ""),
                            float(body.get("actual_price", 0.0)),
                            actual_qty=int(body["actual_qty"]) if body.get("actual_qty") else None,
                            actual_platform=str(body.get("actual_platform") or "") or None,
                            note=str(body.get("note") or ""),
                        ),
                    }
                )
            elif parsed.path == "/api/real-desk/holdings/delete":
                self._send_json({"ok": True, "desk": delete_holding_manual(str(body.get("lot_id") or ""))})
            elif parsed.path == "/api/real-desk/c5/config":
                st = save_c5_api_key(str(body.get("app_key") or ""), str(body.get("app_secret") or ""))
                self._send_json({"ok": True, "c5_api": st, "desk": build_real_desk_snapshot()})
            elif parsed.path == "/api/real-desk/c5/test":
                res = fetch_c5_balance_readonly()
                self._send_json(res, status=200 if res.get("ok") else 400)
            elif parsed.path == "/api/real-desk/c5/sync":
                res = sync_c5_balance_to_ledger()
                self._send_json(res, status=200 if res.get("ok") else 400)
            elif parsed.path == "/api/real-desk/c5/delete":
                st = clear_c5_api_key()
                self._send_json({"ok": True, "c5_api": st, "desk": build_real_desk_snapshot()})
            elif parsed.path == "/api/real-desk/webhook/config":
                st = save_webhook_config(str(body.get("url") or ""), str(body.get("channel") or "feishu"))
                self._send_json({"ok": True, "webhook": st, "desk": build_real_desk_snapshot()})
            elif parsed.path == "/api/real-desk/webhook/test":
                res = send_webhook_alert("测试通知", "CS QUANT PRO 真实账户半自动指令台已连通。")
                self._send_json(res, status=200 if res.get("ok") else 400)
            elif parsed.path == "/api/real-desk/webhook/delete":
                st = clear_webhook_config()
                self._send_json({"ok": True, "webhook": st, "desk": build_real_desk_snapshot()})
            elif parsed.path == "/api/market/platform-compare/batch":
                items_in = body.get("items") or []
                if not isinstance(items_in, list):
                    raise ValueError("items must be a list")
                clean_ids = [str(x).strip() for x in items_in if str(x).strip()][:50]
                ref = bool(body.get("refresh", False))
                raw_map = fetch_batch_platform_quotes(clean_ids, refresh=ref)
                out_map = {iid: analyze_platform_quotes(iid, raw_map.get(iid, [])) for iid in clean_ids}
                self._send_json({"ok": True, "results": out_map})
            elif parsed.path == "/api/steamdt/test":
                st = get_steamdt_key_status()
                if not st.get("configured") and not (st.get("backup") or {}).get("configured"):
                    self._send_json({"ok": False, "error": "尚未配置 SteamDT 密钥", "steamdt": st}, status=400)
                else:
                    # 使用配额充足（60次/分）的 /open/cs2/v1/price/single 验证密钥有效性，
                    # 避免消耗配额极紧的 /open/cs2/broad/v1/index（易报 4005 上限而误判密钥无效！）
                    from urllib.parse import quote as _url_quote
                    from .steamdt_openapi import _request_json as _sdt_req

                    probe_item = "AK-47 | Redline (Field-Tested)"
                    try:
                        rows = _sdt_req(f"/open/cs2/v1/price/single?marketHashName={_url_quote(probe_item)}")
                        valid_rows = [r for r in (rows if isinstance(rows, list) else []) if isinstance(r, dict) and float(r.get("sellPrice") or 0) > 0]
                        min_px = min((float(r["sellPrice"]) for r in valid_rows), default=None)
                        self._send_json(
                            {
                                "ok": True,
                                "probe_item": probe_item,
                                "platform_count": len(valid_rows),
                                "min_price": round(min_px, 2) if min_px is not None else None,
                                "message": f"连接成功！密钥有效（{probe_item} 返回 {len(valid_rows)} 个平台实时报价"
                                + (f"，最低 ¥{min_px:.2f}）" if min_px is not None else "）"),
                                "steamdt": st,
                            }
                        )
                    except SteamDTOpenAPIError as exc:
                        err_txt = str(exc)
                        if "4005" in err_txt or "上限" in err_txt:
                            hint = f"密钥本身可能有效，但当前触发 SteamDT 接口上限：{err_txt}"
                        elif "401" in err_txt or "403" in err_txt:
                            hint = f"SteamDT 鉴权失败（请检查密钥或 IP 白名单）：{err_txt}"
                        else:
                            hint = err_txt
                        self._send_json({"ok": False, "error": hint, "steamdt": st}, status=502)
            elif parsed.path == "/api/paper/mark-to-market":
                # 只按服务器端真实行情重估；忽略前端传入的任何价格/日期
                prices, _quote_date = _latest_real_quotes()
                snap = mark_to_market(prices)
                self._send_json({"ok": True, "account": snap})
            elif parsed.path == "/api/paper/reset":
                account = reset_account(
                    initial_capital=float(body.get("initial_capital", 100_000.0)),
                    platform=str(body.get("platform", "buff")),
                    max_single_position=float(body.get("max_single_position", 0.25)),
                    max_drawdown_limit=float(body.get("max_drawdown_limit", 0.15)),
                )
                prices, _quote_date = _latest_real_quotes()
                self._send_json({"ok": True, "account": account_snapshot(account, prices)})
            elif parsed.path == "/api/paper/auto/config":
                from .paper_strategy import set_paper_auto

                enabled = bool(body.get("enabled", True))
                cfg_ov = body.get("config") if isinstance(body.get("config"), dict) else None
                account = set_paper_auto(enabled=enabled, config=cfg_ov)
                prices, _quote_date = _latest_real_quotes()
                self._send_json({"ok": True, "account": account_snapshot(account, prices)})
            elif parsed.path == "/api/paper/auto/step":
                from .paper_strategy import step_paper_strategy

                res = step_paper_strategy(force=True)
                self._send_json({"ok": True, "step": res, "account": res.get("account")})
            elif parsed.path == "/api/autopilot/simulate":
                cfg_dict = _autopilot_cfg_from_body(body)
                self._send_json({"ok": True, "autopilot": run_autopilot_simulation(cfg_dict)})
            elif parsed.path == "/api/autopilot/reset":
                cfg_dict = _autopilot_cfg_from_body(body)
                seed_days = int(body.get("seed_days", 0) or 0)
                if seed_days > 0:
                    raise ValueError("托管账户必须严格从当前日以纯现金起算，已禁止回溯历史日期初始化")
                self._send_json({"ok": True, "autopilot": reset_autopilot_account(cfg_dict)})
            elif parsed.path == "/api/autopilot/config":
                cfg_dict = _autopilot_cfg_from_body(body)
                self._send_json({"ok": True, "autopilot": update_autopilot_config(cfg_dict)})
            elif parsed.path == "/api/autopilot/step":
                force_replan = bool(body.get("force_replan", False))
                self._send_json({"ok": True, "autopilot": step_autopilot_live(force_replan=force_replan)})
            elif parsed.path == "/api/autopilot/mark":
                execute_exits = bool(body.get("execute_exits", True))
                self._send_json({"ok": True, "autopilot": mark_autopilot_live(execute_exits=execute_exits)})
            elif parsed.path == "/api/autopilot/wallet/deposit":
                amt = float(body.get("amount", 0.0))
                note = str(body.get("note") or "")
                self._send_json({"ok": True, "autopilot": deposit_to_autopilot(amt, note=note)})
            elif parsed.path == "/api/autopilot/wallet/withdraw":
                amt = float(body.get("amount", 0.0))
                note = str(body.get("note") or "")
                self._send_json({"ok": True, "autopilot": withdraw_from_autopilot(amt, note=note)})
            elif parsed.path == "/api/tracker/optimize":
                bucket = str(body.get("source_bucket") or "real").strip()
                ret_days = max(1, min(90, int(body.get("retention_days", DEFAULT_RETENTION_DAYS))))
                result = run_optimization_cycle(source_bucket=bucket, retention_days=ret_days)
                self._send_json(result, status=200 if result.get("ok") else 400)
            elif parsed.path == "/api/tracker/backfill":
                bucket = str(body.get("source_bucket") or "real").strip()
                horizon = max(3, min(30, int(body.get("horizon", 7))))
                ret_days = max(1, min(90, int(body.get("retention_days", DEFAULT_RETENTION_DAYS))))
                if bucket == "real":
                    grouped_src, _ = load_real_kline_dataset()
                else:
                    grouped_src = group_by_item(load_market_data(DEFAULT_DATA_FILE))
                stats = backfill_ledger_from_records(
                    grouped_src,
                    horizon=horizon,
                    retention_days=ret_days,
                    source_bucket=bucket,
                )
                self._send_json({"ok": True, "source_bucket": bucket, "backfill": stats})
            elif parsed.path == "/api/tracker/prune":
                ret_days = max(1, min(90, int(body.get("retention_days", DEFAULT_RETENTION_DAYS))))
                synced = sync_two_week_retention(retention_days=ret_days)
                self._send_json({"ok": True, "retention": synced})
            elif parsed.path == "/api/llm/profiles":
                cfg = save_llm_profile(
                    provider=str(body.get("provider") or "custom"),
                    base_url=str(body.get("base_url") or ""),
                    api_key=str(body.get("api_key") or ""),
                    model=str(body.get("model") or ""),
                    label=str(body.get("label") or ""),
                    profile_id=str(body.get("profile_id") or "") or None,
                    activate=bool(body.get("activate", True)),
                )
                self._send_json({"ok": True, **cfg})
            elif parsed.path == "/api/llm/profiles/activate":
                pid = str(body.get("profile_id") or "").strip()
                cfg = activate_llm_profile(pid)
                self._send_json({"ok": True, **cfg})
            elif parsed.path == "/api/llm/profiles/delete":
                pid = str(body.get("profile_id") or "").strip()
                cfg = delete_llm_profile(pid)
                self._send_json({"ok": True, **cfg})
            elif parsed.path == "/api/llm/models":
                res = fetch_provider_models(
                    base_url=str(body.get("base_url") or ""),
                    api_key=str(body.get("api_key") or ""),
                    profile_id=str(body.get("profile_id") or "") or None,
                    provider=str(body.get("provider") or "custom"),
                )
                self._send_json(res)
            elif parsed.path == "/api/llm/test":
                res = test_llm_connection(
                    base_url=str(body.get("base_url") or ""),
                    api_key=str(body.get("api_key") or ""),
                    model=str(body.get("model") or ""),
                    profile_id=str(body.get("profile_id") or "") or None,
                    provider=str(body.get("provider") or "custom"),
                )
                self._send_json(res)
            elif parsed.path == "/api/ai-committee/settings":
                saved = save_committee_settings(body)
                self._send_json({"ok": True, "settings": saved})
            elif parsed.path == "/api/ai-committee/predict-batch":
                raw_ids = body.get("item_ids") or []
                if not isinstance(raw_ids, list):
                    raw_ids = []
                res = predict_items_committee(
                    [str(x) for x in raw_ids],
                    horizon=int(body.get("horizon") or 14),
                    platform=str(body.get("platform") or "buff"),
                    profile_ids=list(body.get("profile_ids") or []) or None,
                    source=str(body.get("source") or "batch"),
                    use_cache=bool(body.get("use_cache", True)),
                    max_items=min(20, max(1, int(body.get("max_items") or 15))),
                )
                self._send_json(res)
            elif parsed.path == "/api/trainer/monthly/run":
                rec = run_monthly_ai_training(
                    profile_ids=list(body.get("profile_ids") or []) or None,
                    auto_apply=body.get("auto_apply"),
                    trigger_source="manual",
                )
                self._send_json({"ok": True, "run": rec, "status": get_monthly_training_status()})
            elif parsed.path == "/api/trainer/monthly/apply":
                run_id = str(body.get("run_id") or "").strip()
                res = apply_monthly_proposal(run_id)
                self._send_json({**res, "status": get_monthly_training_status()})
            elif parsed.path == "/api/trainer/monthly/rollback":
                res = rollback_monthly_proposal()
                self._send_json({**res, "status": get_monthly_training_status()})
            elif parsed.path == "/api/panel-ml/benchmark":
                hz = int(body.get("horizon") or 7)
                folds = min(5, max(2, int(body.get("n_folds") or 3)))
                rep = run_panel_ml_benchmark(horizon=hz, n_folds=folds)
                self._send_json({"ok": True, "benchmark": rep})
            elif parsed.path == "/api/panel-ml/horizon-sweep":
                folds = min(5, max(2, int(body.get("n_folds") or 3)))
                rep = run_panel_horizon_sweep(n_folds=folds)
                self._send_json({"ok": True, "horizon_sweep": rep})
            else:
                self._send_json({"error": "Not found"}, status=404)
        except (ValueError, KeyError, TypeError) as exc:
            self._send_json({"error": str(exc)}, status=400)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def _read_json_body(self) -> dict[str, object]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 2_000_000)).decode("utf-8", errors="replace")
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}

    def _handle_risk_assessment(self, query: str) -> None:
        params = parse_qs(query)
        item = unquote(params.get("item", [""])[0])
        if not item:
            self._send_json({"error": "Missing item"}, status=400)
            return
        horizon = max(1, int(params.get("horizon", [DEFAULT_HORIZON])[0]))
        grouped = group_by_item(load_market_data(DEFAULT_DATA_FILE))
        if item not in grouped:
            self._send_json({"error": f"Unknown item: {item}"}, status=404)
            return
        report = full_risk_report(item, grouped[item], horizon, _cost_model_from(params))
        self._send_json({"risk": report})

    def _handle_strategy_backtest(self, query: str) -> None:
        params = parse_qs(query)
        item = unquote(params.get("item", [""])[0])
        if not item:
            self._send_json({"error": "Missing item"}, status=400)
            return
        grouped = group_by_item(load_market_data(DEFAULT_DATA_FILE))
        if item not in grouped:
            self._send_json({"error": f"Unknown item: {item}"}, status=404)
            return
        strategy = params.get("strategy", ["vol_managed_momentum"])[0].strip()
        model_id = params.get("model_id", ["direct_ridge"])[0].strip() or "direct_ridge"
        horizon = max(1, min(60, int(params.get("horizon", [DEFAULT_HORIZON])[0])))
        capital = max(1000.0, float(params.get("capital", [100_000.0])[0]))
        max_dd = max(0.03, min(0.80, float(params.get("max_dd", [0.15])[0])))
        max_pos = max(0.05, min(1.0, float(params.get("max_pos", [0.50])[0])))
        rebalance = max(1, min(30, int(params.get("rebalance", [3])[0])))
        result = run_strategy_backtest(
            grouped[item],
            strategy=strategy,
            model_id=model_id,
            cost_model=_cost_model_from(params),
            initial_capital=capital,
            horizon=horizon,
            max_position=max_pos,
            max_drawdown_limit=max_dd,
            rebalance_every=rebalance,
        )
        self._send_json({"backtest": result.to_json()})

    def _handle_direction_scan(self, query: str) -> None:
        params = parse_qs(query)
        horizon = max(1, min(30, int(params.get("horizon", [3])[0])))
        threshold = max(0.0, min(0.35, float(params.get("threshold", [0.08])[0])))
        focus = params.get("focus", ["all"])[0].strip().lower() or "all"
        grouped_real, _ = load_real_kline_dataset()
        latest_date = max((recs[-1].date for recs in grouped_real.values() if recs), default=None)
        cache_key = (horizon, round(threshold, 4), focus, len(grouped_real), latest_date.isoformat() if latest_date else "")
        now = time.monotonic()
        with _RESPONSE_CACHE_LOCK:
            hit = _DIR_SCAN_CACHE.get(cache_key)
        if hit is not None and (now - hit[0]) < _DIR_SCAN_CACHE_TTL:
            self._send_json(hit[1])
            return
        rows: list[dict[str, object]] = []
        for item_id, recs in sorted(grouped_real.items()):
            if not recs or (latest_date is not None and recs[-1].date != latest_date):
                continue  # 停更标的不得参与当日方向扫描
            px = float(recs[-1].price)
            if not item_matches_focus(item_id, px, focus):
                continue
            sig = dict(predict_direction_signal(recs, horizon=horizon, confidence_threshold=threshold))
            # 扫描列表剔除冗余的校准明细大对象，大幅压缩 JSON 体积（单品详情仍保留完整字段）
            sig.pop("calibration", None)
            rows.append(
                {
                    "item_id": item_id,
                    "category": item_category(item_id),
                    "last_price": round(px, 2),
                    "last_date": recs[-1].date.isoformat(),
                    **sig,
                }
            )
        rows.sort(key=lambda r: float(r.get("confidence_margin", 0.0)), reverse=True)
        high_conf = [r for r in rows if r.get("direction") != "ABSTAIN"]
        payload: dict[str, object] = {
            "horizon": horizon,
            "threshold": threshold,
            "focus": focus,
            "pool_total": len(grouped_real),
            "total_items": len(rows),
            "actionable_count": len(high_conf),
            "abstain_count": len(rows) - len(high_conf),
            "items": rows,
        }
        with _RESPONSE_CACHE_LOCK:
            if len(_DIR_SCAN_CACHE) >= 24:
                _DIR_SCAN_CACHE.clear()
            _DIR_SCAN_CACHE[cache_key] = (time.monotonic(), payload)
        self._send_json(payload)

    def _handle_tracker_summary(self, query: str) -> None:
        params = parse_qs(query)
        bucket = params.get("bucket", [""])[0].strip() or None
        summary = summarize_tracking(source_bucket=bucket)
        summary.pop("_normalized_residuals_by_model", None)
        state = load_model_state()
        history = load_optimizer_history(limit=15)
        self._send_json(
            {
                "tracking": summary,
                "model_state": state,
                "optimizer_history": history,
                "auto_opt_schedule": get_auto_opt_schedule(bucket or "real"),
            }
        )

    def _handle_tracker_compare(self, query: str) -> None:
        params = parse_qs(query)
        item = unquote(params.get("item", [""])[0]).strip() or None
        model_id = params.get("model_id", [""])[0].strip() or None
        bucket = params.get("bucket", [""])[0].strip() or None
        limit = max(1, min(50, int(params.get("limit", [15])[0])))
        comparisons = list_comparisons(
            item_id=item,
            model_id=model_id,
            source_bucket=bucket,
            limit=limit,
        )
        self._send_json({"comparisons": comparisons, "count": len(comparisons)})

    def _handle_paper_status(self) -> None:
        account = load_account()
        prices, quote_date = _latest_real_quotes()
        snap = account_snapshot(account, prices)
        snap["quote_date"] = quote_date
        snap["quotes"] = [
            {"item_id": iid, "price": round(px, 2)} for iid, px in sorted(prices.items(), key=lambda kv: -kv[1])
        ]
        self._send_json({"account": snap})

    def _handle_paper_order(self, body: dict[str, object]) -> None:
        """模拟下单：成交价与成交日期完全由服务器决定。

        - 成交价 = 服务器端真实行情最新交易日收盘价（忽略前端 ``price``）；
        - 成交日 = 服务器当前系统日期 ``date.today()``（忽略前端 ``order_date``），
          绝不允许用历史日期回填买点、也不允许按编造价格成交。
        """
        item_id = str(body.get("item_id") or "").strip()
        side = str(body.get("side") or "").strip().upper()
        if not item_id or not side:
            raise ValueError("item_id and side are required")
        prices, quote_date = _latest_real_quotes()
        price = float(prices.get(item_id, 0.0))
        if price <= 0:
            raise ValueError(f"标的 {item_id} 暂无真实市场行情报价，禁止按编造价格成交")
        qty = float(body.get("qty", 1.0))
        platform = str(body.get("platform") or "") or None
        cost_mode = str(body.get("cost_mode") or "fee_only").strip().lower()
        cm = (
            get_cost_preset(platform)
            if cost_mode == "conservative"
            else sell_fee_only_model(platform)
        )
        result = place_paper_order(
            item_id=item_id,
            side=side,
            price=price,
            qty=qty,
            order_date=None,
            cost_model=cm,
            note=str(body.get("note") or ""),
            prices_for_mark=prices,
        )
        result["quote_date"] = quote_date
        result["market_price"] = round(price, 2)
        self._send_json(result, status=200 if result.get("ok") else 400)

    def _handle_item_names(self, query: str) -> None:
        global _NAMES_CACHE
        params = parse_qs(query)
        q = unquote(params.get("q", [""])[0]).strip()
        if q:
            names = get_chinese_name_map(query=q, limit=500)
        else:
            now = time.monotonic()
            if _NAMES_CACHE is not None and (now - _NAMES_CACHE[0]) < _NAMES_CACHE_TTL:
                names = _NAMES_CACHE[1]
            else:
                grouped_default = _load_grouped_data_cached(DEFAULT_DATA_FILE)
                grouped_real, _ = load_real_kline_dataset()
                active_ids = sorted(set(grouped_default.keys()) | set(grouped_real.keys()))
                names = get_chinese_name_map(active_ids)
                _NAMES_CACHE = (now, names)
        self._send_json({"names": names, "count": len(names)})

    def _handle_items(self, query: str) -> None:
        params = parse_qs(query)
        search = unquote(params.get("q", [""])[0]).strip()
        remote = params.get("remote", ["0"])[0].lower() in {"1", "true", "yes", "on"}
        include_syn = params.get("include_synthetic", ["0"])[0].lower() in {"1", "true", "yes", "on"}
        limit = max(1, min(int(params.get("limit", [800])[0]), 1000))
        if not search and not remote:
            ck = (not include_syn, limit)
            now = time.monotonic()
            cached = _ITEMS_CACHE.get(ck)
            if cached is not None and (now - cached[0]) < _NAMES_CACHE_TTL:
                items = cached[1]
            else:
                items = available_items(
                    DEFAULT_DATA_FILE,
                    query=search,
                    include_remote=remote,
                    real_only=not include_syn,
                    limit=limit,
                )
                _ITEMS_CACHE[ck] = (now, items)
        else:
            items = available_items(
                DEFAULT_DATA_FILE,
                query=search,
                include_remote=remote,
                real_only=not include_syn,
                limit=limit,
            )
        self._send_json({"items": items, "count": len(items), "remote": remote, "query": search, "real_only": not include_syn})

    def _handle_forecast(self, query: str) -> None:
        params = parse_qs(query)
        item = unquote(params.get("item", [""])[0])
        if not item:
            self._send_json({"error": "Missing item"}, status=400)
            return
        horizon = int(params.get("horizon", [DEFAULT_HORIZON])[0])
        models = params.get("models", [""])[0]
        live = params.get("live", ["1"])[0] in {"1", "true", "yes", "on"}
        log_flag = params.get("log", ["1"])[0] in {"1", "true", "yes", "on"}
        selected = [model.strip() for model in models.split(",") if model.strip()] or None
        payload = forecast_item(
            item,
            DEFAULT_DATA_FILE,
            horizon,
            selected,
            use_live=live,
            cost_model=_cost_model_from(params),
            record_ledger=log_flag,
        )
        # 永久保留当前 30 分钟槽的预测轨迹，并加入后台每 30 分钟滚动重预测队列
        try:
            touch_watched_item(item)
            best_m = (payload.get("models") or [None])[0]
            if best_m and best_m.get("forecast"):
                record_30m_forecast_snapshot(
                    item_id=item,
                    model_id=str(best_m.get("model_id") or payload.get("best_model_id") or "best"),
                    as_of_date=str(payload.get("as_of_price_date") or ""),
                    last_price=float(payload.get("last_price") or 0.0),
                    points=list(best_m["forecast"]),
                    horizon=int(payload.get("horizon") or horizon),
                )
        except Exception:
            pass
        self._send_json(payload)

    def _handle_cost_estimate(self, query: str) -> None:
        params = parse_qs(query)
        horizon = int(params.get("horizon", [DEFAULT_HORIZON])[0])
        cost = _cost_model_from(params)
        self._send_json({"cost_model": cost.to_json(), "horizon": horizon})

    def _handle_gpt_forecast(self, query: str) -> None:
        params = parse_qs(query)
        item = unquote(params.get("item", [""])[0])
        if not item:
            self._send_json({"error": "Missing item"}, status=400)
            return
        horizon = int(params.get("horizon", [DEFAULT_HORIZON])[0])
        models = params.get("models", [""])[0]
        live = params.get("live", ["1"])[0] in {"1", "true", "yes", "on"}
        gpt_model = params.get("gpt_model", [""])[0].strip() or None
        platform = params.get("platform", ["buff"])[0].strip().lower() or "buff"
        profile_ids_raw = params.get("profile_ids", [""])[0].strip()
        profile_ids = [pid.strip() for pid in profile_ids_raw.split(",") if pid.strip()]
        selected = [model.strip() for model in models.split(",") if model.strip()] or None
        if profile_ids:
            payload = gpt_forecast_item_multi(
                item,
                DEFAULT_DATA_FILE,
                horizon,
                selected,
                use_live=live,
                profile_ids=profile_ids,
                platform=platform,
            )
        else:
            payload = gpt_forecast_item(
                item,
                DEFAULT_DATA_FILE,
                horizon,
                selected,
                use_live=live,
                gpt_model=gpt_model,
                platform=platform,
            )
        self._send_json(payload)

    def _handle_vnpy_replay(self, query: str) -> None:
        params = parse_qs(query)
        item = unquote(params.get("item", [""])[0])
        if not item:
            self._send_json({"error": "Missing item"}, status=400)
            return
        horizon = int(params.get("horizon", [DEFAULT_HORIZON])[0])
        limit = int(params.get("limit", [180])[0])
        models = params.get("models", [""])[0]
        live = params.get("live", ["1"])[0] in {"1", "true", "yes", "on"}
        selected = [model.strip() for model in models.split(",") if model.strip()] or None
        self._send_json(
            run_vnpy_replay(
                item,
                data_file=DEFAULT_DATA_FILE,
                limit=limit,
                horizon=horizon,
                models=selected,
                use_live=live,
            )
        )

    def _handle_portfolio(self, query: str) -> None:
        """组合层面风险与权重建议。

        query:
            items=名称A,名称B   可选，缺省用本地数据里的前 N 个标的
            limit=20            标的数量上限
            method=risk_parity  equal | risk_parity
            horizon=14
        """
        params = parse_qs(query)
        raw_items = params.get("items", [""])[0]
        limit = max(2, min(int(params.get("limit", [20])[0]), 60))
        method = params.get("method", ["risk_parity"])[0]
        horizon = max(1, int(params.get("horizon", [DEFAULT_HORIZON])[0]))

        grouped = group_by_item(load_market_data(DEFAULT_DATA_FILE))
        if raw_items:
            requested = [unquote(name).strip() for name in raw_items.split(",") if name.strip()]
            names = [name for name in requested if name in grouped]
            missing = [name for name in requested if name not in grouped]
        else:
            names = sorted(grouped)[:limit]
            missing = []

        if len(names) < 2:
            self._send_json(
                {"error": "Need at least 2 valid items", "missing": missing}, status=400
            )
            return

        sub_grouped = {name: grouped[name] for name in names}
        series = {name: [record.price for record in grouped[name]] for name in names}
        weights = suggest_weights_from_records(sub_grouped, method=method, horizon=horizon)
        forecast = portfolio_forecast(series, horizon=horizon)
        self._send_json(
            {
                "method": method,
                "horizon": horizon,
                "missing_items": missing,
                "weights": weights,
                "forecast": forecast,
                "note": (
                    "组合层面的预测不确定性按 1/sqrt(N) 衰减（已按真实交易日严格对齐相关性并使用 EWMA 波动率）。"
                    "它压低波动与回撤，但不提高单标的点预测期望。"
                ),
            }
        )

    def _handle_market_report(self, query: str) -> None:
        params = parse_qs(query)
        limit = int(params.get("limit", [12])[0])
        self._send_json({"report": build_market_flow_report(DEFAULT_DATA_FILE, limit=limit).to_json()})

    def _handle_buy_ranking(self, query: str) -> None:
        params = parse_qs(query)
        source = params.get("source", ["real"])[0].strip().lower()
        horizon = max(1, min(60, int(params.get("horizon", [7])[0])))
        cost = _cost_model_from(params)
        if source == "csv":
            limit = int(params.get("limit", [30])[0])
            ranking = build_buy_ranking(DEFAULT_DATA_FILE, limit=limit, horizon=horizon, cost_model=cost)
            self._send_json({"ranking": ranking.to_json()})
            return
        focus = params.get("focus", ["all"])[0].strip().lower() or "all"
        limit = max(1, min(1000, int(params.get("limit", [600])[0])))
        include_withdraw = params.get("include_withdraw", ["1"])[0] in {"1", "true", "yes", "on"}
        force_refresh = params.get("force", ["0"])[0] in {"1", "true", "yes", "on"}
        ranking_dict = build_real_buy_ranking(
            horizon=horizon,
            cost_model=cost,
            focus=focus,
            limit=limit,
            include_withdraw=include_withdraw,
            force_refresh=force_refresh,
        )
        self._send_json({"ranking": ranking_dict})

    def _handle_horizon_comparison(self, query: str) -> None:
        params = parse_qs(query)
        limit = int(params.get("limit", [10])[0])
        source_file = REAL_CSV_FILE if REAL_CSV_FILE.exists() else DEFAULT_DATA_FILE
        self._send_json(
            {
                "comparison": build_horizon_comparison(
                    source_file, limit=limit, cost_model=_cost_model_from(params)
                )
            }
        )

    def _handle_vnpy_market_report(self, query: str) -> None:
        params = parse_qs(query)
        limit = int(params.get("limit", [12])[0])
        self._send_json(run_vnpy_market_report(data_file=DEFAULT_DATA_FILE, limit=limit))

    def _handle_steamdt(self, query: str) -> None:
        params = parse_qs(query)
        item = unquote(params.get("item", [""])[0])
        if not item:
            self._send_json({"error": "Missing item"}, status=400)
            return
        self._send_json({"snapshot": snapshot_to_json(fetch_snapshot(item))})

    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "same-origin")
        super().end_headers()

    def _accepts_gzip(self) -> bool:
        return "gzip" in (self.headers.get("Accept-Encoding") or "").lower()

    def _send_json(self, payload: object, status: int = 200) -> None:
        raw = _json_bytes(payload)
        use_gz = len(raw) >= 1024 and self._accepts_gzip()
        body = gzip.compress(raw, compresslevel=5) if use_gz else raw
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if use_gz:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, request_path: str, query: str = "") -> None:
        relative = "index.html" if request_path in {"", "/"} else request_path.lstrip("/")
        file_path = (WEB_DIR / relative).resolve()
        if WEB_DIR.resolve() not in file_path.parents and file_path != WEB_DIR.resolve():
            self._send_json({"error": "Forbidden"}, status=403)
            return
        if not file_path.exists() or not file_path.is_file():
            self._send_json({"error": "Not found"}, status=404)
            return
        fkey = str(file_path)
        st = file_path.stat()
        with _RESPONSE_CACHE_LOCK:
            cached = _STATIC_CACHE.get(fkey)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            _, _, raw, gz_body, content_type = cached
        else:
            raw = file_path.read_bytes()
            content_type = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
            if file_path.suffix in {".html", ".css", ".js"}:
                content_type += "; charset=utf-8"
            gz_body = (
                gzip.compress(raw, compresslevel=6)
                if file_path.suffix in {".html", ".css", ".js", ".svg", ".json"} and len(raw) >= 1024
                else b""
            )
            with _RESPONSE_CACHE_LOCK:
                _STATIC_CACHE[fkey] = (st.st_mtime_ns, st.st_size, raw, gz_body, content_type)
        use_gz = bool(gz_body) and self._accepts_gzip()
        body = gz_body if use_gz else raw
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        if use_gz:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        if file_path.suffix in {".css", ".js"} and "v=" in query:
            self.send_header("Cache-Control", "public, max-age=86400")
        elif file_path.suffix in {".html", ".css", ".js"}:
            self.send_header("Cache-Control", "no-store, must-revalidate")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:
        print("[%s] %s" % (self.log_date_time_string(), fmt % args))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the CS skin quant forecasting dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if not DEFAULT_DATA_FILE.exists():
        import subprocess
        import sys

        gen_script = ROOT_DIR / "scripts" / "generate_sample_data.py"
        if gen_script.exists():
            print(f"Bootstrapping missing {DEFAULT_DATA_FILE} via {gen_script}...")
            DEFAULT_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, str(gen_script)], check=True)
        else:
            raise SystemExit(
                f"Missing data file: {DEFAULT_DATA_FILE}. Run: python scripts/generate_sample_data.py"
            )
    print(f"CS skin quant dashboard: http://{args.host}:{args.port}")
    print(f"Project root: {ROOT_DIR}")
    start_auto_sync_worker()
    print("Background SteamDT auto-sync worker started (every 30m).")

    def _warmup_caches() -> None:
        try:
            from .curve_microstructure import get_precomputed_wyckoff_panel

            grouped_w, _ = load_real_kline_dataset()
            get_market_overview(refresh=False)
            if grouped_w:
                # 后台预热威科夫面板与 14d/7d 方向概率堆叠，消除用户首次点击时的 20~40s 冷建模等待
                get_precomputed_wyckoff_panel()
                sample_recs = next((v for v in grouped_w.values() if len(v) >= 60), None)
                if sample_recs:
                    predict_direction_signal(sample_recs, horizon=14)
                    predict_direction_signal(sample_recs, horizon=7)
                # 预热买入排行与周期对比缓存，确保切到「买入排行」即秒开（<50ms）
                hor_src = REAL_CSV_FILE if REAL_CSV_FILE.exists() else DEFAULT_DATA_FILE
                build_horizon_comparison(hor_src, limit=10, cost_model=sell_fee_only_model("buff"))
                build_real_buy_ranking(horizon=14, cost_model=sell_fee_only_model("buff"), focus="all", limit=800, include_withdraw=True)
                build_real_buy_ranking(horizon=7, cost_model=sell_fee_only_model("buff"), focus="all", limit=800, include_withdraw=True)
        except Exception:
            pass

    threading.Thread(target=_warmup_caches, name="server-warmup", daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), QuantRequestHandler)
    server.serve_forever()


if __name__ == "__main__":
    main()
