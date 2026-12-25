"""后台自动同步服务（Automatic SteamDT Real-Market Sync Worker）。

服务器启动时自动在后台守护线程中运行，并每 30 分钟（与 SteamDT K 线缓存周期对齐）
自动增量拉取真实市场最新行情，无缝注入「总览 / 方向雷达 / 模拟实盘 / AI 托管 / 误差追踪」：
  1. **快通道（日线 OHLC）**：优先同步 103 个高流动性标的的 365 日真实日线（`type=2`），
     体积小、速度快，每同步 10 个标的立即刷新面板缓存，前端无需手动刷新即可看到扩充；
  2. **补全通道（1 小时线微观结构）**：日线全部就绪后，再温和补齐缺失的 2,160 根 1 小时线；
  3. **基础目录自动更新**：`steamdt_base_items.json` 超过 23 小时自动刷新；
  4. **全程只读真实 SteamDT OpenAPI**：绝不制造假价格，失败自动跳过并保留上次真实缓存。
"""

from __future__ import annotations

import json
import threading
import time
from datetime import date, datetime, timezone
from typing import Any

from .auto_optimizer import (
    AUTO_OPT_INTERVAL_DAYS,
    get_active_direction_weights,
    get_auto_opt_schedule,
    run_optimization_cycle,
)
from .forecast_tracker import sync_two_week_retention
from .curve_microstructure import invalidate_panel_cache
from .real_data import export_real_dataset_csv, load_real_kline_dataset
from .steamdt import SNAPSHOT_FILE
from .steamdt_openapi import (
    load_base_items,
    load_item_hourly_kline,
    load_item_kline,
    openapi_configured,
)

SYNC_INTERVAL_SECONDS = 30 * 60

#: 100+ 高流动性全价位段代表性 CS2 饰品池（步枪 / AWP / M4 / 手枪 / 冲锋枪 / 刀皮 / 手套 / 武器箱）
CORE_LIQUID_ITEMS: tuple[str, ...] = (
    "'Blueberries' Buckshot | NSWC SEAL",
    "AK-47 | Aquamarine Revenge (Field-Tested)",
    "AK-47 | Asiimov (Battle-Scarred)",
    "AK-47 | Asiimov (Field-Tested)",
    "AK-47 | Asiimov (Minimal Wear)",
    "AK-47 | Bloodsport (Field-Tested)",
    "AK-47 | Bloodsport (Minimal Wear)",
    "AK-47 | Blue Laminate (Field-Tested)",
    "AK-47 | Cartel (Field-Tested)",
    "AK-47 | Case Hardened (Battle-Scarred)",
    "AK-47 | Case Hardened (Field-Tested)",
    "AK-47 | Elite Build (Field-Tested)",
    "AK-47 | Fire Serpent (Field-Tested)",
    "AK-47 | Frontside Misty (Field-Tested)",
    "AK-47 | Frontside Misty (Minimal Wear)",
    "AK-47 | Fuel Injector (Field-Tested)",
    "AK-47 | Fuel Injector (Minimal Wear)",
    "AK-47 | Gold Arabesque (Field-Tested)",
    "AK-47 | Head Shot (Field-Tested)",
    "AK-47 | Hydroponic (Field-Tested)",
    "AK-47 | Ice Coaled (Factory New)",
    "AK-47 | Ice Coaled (Field-Tested)",
    "AK-47 | Ice Coaled (Minimal Wear)",
    "AK-47 | Inheritance (Field-Tested)",
    "AK-47 | Inheritance (Minimal Wear)",
    "AK-47 | Jaguar (Field-Tested)",
    "AK-47 | Legion of Anubis (Field-Tested)",
    "AK-47 | Legion of Anubis (Minimal Wear)",
    "AK-47 | Neon Revolution (Field-Tested)",
    "AK-47 | Neon Rider (Field-Tested)",
    "AK-47 | Neon Rider (Minimal Wear)",
    "AK-47 | Nightwish (Field-Tested)",
    "AK-47 | Nightwish (Minimal Wear)",
    "AK-47 | Phantom Disruptor (Field-Tested)",
    "AK-47 | Phantom Disruptor (Minimal Wear)",
    "AK-47 | Point Disarray (Field-Tested)",
    "AK-47 | Rat Rod (Field-Tested)",
    "AK-47 | Red Laminate (Field-Tested)",
    "AK-47 | Redline (Field-Tested)",
    "AK-47 | Redline (Minimal Wear)",
    "AK-47 | Redline (Well-Worn)",
    "AK-47 | Slate (Battle-Scarred)",
    "AK-47 | Slate (Factory New)",
    "AK-47 | Slate (Field-Tested)",
    "AK-47 | Slate (Minimal Wear)",
    "AK-47 | The Empress (Field-Tested)",
    "AK-47 | The Empress (Minimal Wear)",
    "AK-47 | Vulcan (Field-Tested)",
    "AK-47 | Vulcan (Minimal Wear)",
    "AK-47 | Wasteland Rebel (Field-Tested)",
    "AK-47 | Wild Lotus (Field-Tested)",
    "AWP | Asiimov (Battle-Scarred)",
    "AWP | Asiimov (Field-Tested)",
    "AWP | Asiimov (Well-Worn)",
    "AWP | Atheris (Factory New)",
    "AWP | Atheris (Field-Tested)",
    "AWP | Atheris (Minimal Wear)",
    "AWP | BOOM (Minimal Wear)",
    "AWP | Capillary (Factory New)",
    "AWP | Chromatic Aberration (Field-Tested)",
    "AWP | Chromatic Aberration (Minimal Wear)",
    "AWP | Chrome Cannon (Field-Tested)",
    "AWP | Chrome Cannon (Minimal Wear)",
    "AWP | Containment Breach (Field-Tested)",
    "AWP | Containment Breach (Minimal Wear)",
    "AWP | Desert Hydra (Field-Tested)",
    "AWP | Dragon Lore (Field-Tested)",
    "AWP | Duality (Field-Tested)",
    "AWP | Electric Hive (Field-Tested)",
    "AWP | Exoskeleton (Field-Tested)",
    "AWP | Fade (Factory New)",
    "AWP | Fever Dream (Field-Tested)",
    "AWP | Fever Dream (Minimal Wear)",
    "AWP | Graphite (Factory New)",
    "AWP | Hyper Beast (Field-Tested)",
    "AWP | Hyper Beast (Minimal Wear)",
    "AWP | Lightning Strike (Factory New)",
    "AWP | Medusa (Field-Tested)",
    "AWP | Mortis (Field-Tested)",
    "AWP | Mortis (Minimal Wear)",
    "AWP | Neo-Noir (Field-Tested)",
    "AWP | Neo-Noir (Minimal Wear)",
    "AWP | Oni Taiji (Field-Tested)",
    "AWP | PAW (Factory New)",
    "AWP | Phobos (Factory New)",
    "AWP | Printstream (Factory New)",
    "AWP | Printstream (Field-Tested)",
    "AWP | Printstream (Minimal Wear)",
    "AWP | Redline (Field-Tested)",
    "AWP | Redline (Minimal Wear)",
    "AWP | Sun in Leo (Factory New)",
    "AWP | Wildfire (Field-Tested)",
    "AWP | Wildfire (Minimal Wear)",
    "CS20 Case",
    "CS:GO Weapon Case",
    "CS:GO Weapon Case 2",
    "CS:GO Weapon Case 3",
    "Chroma 2 Case",
    "Chroma 3 Case",
    "Chroma Case",
    "Clutch Case",
    "Cmdr. Mae 'Dead Cold' Jamison | SWAT",
    "Danger Zone Case",
    "Desert Eagle | Blaze (Factory New)",
    "Desert Eagle | Cobalt Disruption (Factory New)",
    "Desert Eagle | Code Red (Field-Tested)",
    "Desert Eagle | Code Red (Minimal Wear)",
    "Desert Eagle | Conspiracy (Factory New)",
    "Desert Eagle | Kumicho Dragon (Field-Tested)",
    "Desert Eagle | Kumicho Dragon (Minimal Wear)",
    "Desert Eagle | Light Rail (Field-Tested)",
    "Desert Eagle | Mecha Industries (Field-Tested)",
    "Desert Eagle | Ocean Drive (Field-Tested)",
    "Desert Eagle | Printstream (Field-Tested)",
    "Desert Eagle | Printstream (Minimal Wear)",
    "Dreams & Nightmares Case",
    "FAMAS | Commemoration (Field-Tested)",
    "Falchion Case",
    "Fever Case",
    "Five-SeveN | Angry Mob (Field-Tested)",
    "Five-SeveN | Fairy Tale (Field-Tested)",
    "Fracture Case",
    "Galil AR | Chatterbox (Battle-Scarred)",
    "Gallery Case",
    "Gamma 2 Case",
    "Gamma Case",
    "Glock-18 | Bullet Queen (Field-Tested)",
    "Glock-18 | Bullet Queen (Minimal Wear)",
    "Glock-18 | Fade (Factory New)",
    "Glock-18 | Gamma Doppler (Factory New)",
    "Glock-18 | Moonrise (Factory New)",
    "Glock-18 | Neo-Noir (Field-Tested)",
    "Glock-18 | Neo-Noir (Minimal Wear)",
    "Glock-18 | Vogue (Field-Tested)",
    "Glock-18 | Vogue (Minimal Wear)",
    "Glock-18 | Wasteland Rebel (Field-Tested)",
    "Glock-18 | Water Elemental (Factory New)",
    "Glock-18 | Water Elemental (Minimal Wear)",
    "Glove Case",
    "Horizon Case",
    "Huntsman Weapon Case",
    "Kilowatt Case",
    "Lt. Commander Ricksaw | NSWC SEAL",
    "M4A1-S | Atomic Alloy (Field-Tested)",
    "M4A1-S | Black Lotus (Field-Tested)",
    "M4A1-S | Black Lotus (Minimal Wear)",
    "M4A1-S | Blue Phosphor (Factory New)",
    "M4A1-S | Chantico's Fire (Field-Tested)",
    "M4A1-S | Chantico's Fire (Minimal Wear)",
    "M4A1-S | Control Panel (Field-Tested)",
    "M4A1-S | Cyrex (Field-Tested)",
    "M4A1-S | Decimator (Field-Tested)",
    "M4A1-S | Decimator (Minimal Wear)",
    "M4A1-S | Emphorosaur-S (Factory New)",
    "M4A1-S | Fizzy POP (Factory New)",
    "M4A1-S | Golden Coil (Field-Tested)",
    "M4A1-S | Guardian (Minimal Wear)",
    "M4A1-S | Hot Rod (Factory New)",
    "M4A1-S | Hyper Beast (Field-Tested)",
    "M4A1-S | Hyper Beast (Minimal Wear)",
    "M4A1-S | Leaded Glass (Field-Tested)",
    "M4A1-S | Mecha Industries (Field-Tested)",
    "M4A1-S | Mecha Industries (Minimal Wear)",
    "M4A1-S | Night Terror (Factory New)",
    "M4A1-S | Nightmare (Field-Tested)",
    "M4A1-S | Nightmare (Minimal Wear)",
    "M4A1-S | Player Two (Field-Tested)",
    "M4A1-S | Player Two (Minimal Wear)",
    "M4A1-S | Printstream (Field-Tested)",
    "M4A1-S | Printstream (Minimal Wear)",
    "M4A1-S | Vaporwave (Field-Tested)",
    "M4A4 | Asiimov (Field-Tested)",
    "M4A4 | Buzz Kill (Field-Tested)",
    "M4A4 | Cyber Security (Field-Tested)",
    "M4A4 | Desolate Space (Field-Tested)",
    "M4A4 | Desolate Space (Minimal Wear)",
    "M4A4 | Evil Daimyo (Factory New)",
    "M4A4 | Eye of Horus (Field-Tested)",
    "M4A4 | Hellfire (Field-Tested)",
    "M4A4 | In Living Color (Field-Tested)",
    "M4A4 | Magnesium (Factory New)",
    "M4A4 | Neo-Noir (Field-Tested)",
    "M4A4 | Neo-Noir (Minimal Wear)",
    "M4A4 | Royal Paladin (Field-Tested)",
    "M4A4 | Spider Lily (Field-Tested)",
    "M4A4 | Temukau (Field-Tested)",
    "M4A4 | Temukau (Minimal Wear)",
    "M4A4 | The Emperor (Battle-Scarred)",
    "M4A4 | The Emperor (Field-Tested)",
    "M4A4 | Tooth Fairy (Field-Tested)",
    "MAC-10 | Disco Tech (Field-Tested)",
    "MAC-10 | Neon Rider (Field-Tested)",
    "MP7 | Bloodsport (Field-Tested)",
    "MP7 | Whiteout (Battle-Scarred)",
    "MP7 | Whiteout (Factory New)",
    "MP7 | Whiteout (Minimal Wear)",
    "MP9 | Food Chain (Field-Tested)",
    "MP9 | Mount Fuji (Field-Tested)",
    "MP9 | Starlight Protector (Field-Tested)",
    "Number K | The Professionals",
    "Operation Breakout Weapon Case",
    "Operation Broken Fang Case",
    "Operation Hydra Case",
    "Operation Phoenix Weapon Case",
    "Operation Riptide Case",
    "Operation Vanguard Weapon Case",
    "Operation Wildfire Case",
    "P250 | Asiimov (Field-Tested)",
    "P250 | See Ya Later (Field-Tested)",
    "P90 | Asiimov (Field-Tested)",
    "P90 | Asiimov (Minimal Wear)",
    "Prisma 2 Case",
    "Prisma Case",
    "Recoil Case",
    "Revolution Case",
    "Revolver Case",
    "SSG 08 | Blood in the Water (Minimal Wear)",
    "SSG 08 | Dragonfire (Field-Tested)",
    "SSG 08 | Turbo Peek (Field-Tested)",
    "Shadow Case",
    "Shattered Web Case",
    "Sir Bloody Loudmouth Darryl | The Professionals",
    "Sir Bloody Miami Darryl | The Professionals",
    "Snakebite Case",
    "Special Agent Ava | FBI",
    "Spectrum 2 Case",
    "Spectrum Case",
    "Tec-9 | Fuel Injector (Field-Tested)",
    "UMP-45 | Primal Saber (Field-Tested)",
    "USP-S | Black Lotus (Minimal Wear)",
    "USP-S | Cortex (Field-Tested)",
    "USP-S | Cortex (Minimal Wear)",
    "USP-S | Cyrex (Field-Tested)",
    "USP-S | Cyrex (Minimal Wear)",
    "USP-S | Jawbreaker (Field-Tested)",
    "USP-S | Jawbreaker (Minimal Wear)",
    "USP-S | Kill Confirmed (Field-Tested)",
    "USP-S | Kill Confirmed (Minimal Wear)",
    "USP-S | Monster Mashup (Field-Tested)",
    "USP-S | Neo-Noir (Field-Tested)",
    "USP-S | Neo-Noir (Minimal Wear)",
    "USP-S | Orion (Factory New)",
    "USP-S | Printstream (Field-Tested)",
    "USP-S | Printstream (Minimal Wear)",
    "USP-S | The Traitor (Field-Tested)",
    "USP-S | The Traitor (Minimal Wear)",
    "USP-S | Ticket to Hell (Factory New)",
    "USP-S | Ticket to Hell (Minimal Wear)",
    "USP-S | Whiteout (Factory New)",
    "USP-S | Whiteout (Minimal Wear)",
    "★ Bayonet | Doppler (Factory New)",
    "★ Bayonet | Fade (Factory New)",
    "★ Bayonet | Tiger Tooth (Factory New)",
    "★ Butterfly Knife | Autotronic (Field-Tested)",
    "★ Butterfly Knife | Doppler (Factory New)",
    "★ Butterfly Knife | Fade (Factory New)",
    "★ Butterfly Knife | Lore (Field-Tested)",
    "★ Butterfly Knife | Slaughter (Factory New)",
    "★ Butterfly Knife | Tiger Tooth (Factory New)",
    "★ Classic Knife | Fade (Factory New)",
    "★ Driver Gloves | Black Tie (Field-Tested)",
    "★ Driver Gloves | Imperial Plaid (Field-Tested)",
    "★ Driver Gloves | King Snake (Field-Tested)",
    "★ Driver Gloves | Snow Leopard (Field-Tested)",
    "★ Flip Knife | Doppler (Factory New)",
    "★ Flip Knife | Fade (Factory New)",
    "★ Hand Wraps | Cobalt Skulls (Field-Tested)",
    "★ Hand Wraps | Slaughter (Field-Tested)",
    "★ Huntsman Knife | Doppler (Factory New)",
    "★ Karambit | Autotronic (Field-Tested)",
    "★ Karambit | Doppler (Factory New)",
    "★ Karambit | Fade (Factory New)",
    "★ Karambit | Lore (Field-Tested)",
    "★ Karambit | Slaughter (Factory New)",
    "★ Karambit | Tiger Tooth (Factory New)",
    "★ M9 Bayonet | Autotronic (Field-Tested)",
    "★ M9 Bayonet | Doppler (Factory New)",
    "★ M9 Bayonet | Fade (Factory New)",
    "★ M9 Bayonet | Lore (Field-Tested)",
    "★ M9 Bayonet | Slaughter (Factory New)",
    "★ M9 Bayonet | Tiger Tooth (Factory New)",
    "★ Moto Gloves | Cool Mint (Field-Tested)",
    "★ Moto Gloves | Spearmint (Field-Tested)",
    "★ Nomad Knife | Fade (Factory New)",
    "★ Skeleton Knife | Crimson Web (Field-Tested)",
    "★ Skeleton Knife | Fade (Factory New)",
    "★ Skeleton Knife | Slaughter (Factory New)",
    "★ Specialist Gloves | Crimson Kimono (Field-Tested)",
    "★ Specialist Gloves | Emerald Web (Field-Tested)",
    "★ Specialist Gloves | Fade (Field-Tested)",
    "★ Specialist Gloves | Marble Fade (Field-Tested)",
    "★ Sport Gloves | Amphibious (Field-Tested)",
    "★ Sport Gloves | Hedge Maze (Field-Tested)",
    "★ Sport Gloves | Nocts (Field-Tested)",
    "★ Sport Gloves | Omega (Field-Tested)",
    "★ Sport Gloves | Pandora's Box (Field-Tested)",
    "★ Sport Gloves | Scarlet Shamagh (Field-Tested)",
    "★ Sport Gloves | Slingshot (Field-Tested)",
    "★ Sport Gloves | Vice (Field-Tested)",
    "★ Stiletto Knife | Doppler (Factory New)",
    "★ Stiletto Knife | Fade (Factory New)",
    "★ Stiletto Knife | Tiger Tooth (Factory New)",
    "★ Talon Knife | Doppler (Factory New)",
    "★ Talon Knife | Fade (Factory New)",
    "★ Talon Knife | Tiger Tooth (Factory New)",
    "★ Ursus Knife | Doppler (Factory New)",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _target_items() -> list[str]:
    seen: set[str] = set()
    if SNAPSHOT_FILE.exists():
        try:
            with SNAPSHOT_FILE.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    mhn = str(row.get("market_hash_name") or row.get("item_id") or "").strip()
                    if mhn:
                        seen.add(mhn)
        except OSError:
            pass
    for iid in CORE_LIQUID_ITEMS:
        seen.add(iid)
    return sorted(seen)


_LOCK = threading.Lock()
_STOP_EVENT = threading.Event()
_THREAD: threading.Thread | None = None
_STATE: dict[str, Any] = {
    "enabled": False,
    "running": False,
    "phase": "idle",
    "done": 0,
    "total": 0,
    "pool_count": 0,
    "synced_today": 0,
    "hourly_backfilled": 0,
    "failed": 0,
    "current_item": "",
    "last_sync_at": None,
    "last_opt_at": None,
    "last_opt_version": None,
    "last_opt_status": "idle",
    "direction_weights": {"lr": 0.45, "hgb": 0.30, "et": 0.25},
    "trade_feedback_samples": 0,
    "last_error": None,
    "interval_seconds": SYNC_INTERVAL_SECONDS,
    "next_run_epoch": 0.0,
}


def get_sync_status() -> dict[str, Any]:
    with _LOCK:
        snap = dict(_STATE)
    nxt = float(snap.pop("next_run_epoch", 0.0) or 0.0)
    snap["next_sync_in_sec"] = max(0, int(nxt - time.time())) if nxt > 0 else 0
    return snap


def _run_one_cycle(*, include_hourly: bool = True) -> None:
    if not openapi_configured():
        with _LOCK:
            _STATE.update({"enabled": False, "running": False, "phase": "no_api_key", "last_error": "未配置 STEAMDT_API_KEY"})
        return

    with _LOCK:
        if _STATE["running"]:
            return
        _STATE.update({"enabled": True, "running": True, "phase": "daily", "done": 0, "failed": 0, "last_error": None})

    try:
        # 1) 目录过期则自动刷新
        try:
            load_base_items(refresh=False)
        except Exception:
            pass

        targets = _target_items()
        existing_grouped, summaries = load_real_kline_dataset()
        today_iso = date.today().isoformat()
        with _LOCK:
            _STATE["total"] = len(targets)
            _STATE["pool_count"] = len(existing_grouped)

        # 2) 快通道：优先同步缺失或未更新至今日的 365 日真实日线 OHLC
        updated_daily = 0
        failed_daily = 0
        for idx, item in enumerate(targets, start=1):
            if _STOP_EVENT.is_set():
                return
            with _LOCK:
                _STATE["done"] = idx
                _STATE["current_item"] = item
            recs = existing_grouped.get(item)
            if recs and len(recs) >= 300 and recs[-1].date.isoformat() >= today_iso:
                continue
            try:
                rows = load_item_kline(item, kline_type=2, refresh=False)
                if rows:
                    updated_daily += 1
                    # 每 10 个新标的立即刷新缓存，让所有页面实时可用
                    if updated_daily % 10 == 0:
                        invalidate_panel_cache()
                        g_now, _ = load_real_kline_dataset()
                        with _LOCK:
                            _STATE["pool_count"] = len(g_now)
            except Exception as exc:
                failed_daily += 1
                with _LOCK:
                    _STATE["failed"] = failed_daily
                    _STATE["last_error"] = f"{item}: {str(exc)[:120]}"
            time.sleep(0.25)

        invalidate_panel_cache()
        if updated_daily > 0:
            export_real_dataset_csv()

        # 3) 补全通道：温和补齐缺失 1 小时线微观结构（每次最多 25 个，避免长期占线）
        hourly_done = 0
        if include_hourly and not _STOP_EVENT.is_set():
            with _LOCK:
                _STATE["phase"] = "hourly"
            _, summaries = load_real_kline_dataset()
            missing_hourly = [s.item_id for s in summaries if not s.has_hourly_micro][:40]
            for item in missing_hourly:
                if _STOP_EVENT.is_set():
                    return
                with _LOCK:
                    _STATE["current_item"] = item
                try:
                    bars = load_item_hourly_kline(item, refresh=False)
                    if bars:
                        hourly_done += 1
                except Exception:
                    pass
                time.sleep(0.35)
            if hourly_done > 0:
                invalidate_panel_cache()
                export_real_dataset_csv()

        # 4) 每 2 周（14 天）自动执行一次递归自优化：平日仅同步 14 天滚动保留库，满 14 天才更新参数权重以防噪声过拟合
        opt_meta: dict[str, Any] = {}
        if not _STOP_EVENT.is_set():
            try:
                sync_two_week_retention(retention_days=AUTO_OPT_INTERVAL_DAYS, prefer_real=True)
            except Exception:
                pass
            sched = get_auto_opt_schedule("real")
            opt_meta["auto_opt_schedule"] = sched
            if sched.get("due"):
                with _LOCK:
                    _STATE["phase"] = "optimizing"
                    _STATE["current_item"] = ""
                try:
                    opt_res = run_optimization_cycle(source_bucket="real", retention_days=AUTO_OPT_INTERVAL_DAYS)
                    st_b = opt_res.get("state") if isinstance(opt_res, dict) else None
                    tf = (st_b or {}).get("trade_feedback") or {}
                    opt_meta = {
                        "last_opt_at": _now_iso(),
                        "last_opt_version": opt_res.get("version") or (st_b or {}).get("version"),
                        "last_opt_status": (st_b or {}).get("gate_status") or ("ok" if opt_res.get("ok") else "skipped"),
                        "direction_weights": (st_b or {}).get("direction_weights") or get_active_direction_weights("real"),
                        "trade_feedback_samples": int(tf.get("sample_count") or 0),
                        "auto_opt_schedule": get_auto_opt_schedule("real"),
                    }
                except Exception as opt_exc:
                    opt_meta["last_opt_status"] = f"error: {str(opt_exc)[:80]}"
            else:
                opt_meta["last_opt_status"] = f"scheduled ({sched.get('remaining_label')})"

        _, final_summaries = load_real_kline_dataset()
        synced_today = sum(1 for s in final_summaries if s.last_date and s.last_date >= today_iso)
        with _LOCK:
            _STATE.update(
                {
                    "running": False,
                    "phase": "idle",
                    "current_item": "",
                    "pool_count": len(final_summaries),
                    "synced_today": synced_today,
                    "hourly_backfilled": hourly_done,
                    "last_sync_at": _now_iso(),
                    "next_run_epoch": time.time() + SYNC_INTERVAL_SECONDS,
                    **opt_meta,
                }
            )
    except Exception as exc:
        with _LOCK:
            _STATE.update(
                {
                    "running": False,
                    "phase": "error",
                    "current_item": "",
                    "last_error": str(exc)[:200],
                    "next_run_epoch": time.time() + 300,
                }
            )


def trigger_sync_async(*, include_hourly: bool = True) -> dict[str, Any]:
    """立即在后台触发一次自动增量同步（若已在运行则直接返回当前进度）。"""
    with _LOCK:
        if _STATE["running"]:
            return get_sync_status()
    t = threading.Thread(
        target=_run_one_cycle,
        kwargs={"include_hourly": include_hourly},
        name="steamdt-sync-now",
        daemon=True,
    )
    t.start()
    return get_sync_status()


def _loop() -> None:
    # 启动后稍等 2 秒让 HTTP 服务先绑定端口，再开始自动增量同步
    if _STOP_EVENT.wait(2.0):
        return
    while not _STOP_EVENT.is_set():
        _run_one_cycle(include_hourly=True)
        if _STOP_EVENT.wait(SYNC_INTERVAL_SECONDS):
            return


def start_auto_sync_worker() -> None:
    """启动全局单例后台自动同步线程（幂等）。"""
    global _THREAD
    if _THREAD is not None and _THREAD.is_alive():
        return
    _STOP_EVENT.clear()
    with _LOCK:
        _STATE["enabled"] = openapi_configured()
        try:
            _, summaries = load_real_kline_dataset()
            _STATE["pool_count"] = len(summaries)
            today_iso = date.today().isoformat()
            _STATE["synced_today"] = sum(1 for s in summaries if s.last_date and s.last_date >= today_iso)
        except Exception:
            pass
    _THREAD = threading.Thread(target=_loop, name="steamdt-auto-sync", daemon=True)
    _THREAD.start()
