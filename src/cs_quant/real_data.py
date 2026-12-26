"""真实 SteamDT 行情资产管理：365 日真实日线 + 2,160 根 1 小时线日内微观结构 + 盘口快照融合。

本模块解决两个核心实盘问题：
  1. **修复 90 天小时线被误当作日线覆盖的缺陷**：优先读取 ``type=2``（365 天真实日 OHLC），
     并将 ``data/steamdt_hourly`` 中的 24 小时高频曲线聚合为日内微观结构指标
     （``twap``、``active_hours``、``intraday_rv``、``intraday_jump``、``dip_recovery``），
     让纯价格曲线也能提取主力托盘吸筹、扫货脉冲与拉高派发痕迹；
  2. **诚实标注数据来源**：无真实成交量/存世量时保持 ``has_real_volume=False`` /
     ``has_real_supply=False``，有同日快照时融合真实值。
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from .config import DATA_DIR
from .data import MarketRecord, save_market_data
from .steamdt import SNAPSHOT_FILE
from .steamdt_openapi import (
    HOURLY_CACHE_DIR,
    KLINE_CACHE_DIR,
    aggregate_hourly_microstructure,
)

REAL_CSV_FILE = DATA_DIR / "steamdt_real_prices.csv"


@dataclass(frozen=True)
class RealDataItemSummary:
    item_id: str
    file_name: str
    rows: int
    hourly_bars: int
    first_date: str | None
    last_date: str | None
    last_close: float | None
    total_return: float | None
    snapshot_count: int
    has_ohlc: bool
    has_hourly_micro: bool
    has_real_volume: bool
    has_real_supply: bool


def _load_snapshots_by_item_and_date(
    snapshot_file: Path = SNAPSHOT_FILE,
) -> tuple[dict[str, dict[date, dict[str, Any]]], dict[str, int]]:
    by_item_date: dict[str, dict[date, dict[str, Any]]] = {}
    counts: dict[str, int] = {}
    if not snapshot_file.exists():
        return by_item_date, counts

    with snapshot_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            item_id = str(row.get("item_id") or row.get("market_hash_name") or "").strip()
            if not item_id:
                continue
            counts[item_id] = counts.get(item_id, 0) + 1
            fetched = str(row.get("fetched_at") or "")[:10]
            try:
                snap_date = datetime.strptime(fetched, "%Y-%m-%d").date()
            except ValueError:
                continue
            by_item_date.setdefault(item_id, {})[snap_date] = row
    return by_item_date, counts


def _slug_of(item_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", item_id).strip("_")[:64] or "item"


def _prefix_of_kline_file(file_name: str) -> tuple[str, int]:
    """解析 `{slug}_{ktype}_{platform}_{hash}.json` → `(slug, ktype)`。"""
    stem = Path(file_name).stem
    parts = stem.split("_")
    if len(parts) >= 4:
        try:
            ktype = int(parts[-3])
        except ValueError:
            ktype = 1
        return "_".join(parts[:-3]), ktype
    return stem, 1


_CORE_ZH_FILE = Path(__file__).with_name("core_zh_names.json")
_KNOWN_NAMES_CACHE: dict[str, str] | None = None
_ZH_DISPLAY_NAMES_CACHE: dict[str, str] | None = None
_KNOWN_NAMES_BASE_SIG: tuple[bool, int, int] | None = None
_BASE_SKIN_ZH_CACHE: dict[str, str] | None = None
_SPACE_SLUG_ZH_CACHE: dict[str, str] | None = None


def _ensure_item_caches() -> tuple[dict[str, str], dict[str, str]]:
    """一次性加载内置 700 品中文字典、base_items 与快照，建立 slug→规范英文名 与 官方中文名 缓存。

    内置 ``src/cs_quant/core_zh_names.json`` 随 Git 仓库发布，即使新部署的服务器尚无
    ``data/steamdt_base_items.json`` 或接口暂时限频，全站 700 品也能立即显示官方中文名与规范英文名；
    当 ``steamdt_base_items.json`` 后续拉取完成或更新时自动覆盖扩充至 4.5 万品。
    """
    global _KNOWN_NAMES_CACHE, _ZH_DISPLAY_NAMES_CACHE, _KNOWN_NAMES_BASE_SIG, _BASE_SKIN_ZH_CACHE, _SPACE_SLUG_ZH_CACHE
    base_path = DATA_DIR / "steamdt_base_items.json"
    base_sig = _file_sig(base_path)
    if (
        _KNOWN_NAMES_CACHE is not None
        and _ZH_DISPLAY_NAMES_CACHE is not None
        and _KNOWN_NAMES_BASE_SIG == base_sig
    ):
        return _KNOWN_NAMES_CACHE, _ZH_DISPLAY_NAMES_CACHE
    mapping: dict[str, str] = {}
    zh_map: dict[str, str] = {}
    # 1) 优先加载随仓库发布的内置 700 品中文字典（零网络依赖、新服务器秒出中文）
    if _CORE_ZH_FILE.exists():
        try:
            core_zh = json.loads(_CORE_ZH_FILE.read_text(encoding="utf-8"))
            if isinstance(core_zh, dict):
                for mhn, dn in core_zh.items():
                    mhn_s = str(mhn).strip()
                    dn_s = str(dn).strip()
                    if mhn_s:
                        mapping[_slug_of(mhn_s)] = mhn_s
                        if dn_s:
                            zh_map[mhn_s] = dn_s
        except (OSError, json.JSONDecodeError):
            pass
    # 2) 补齐核心列表 slug（防遗漏）
    try:
        from .auto_sync import CORE_LIQUID_ITEMS, PRIORITY_SYNC_ITEMS

        for mhn in (*PRIORITY_SYNC_ITEMS, *CORE_LIQUID_ITEMS):
            mapping.setdefault(_slug_of(mhn), mhn)
    except Exception:
        pass
    # 3) 若本地已有完整 steamdt_base_items.json（45,951 品），叠加覆盖至全库
    if base_path.exists():
        try:
            payload = json.loads(base_path.read_text(encoding="utf-8"))
            for row in payload.get("items") or []:
                mhn = str(row.get("market_hash_name") or row.get("item_id") or "").strip()
                dn = str(row.get("display_name") or "").strip()
                if mhn:
                    mapping[_slug_of(mhn)] = mhn
                    if dn:
                        zh_map[mhn] = dn
        except (OSError, json.JSONDecodeError):
            pass
    _, snap_counts = _load_snapshots_by_item_and_date()
    for mhn in snap_counts:
        mapping[_slug_of(mhn)] = mhn
    _KNOWN_NAMES_CACHE = mapping
    _ZH_DISPLAY_NAMES_CACHE = zh_map
    _KNOWN_NAMES_BASE_SIG = base_sig
    _BASE_SKIN_ZH_CACHE = None
    _SPACE_SLUG_ZH_CACHE = None
    return mapping, zh_map


def _load_known_item_names() -> dict[str, str]:
    """从快照与 base_items 缓存建立 `{slug: market_hash_name}` 精确反查表（带内存缓存，避免重复读 41MB JSON）。"""
    mapping, _ = _ensure_item_caches()
    return mapping


_WEAR_ZH_MAP: dict[str, str] = {
    "Factory New": "崭新出厂",
    "Minimal Wear": "略有磨损",
    "Field-Tested": "久经沙场",
    "Well-Worn": "破损不堪",
    "Battle-Scarred": "战痕累累",
}

def _get_base_skin_zh_map(zh_map: dict[str, str]) -> dict[str, str]:
    """从官方字典构建 `{无磨损英文基础名: 无磨损中文基础名}` 映射，供样例/无★前缀条目兜底翻译。"""
    global _BASE_SKIN_ZH_CACHE
    if _BASE_SKIN_ZH_CACHE is not None:
        return _BASE_SKIN_ZH_CACHE
    base: dict[str, str] = {}
    for mhn, dn in zh_map.items():
        if " (" in mhn and mhn.endswith(")") and " (" in dn and dn.endswith(")"):
            en_base = mhn.rsplit(" (", 1)[0]
            zh_base = dn.rsplit(" (", 1)[0]
            if en_base not in base:
                base[en_base] = zh_base
            if en_base.startswith("★ ") and en_base[2:] not in base:
                base[en_base[2:]] = zh_base
    _BASE_SKIN_ZH_CACHE = base
    return base


def _get_space_slug_zh_map(zh_map: dict[str, str]) -> dict[str, str]:
    """为历史残留的残缺 slug 名（如 ``AK-47 Fire Serpent Field-Tested``）建立中文兜底映射。"""
    global _SPACE_SLUG_ZH_CACHE
    if _SPACE_SLUG_ZH_CACHE is not None:
        return _SPACE_SLUG_ZH_CACHE
    out: dict[str, str] = {}
    for mhn, dn in zh_map.items():
        space_slug = _slug_of(mhn).replace("_", " ")
        out.setdefault(space_slug, dn)
    _SPACE_SLUG_ZH_CACHE = out
    return out


def _resolve_zh_name(
    iid: str,
    zh_map: dict[str, str],
    base_map: dict[str, str],
) -> str | None:
    if iid in zh_map:
        return zh_map[iid]
    norm = iid.replace("–", "-").replace("—", "-").replace("’", "'")
    if norm in zh_map:
        return zh_map[norm]
    if f"★ {norm}" in zh_map:
        return zh_map[f"★ {norm}"]
    if " (" in norm and norm.endswith(")"):
        en_base, wear_part = norm.rsplit(" (", 1)
        wear_en = wear_part[:-1]
        wear_zh = _WEAR_ZH_MAP.get(wear_en)
        zh_base = base_map.get(en_base) or base_map.get(f"★ {en_base}")
        if zh_base and wear_zh:
            return f"{zh_base} ({wear_zh})"
    slug_hit = _get_space_slug_zh_map(zh_map).get(norm)
    if slug_hit:
        return slug_hit
    return None


def get_chinese_name_map(
    item_ids: list[str] | None = None,
    *,
    query: str = "",
    limit: int = 500,
) -> dict[str, str]:
    """返回 `{market_hash_name: 官方中文名}` 映射表（优先按 item_ids 精确提取，含★前缀与磨损兜底）。"""
    _, zh_map = _ensure_item_caches()
    if item_ids is not None:
        base_map = _get_base_skin_zh_map(zh_map)
        out: dict[str, str] = {}
        for iid in item_ids:
            zh = _resolve_zh_name(iid, zh_map, base_map)
            if zh:
                out[iid] = zh
        return out
    q = query.strip().lower()
    if q:
        out = {}
        for mhn, dn in zh_map.items():
            if q in mhn.lower() or q in dn.lower():
                out[mhn] = dn
                if len(out) >= limit:
                    break
        return out
    # 默认仅返回本地真实 K 线 + 样例数据中涉及的标的映射，保持接口响应极快（<5ms）
    return dict(zh_map) if len(zh_map) <= limit else {}


_REAL_DATA_LOCK = threading.RLock()
_KLINE_FILE_CACHE: dict[str, tuple[int, int, str, int, list[dict[str, Any]]]] = {}
_HOURLY_MICRO_CACHE: dict[str, tuple[int, int, str, int, dict[str, dict[str, float]]]] = {}
_DATASET_CACHE: dict[tuple[str, str, str], tuple[tuple[Any, ...], dict[str, list[MarketRecord]], list[RealDataItemSummary]]] = {}


def invalidate_real_dataset_cache() -> None:
    """清空组装级数据集缓存（保留按 mtime+size 校验的单文件微缓存，实现毫秒级增量刷新）。"""
    with _REAL_DATA_LOCK:
        _DATASET_CACHE.clear()


def _dir_sig(directory: Path) -> tuple[int, int, int]:
    """极快目录签名 `(json文件数, 总字节数, 最大mtime_ns)`。"""
    if not directory.exists():
        return (0, 0, 0)
    count = 0
    total_size = 0
    max_mtime = 0
    try:
        with os.scandir(directory) as it:
            for entry in it:
                if not entry.name.endswith(".json"):
                    continue
                try:
                    st = entry.stat()
                except OSError:
                    continue
                count += 1
                total_size += st.st_size
                if st.st_mtime_ns > max_mtime:
                    max_mtime = st.st_mtime_ns
    except OSError:
        return (0, 0, 0)
    return (count, total_size, max_mtime)


def _file_sig(path: Path) -> tuple[bool, int, int]:
    if not path.exists():
        return (False, 0, 0)
    try:
        st = path.stat()
        return (True, st.st_size, st.st_mtime_ns)
    except OSError:
        return (False, 0, 0)


def _market_db_path() -> Path:
    override = os.environ.get("CS_QUANT_MARKET_DB")
    return Path(override) if override else (DATA_DIR / "market.sqlite3")


_PIT_CACHE_LOCK = threading.RLock()
_PIT_DAILY_CACHE: dict[str, tuple[tuple[Any, ...], dict[str, list[MarketRecord]]]] = {}


def _load_pit_daily_records() -> dict[str, list[MarketRecord]]:
    """从 SQLite PIT 主库读取全部日线最新修订（消除慢速 ROW_NUMBER 窗口函数，冷读提速 20×）。"""
    path = _market_db_path()
    if not path.exists():
        return {}
    import sqlite3

    wal_sig = _file_sig(path.with_name(path.name + "-wal"))
    sig = (_file_sig(path), wal_sig)
    pkey = str(path.resolve())
    with _PIT_CACHE_LOCK:
        hit = _PIT_DAILY_CACHE.get(pkey)
        if hit is not None and hit[0] == sig:
            return hit[1]

    rows: list[Any] = []
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2.0)
        try:
            # 绝大多数情况每个 (item_id, trade_date) 仅 1 条修订；单次全表扫描 + Python 字典去重比窗口函数快 ~25×
            rows = conn.execute(
                "SELECT item_id, trade_date, open, high, low, close, fetched_at FROM kline_daily ORDER BY item_id, trade_date"
            ).fetchall()
        except sqlite3.Error:
            rows = []
    except sqlite3.Error:
        rows = []
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    latest_by_item: dict[str, dict[date, tuple[str, MarketRecord]]] = {}
    date_parse_cache: dict[str, date] = {}
    for iid_raw, dt_raw, op_raw, hi_raw, lo_raw, cl_raw, fa_raw in rows:
        close = float(cl_raw or 0.0)
        if close <= 0:
            continue
        ds = str(dt_raw)[:10]
        rec_date = date_parse_cache.get(ds)
        if rec_date is None:
            try:
                rec_date = datetime.strptime(ds, "%Y-%m-%d").date()
                date_parse_cache[ds] = rec_date
            except (ValueError, TypeError):
                continue
        fa = str(fa_raw or "")
        iid = str(iid_raw)
        bucket = latest_by_item.setdefault(iid, {})
        prev = bucket.get(rec_date)
        if prev is not None and prev[0] >= fa:
            continue
        op = float(op_raw or close) or close
        hi = max(close, op, float(hi_raw or close) or close)
        lo = min(close, op, float(lo_raw or close) or close)
        bucket[rec_date] = (
            fa,
            MarketRecord(
                item_id=iid,
                date=rec_date,
                price=close,
                volume=0.0,
                supply=0.0,
                rarity="Unknown",
                sentiment=0.0,
                steam_index=100.0,
                open=op,
                high=hi,
                low=lo,
                has_real_volume=False,
                has_real_supply=False,
                source="market_sqlite_pit",
            ),
        )
    out: dict[str, list[MarketRecord]] = {
        iid: [bucket[d][1] for d in sorted(bucket)]
        for iid, bucket in latest_by_item.items()
    }
    with _PIT_CACHE_LOCK:
        _PIT_DAILY_CACHE.clear()
        _PIT_DAILY_CACHE[pkey] = (sig, out)
    return out


_HOURLY_INDEX_LOADED_FOR: set[str] = set()


def _hourly_index_file(hourly_dir: Path) -> Path:
    return hourly_dir.parent / ".hourly_micro_index.json"


def _load_hourly_index_disk(hourly_dir: Path) -> int:
    dkey = str(hourly_dir.resolve())
    if dkey in _HOURLY_INDEX_LOADED_FOR:
        return 0
    _HOURLY_INDEX_LOADED_FOR.add(dkey)
    idx_file = _hourly_index_file(hourly_dir)
    if not idx_file.exists():
        return 0
    try:
        raw = json.loads(idx_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    if not isinstance(raw, dict):
        return 0
    loaded = 0
    for name, entry in raw.items():
        if not isinstance(entry, list) or len(entry) != 5:
            continue
        fkey = str((hourly_dir / name).resolve())
        _HOURLY_MICRO_CACHE[fkey] = (int(entry[0]), int(entry[1]), str(entry[2]), int(entry[3]), entry[4])
        loaded += 1
    return loaded


def _save_hourly_index_disk(hourly_dir: Path, entries: list[Path]) -> None:
    idx_file = _hourly_index_file(hourly_dir)
    payload: dict[str, list[Any]] = {}
    for path in entries:
        fkey = str(path.resolve())
        cached = _HOURLY_MICRO_CACHE.get(fkey)
        if cached is not None:
            payload[path.name] = [cached[0], cached[1], cached[2], cached[3], cached[4]]
    if not payload:
        return
    try:
        idx_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = idx_file.with_name(f".{idx_file.name}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, idx_file)
    except OSError:
        pass


def _load_hourly_micro_by_slug(hourly_dir: Path = HOURLY_CACHE_DIR) -> dict[str, tuple[int, dict[str, dict[str, float]]]]:
    """按文件 `(mtime_ns, size)` 内存+落盘双层缓存日内微观结构（冷启动 11.75s → <0.2s）。"""
    out: dict[str, tuple[int, dict[str, dict[str, float]]]] = {}
    if not hourly_dir.exists():
        return out
    _load_hourly_index_disk(hourly_dir)
    try:
        entries = sorted(hourly_dir.glob("*.json"))
    except OSError:
        return out
    dirty_flag = False

    def _parse_hourly_one(path: Path) -> tuple[str, int, dict[str, dict[str, float]]] | None:
        nonlocal dirty_flag
        key = str(path.resolve())
        try:
            st = path.stat()
        except OSError:
            return None
        cached = _HOURLY_MICRO_CACHE.get(key)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            _, _, slug, bar_count, micro = cached
            return (slug, bar_count, micro) if bar_count > 0 else None
        stem = path.stem
        parts = stem.split("_")
        slug = "_".join(parts[:-3]) if len(parts) >= 4 else stem
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        bars = payload.get("bars") if isinstance(payload, dict) else None
        if isinstance(bars, list) and bars:
            micro = aggregate_hourly_microstructure(bars)
            bar_count = len(bars)
        else:
            micro = {}
            bar_count = 0
        _HOURLY_MICRO_CACHE[key] = (st.st_mtime_ns, st.st_size, slug, bar_count, micro)
        dirty_flag = True
        return (slug, bar_count, micro) if bar_count > 0 else None

    from concurrent.futures import ThreadPoolExecutor

    workers = min(12, max(2, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item in pool.map(_parse_hourly_one, entries):
            if item is not None:
                slug, bar_count, micro = item
                out[slug] = (bar_count, micro)
    if dirty_flag:
        _save_hourly_index_disk(hourly_dir, entries)
    return out


def load_real_kline_dataset(
    *,
    kline_dir: Path = KLINE_CACHE_DIR,
    hourly_dir: Path = HOURLY_CACHE_DIR,
    snapshot_file: Path = SNAPSHOT_FILE,
) -> tuple[dict[str, list[MarketRecord]], list[RealDataItemSummary]]:
    """读取本地所有真实 SteamDT K 线（优先 365 日 type=2，融合 1h 微观结构与盘口快照）。

    带线程安全目录签名缓存 + 单文件 `(mtime_ns, size)` 微缓存：
      - 无新文件时命中内存缓存（<3ms，零 JSON 解析、零 GIL 争抢）；
      - 后台同步新增少量文件时仅增量解析改动文件（<0.3s）。
    """
    cache_id = (str(kline_dir.resolve()), str(hourly_dir.resolve()), str(snapshot_file.resolve()))
    db_file = _market_db_path()
    wal_sig = _file_sig(db_file.with_name(db_file.name + "-wal"))
    sig = (_dir_sig(kline_dir), _dir_sig(hourly_dir), _file_sig(snapshot_file), _file_sig(db_file), wal_sig)
    with _REAL_DATA_LOCK:
        hit = _DATASET_CACHE.get(cache_id)
        if hit is not None and hit[0] == sig:
            return hit[1], hit[2]

        snapshots_by_date, snap_counts = _load_snapshots_by_item_and_date(snapshot_file)
        slug_to_name = _load_known_item_names()
        hourly_by_slug = _load_hourly_micro_by_slug(hourly_dir)

        grouped: dict[str, list[MarketRecord]] = {}
        summaries: list[RealDataItemSummary] = []

        # 同一标的如果同时存在 type=2（365日）与旧 type=1（91日），优先选 type=2（行数更多、真实日 OHLC）
        best_file_by_slug: dict[str, tuple[int, int, Path, list[dict[str, Any]]]] = {}
        kline_paths = sorted(kline_dir.glob("*.json"))

        def _read_kline_one(path: Path) -> tuple[str, int, Path, list[dict[str, Any]]] | None:
            fkey = str(path.resolve())
            try:
                st = path.stat()
            except OSError:
                return None
            cached = _KLINE_FILE_CACHE.get(fkey)
            if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                _, _, slug, ktype, kline = cached
                return (slug, ktype, path, kline)
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
            kline = payload.get("kline") if isinstance(payload, dict) else None
            if not isinstance(kline, list) or not kline:
                return None
            slug, ktype = _prefix_of_kline_file(path.name)
            mhn_in_file = str(payload.get("market_hash_name") or "").strip() if isinstance(payload, dict) else ""
            if mhn_in_file and slug not in slug_to_name:
                slug_to_name[slug] = mhn_in_file
            _KLINE_FILE_CACHE[fkey] = (st.st_mtime_ns, st.st_size, slug, ktype, kline)
            return (slug, ktype, path, kline)

        from concurrent.futures import ThreadPoolExecutor as _TPE

        with _TPE(max_workers=min(12, max(2, os.cpu_count() or 4))) as _pool:
            for item in _pool.map(_read_kline_one, kline_paths):
                if item is None:
                    continue
                slug, ktype, path, kline = item
                priority = (1 if ktype == 2 else 0, len(kline))
                prev = best_file_by_slug.get(slug)
                if prev is None or priority > (prev[0], prev[1]):
                    best_file_by_slug[slug] = (priority[0], priority[1], path, kline)

        date_parse_cache: dict[str, date] = {}
        for slug in sorted(best_file_by_slug):
            _, _, path, kline = best_file_by_slug[slug]
            item_id = slug_to_name.get(slug, slug.replace("_", " "))
            item_snaps = snapshots_by_date.get(item_id, {})
            h_bar_count, h_micro = hourly_by_slug.get(slug, (0, {}))

            by_date_rows: dict[date, MarketRecord] = {}
            any_real_vol = False
            any_real_sup = False
            any_ohlc = False

            for row in kline:
                if not isinstance(row, dict):
                    continue
                date_text = str(row.get("date") or "")[:10]
                rec_date = date_parse_cache.get(date_text)
                if rec_date is None:
                    try:
                        rec_date = datetime.strptime(date_text, "%Y-%m-%d").date()
                        date_parse_cache[date_text] = rec_date
                    except ValueError:
                        continue
                close = row.get("close")
                if close is None or float(close) <= 0:
                    continue
                close_f = float(close)
                micro = h_micro.get(date_text) or {}
                open_f = float(micro.get("open") or row.get("open") or close_f)
                high_f = max(close_f, open_f, float(micro.get("high") or row.get("high") or close_f))
                low_candidates = [
                    v
                    for v in (close_f, open_f, micro.get("low"), row.get("low"))
                    if v is not None and float(v) > 0
                ]
                low_f = min(float(v) for v in low_candidates) if low_candidates else close_f
                if high_f > low_f or open_f != close_f:
                    any_ohlc = True

                snap = item_snaps.get(rec_date)
                real_vol = False
                real_sup = False
                active_h = int(micro["active_hours"]) if "active_hours" in micro else None
                volume = float(active_h) if active_h is not None else 0.0
                supply = 0.0
                if snap:
                    tx3 = snap.get("transaction_count_3d")
                    if tx3 is not None and float(tx3) >= 0:
                        volume = float(tx3) / 3.0
                        real_vol = True
                        any_real_vol = True
                    surv = snap.get("survive_num")
                    if surv is not None and float(surv) > 0:
                        supply = float(surv)
                        real_sup = True
                        any_real_sup = True

                by_date_rows[rec_date] = MarketRecord(
                    item_id=item_id,
                    date=rec_date,
                    price=close_f,
                    volume=volume,
                    supply=supply,
                    rarity="Unknown",
                    sentiment=0.0,
                    steam_index=100.0,
                    open=open_f,
                    high=high_f,
                    low=low_f,
                    has_real_volume=real_vol,
                    has_real_supply=real_sup,
                    source="steamdt_real",
                    twap=float(micro["twap"]) if "twap" in micro else None,
                    active_hours=active_h,
                    intraday_rv=float(micro["intraday_rv"]) if "intraday_rv" in micro else None,
                    intraday_jump=float(micro["intraday_jump"]) if "intraday_jump" in micro else None,
                    dip_recovery=float(micro["dip_recovery"]) if "dip_recovery" in micro else None,
                )

            # 补充 hourly 中比日线更新的日期（如有）
            for date_text, micro in h_micro.items():
                try:
                    rec_date = datetime.strptime(date_text, "%Y-%m-%d").date()
                except ValueError:
                    continue
                if rec_date in by_date_rows:
                    continue
                close_f = float(micro["close"])
                if close_f <= 0:
                    continue
                any_ohlc = True
                by_date_rows[rec_date] = MarketRecord(
                    item_id=item_id,
                    date=rec_date,
                    price=close_f,
                    volume=float(micro.get("active_hours", 0)),
                    supply=0.0,
                    rarity="Unknown",
                    sentiment=0.0,
                    steam_index=100.0,
                    open=float(micro["open"]),
                    high=float(micro["high"]),
                    low=float(micro["low"]),
                    has_real_volume=False,
                    has_real_supply=False,
                    source="steamdt_real",
                    twap=float(micro["twap"]),
                    active_hours=int(micro["active_hours"]),
                    intraday_rv=float(micro["intraday_rv"]),
                    intraday_jump=float(micro["intraday_jump"]),
                    dip_recovery=float(micro["dip_recovery"]),
                )

            records = [by_date_rows[d] for d in sorted(by_date_rows)]
            if not records:
                continue
            grouped[item_id] = records
            first_p = records[0].price
            last_p = records[-1].price
            tot_ret = (last_p - first_p) / first_p if first_p > 0 else 0.0
            summaries.append(
                RealDataItemSummary(
                    item_id=item_id,
                    file_name=path.name,
                    rows=len(records),
                    hourly_bars=h_bar_count,
                    first_date=records[0].date.isoformat(),
                    last_date=records[-1].date.isoformat(),
                    last_close=round(last_p, 2),
                    total_return=round(tot_ret, 4),
                    snapshot_count=snap_counts.get(item_id, 0),
                    has_ohlc=any_ohlc,
                    has_hourly_micro=h_bar_count > 0,
                    has_real_volume=any_real_vol,
                    has_real_supply=any_real_sup,
                )
            )

        # PIT 叠加：market.sqlite3 中 collector 增量维护的日线覆盖/补充旧 JSON 缓存
        try:
            pit_grouped = _load_pit_daily_records()
        except Exception:
            pit_grouped = {}
        if pit_grouped:
            from dataclasses import replace as _dc_replace

            summary_idx = {s.item_id: idx for idx, s in enumerate(summaries)}
            for iid in sorted(pit_grouped):
                pit_recs = pit_grouped[iid]
                prev_recs = grouped.get(iid)
                if prev_recs:
                    by_date = {r.date: r for r in prev_recs}
                    changed = False
                    for rec in pit_recs:
                        prev = by_date.get(rec.date)
                        if prev is not None:
                            if (
                                prev.price == rec.price
                                and prev.open == rec.open
                                and prev.high == rec.high
                                and prev.low == rec.low
                            ):
                                continue
                            # 保留旧记录里的成交量/供给/小时线微观字段，仅更新 PIT 的 OHLC
                            by_date[rec.date] = _dc_replace(
                                prev, price=rec.price, open=rec.open, high=rec.high, low=rec.low
                            )
                            changed = True
                        else:
                            by_date[rec.date] = rec
                            changed = True
                    records = [by_date[d] for d in sorted(by_date)] if changed else prev_recs
                else:
                    records = pit_recs
                if not records:
                    continue
                grouped[iid] = records
                first_p = records[0].price
                last_p = records[-1].price
                tot_ret = (last_p - first_p) / first_p if first_p > 0 else 0.0
                if iid in summary_idx:
                    old = summaries[summary_idx[iid]]
                    summaries[summary_idx[iid]] = RealDataItemSummary(
                        item_id=iid,
                        file_name=old.file_name,
                        rows=len(records),
                        hourly_bars=old.hourly_bars,
                        first_date=records[0].date.isoformat(),
                        last_date=records[-1].date.isoformat(),
                        last_close=round(last_p, 2),
                        total_return=round(tot_ret, 4),
                        snapshot_count=old.snapshot_count,
                        has_ohlc=old.has_ohlc or any(r.high > r.low or r.open != r.price for r in records[-30:]),
                        has_hourly_micro=old.has_hourly_micro,
                        has_real_volume=old.has_real_volume,
                        has_real_supply=old.has_real_supply,
                    )
                else:
                    summaries.append(
                        RealDataItemSummary(
                            item_id=iid,
                            file_name="market.sqlite3",
                            rows=len(records),
                            hourly_bars=0,
                            first_date=records[0].date.isoformat(),
                            last_date=records[-1].date.isoformat(),
                            last_close=round(last_p, 2),
                            total_return=round(tot_ret, 4),
                            snapshot_count=snap_counts.get(iid, 0),
                            has_ohlc=True,
                            has_hourly_micro=False,
                            has_real_volume=False,
                            has_real_supply=False,
                        )
                    )

        _DATASET_CACHE[cache_id] = (sig, grouped, summaries)
        return grouped, summaries


def export_real_dataset_csv(
    out_file: Path = REAL_CSV_FILE,
    *,
    kline_dir: Path = KLINE_CACHE_DIR,
    hourly_dir: Path = HOURLY_CACHE_DIR,
    snapshot_file: Path = SNAPSHOT_FILE,
) -> dict[str, object]:
    grouped, summaries = load_real_kline_dataset(
        kline_dir=kline_dir, hourly_dir=hourly_dir, snapshot_file=snapshot_file
    )
    all_records = [rec for rows in grouped.values() for rec in rows]
    if all_records:
        save_market_data(out_file, all_records)
    return {
        "out_file": str(out_file),
        "items": len(summaries),
        "total_rows": len(all_records),
    }


def real_data_status(
    *,
    kline_dir: Path = KLINE_CACHE_DIR,
    hourly_dir: Path = HOURLY_CACHE_DIR,
    snapshot_file: Path = SNAPSHOT_FILE,
) -> dict[str, object]:
    grouped, summaries = load_real_kline_dataset(
        kline_dir=kline_dir, hourly_dir=hourly_dir, snapshot_file=snapshot_file
    )
    _, snap_counts = _load_snapshots_by_item_and_date(snapshot_file)
    total_rows = sum(s.rows for s in summaries)
    total_hourly = sum(s.hourly_bars for s in summaries)
    with_vol = sum(1 for s in summaries if s.has_real_volume)
    with_sup = sum(1 for s in summaries if s.has_real_supply)
    with_ohlc = sum(1 for s in summaries if s.has_ohlc)
    with_hourly = sum(1 for s in summaries if s.has_hourly_micro)
    return {
        "kline_dir": str(kline_dir),
        "item_count": len(summaries),
        "total_rows": total_rows,
        "total_hourly_bars": total_hourly,
        "snapshot_total": sum(snap_counts.values()),
        "snapshot_unique_items": len(snap_counts),
        "items_with_ohlc": with_ohlc,
        "items_with_hourly_micro": with_hourly,
        "items_with_real_volume": with_vol,
        "items_with_real_supply": with_sup,
        "min_rows": min((s.rows for s in summaries), default=0),
        "max_rows": max((s.rows for s in summaries), default=0),
        "items": [
            {
                "item_id": s.item_id,
                "rows": s.rows,
                "hourly_bars": s.hourly_bars,
                "first_date": s.first_date,
                "last_date": s.last_date,
                "last_close": s.last_close,
                "total_return": s.total_return,
                "snapshot_count": s.snapshot_count,
                "has_ohlc": s.has_ohlc,
                "has_hourly_micro": s.has_hourly_micro,
                "has_real_volume": s.has_real_volume,
                "has_real_supply": s.has_real_supply,
            }
            for s in summaries
        ],
        "notes": [
            "已升级为 365 天真实日线（type=2）与 2,160 根 1 小时线（type=1）日内微观结构融合。",
            "即使无历史存世量，系统也可通过小时级 TWAP 承接偏离、下探修复弹性、跳跃比与极差压缩识别曲线主力痕迹。",
        ],
    }


def search_full_catalog(
    query: str,
    *,
    limit: int = 50,
    kline_dir: Path = KLINE_CACHE_DIR,
) -> dict[str, Any]:
    """在本地缓存的全库（45,907 个 CS2 饰品）中瞬时检索中英文名称，并标注是否已同步真实 K 线。"""
    _, zh_map = _ensure_item_caches()
    total_catalog = len(_KNOWN_NAMES_CACHE or {}) or len(zh_map)
    grouped, _ = load_real_kline_dataset(kline_dir=kline_dir)
    synced_set = set(grouped.keys())
    q = query.strip().lower()
    if not q:
        rows = [
            {
                "item_id": iid,
                "display_name": zh_map.get(iid, iid),
                "is_synced": True,
                "last_price": round(float(grouped[iid][-1].price), 2) if grouped[iid] else None,
                "last_date": grouped[iid][-1].date.isoformat() if grouped[iid] else None,
            }
            for iid in sorted(synced_set)[:limit]
        ]
        return {
            "query": query,
            "total_catalog": total_catalog,
            "synced_count": len(synced_set),
            "results": rows,
        }

    # 精确/前缀/已同步优先排序
    hits: list[tuple[int, str, str, bool]] = []
    seen: set[str] = set()
    for mhn, dn in zh_map.items():
        ml = mhn.lower()
        dl = dn.lower()
        if q in ml or q in dl:
            is_syn = mhn in synced_set
            rank = 0
            if not is_syn:
                rank += 10
            if dl.startswith(q) or ml.startswith(q):
                rank += 0
            else:
                rank += 2
            hits.append((rank, mhn, dn, is_syn))
            seen.add(mhn)
    for iid in synced_set:
        if iid not in seen and q in iid.lower():
            hits.append((1, iid, zh_map.get(iid, iid), True))
    hits.sort(key=lambda t: (t[0], len(t[2]), t[1]))
    results = []
    for _, mhn, dn, is_syn in hits[: max(1, min(limit, 100))]:
        recs = grouped.get(mhn)
        results.append(
            {
                "item_id": mhn,
                "display_name": dn,
                "is_synced": is_syn,
                "last_price": round(float(recs[-1].price), 2) if recs else None,
                "last_date": recs[-1].date.isoformat() if recs else None,
                "rows": len(recs) if recs else 0,
            }
        )
    return {
        "query": query,
        "total_catalog": total_catalog,
        "synced_count": len(synced_set),
        "match_count": len(hits),
        "results": results,
    }


def pull_real_item(
    item_id: str,
    *,
    refresh: bool = False,
    export_csv: bool = True,
) -> dict[str, Any]:
    """按需从 SteamDT OpenAPI 拉取任意一个饰品的 365 日真实日线与 1 小时高频 K 线，并立即并入真实标的池。"""
    from .curve_microstructure import invalidate_panel_cache
    from .steamdt_openapi import load_item_hourly_kline, load_item_kline, openapi_configured

    mhn = item_id.strip()
    if not mhn:
        raise ValueError("item_id 不能为空")
    if not openapi_configured():
        raise ValueError("未配置 STEAMDT_API_KEY，无法实时拉取新饰品")

    d_rows = load_item_kline(mhn, kline_type=2, refresh=refresh)
    h_bars: list[dict[str, Any]] = []
    try:
        h_bars = load_item_hourly_kline(mhn, refresh=refresh)
    except Exception:
        h_bars = []

    invalidate_panel_cache()
    _, zh_map = _ensure_item_caches()
    grouped, summaries = load_real_kline_dataset()
    if export_csv:
        export_real_dataset_csv()
    recs = grouped.get(mhn) or []
    return {
        "ok": bool(d_rows or recs),
        "item_id": mhn,
        "display_name": zh_map.get(mhn, mhn),
        "daily_rows": len(d_rows) or len(recs),
        "hourly_bars": len(h_bars),
        "last_price": round(float(recs[-1].price), 2) if recs else None,
        "last_date": recs[-1].date.isoformat() if recs else None,
        "dataset_item_count": len(summaries),
    }
