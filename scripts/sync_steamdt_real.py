"""同步 100 个高流动性代表性 CS2 饰品的 365 日真实日线（type=2）与 2,160 根 1 小时高频 K 线（type=1）。

覆盖步枪（AK/M4/AWP）、手枪（USP/Glock/沙鹰）、冲锋枪、主流刀具手套与高流通武器箱，
兼顾低/中/高价位段，且支持增量跳过已缓存标的。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cs_quant.curve_microstructure import invalidate_panel_cache
from cs_quant.real_data import export_real_dataset_csv, load_real_kline_dataset, real_data_status
from cs_quant.steamdt import SNAPSHOT_FILE
from cs_quant.steamdt_openapi import (
    load_item_hourly_kline,
    load_item_kline,
    openapi_configured,
)

EXTRA_LIQUID_ITEMS = [
    # 原有 12 个补充流动性标的
    "AK-47 | Redline (Minimal Wear)",
    "AK-47 | Vulcan (Field-Tested)",
    "AWP | Dragon Lore (Field-Tested)",
    "AWP | Wildfire (Field-Tested)",
    "M4A4 | Asiimov (Field-Tested)",
    "M4A1-S | Hyper Beast (Field-Tested)",
    "Desert Eagle | Blaze (Factory New)",
    "USP-S | Kill Confirmed (Field-Tested)",
    "Glock-18 | Water Elemental (Minimal Wear)",
    "★ Butterfly Knife | Fade (Factory New)",
    "Dreams & Nightmares Case",
    "Kilowatt Case",
    # 扩充 70 个全价位段高流通标的（使真实标的池达 100 品）
    "AK-47 | Slate (Field-Tested)",
    "AK-47 | Slate (Minimal Wear)",
    "AK-47 | Slate (Factory New)",
    "AK-47 | Ice Coaled (Field-Tested)",
    "AK-47 | Ice Coaled (Minimal Wear)",
    "AK-47 | Nightwish (Field-Tested)",
    "AK-47 | Phantom Disruptor (Field-Tested)",
    "AK-47 | Legion of Anubis (Field-Tested)",
    "AK-47 | Bloodsport (Field-Tested)",
    "AK-47 | Neon Rider (Field-Tested)",
    "AK-47 | Inheritance (Field-Tested)",
    "AK-47 | Fuel Injector (Field-Tested)",
    "AK-47 | The Empress (Field-Tested)",
    "AK-47 | Frontside Misty (Field-Tested)",
    "AWP | Atheris (Field-Tested)",
    "AWP | Atheris (Minimal Wear)",
    "AWP | Chromatic Aberration (Field-Tested)",
    "AWP | Mortis (Field-Tested)",
    "AWP | Neo-Noir (Field-Tested)",
    "AWP | Fever Dream (Field-Tested)",
    "AWP | Redline (Field-Tested)",
    "AWP | Hyper Beast (Field-Tested)",
    "AWP | Printstream (Field-Tested)",
    "AWP | Chrome Cannon (Field-Tested)",
    "AWP | Containment Breach (Field-Tested)",
    "M4A1-S | Decimator (Field-Tested)",
    "M4A1-S | Nightmare (Field-Tested)",
    "M4A1-S | Player Two (Field-Tested)",
    "M4A1-S | Black Lotus (Field-Tested)",
    "M4A1-S | Chantico's Fire (Field-Tested)",
    "M4A1-S | Mecha Industries (Field-Tested)",
    "M4A4 | Desolate Space (Field-Tested)",
    "M4A4 | Neo-Noir (Field-Tested)",
    "M4A4 | Temukau (Field-Tested)",
    "M4A4 | Spider Lily (Field-Tested)",
    "M4A4 | In Living Color (Field-Tested)",
    "USP-S | Cortex (Field-Tested)",
    "USP-S | Cyrex (Field-Tested)",
    "USP-S | Ticket to Hell (Minimal Wear)",
    "USP-S | Printstream (Field-Tested)",
    "USP-S | Neo-Noir (Field-Tested)",
    "USP-S | The Traitor (Field-Tested)",
    "USP-S | Jawbreaker (Field-Tested)",
    "Glock-18 | Vogue (Field-Tested)",
    "Glock-18 | Bullet Queen (Field-Tested)",
    "Glock-18 | Neo-Noir (Field-Tested)",
    "Desert Eagle | Printstream (Field-Tested)",
    "Desert Eagle | Code Red (Field-Tested)",
    "Desert Eagle | Mecha Industries (Field-Tested)",
    "Desert Eagle | Kumicho Dragon (Field-Tested)",
    "Desert Eagle | Light Rail (Field-Tested)",
    "MAC-10 | Disco Tech (Field-Tested)",
    "MP9 | Starlight Protector (Field-Tested)",
    "P90 | Asiimov (Field-Tested)",
    "★ Butterfly Knife | Doppler (Factory New)",
    "★ Butterfly Knife | Slaughter (Factory New)",
    "★ Karambit | Tiger Tooth (Factory New)",
    "★ M9 Bayonet | Doppler (Factory New)",
    "★ Talon Knife | Doppler (Factory New)",
    "★ Skeleton Knife | Fade (Factory New)",
    "★ Bayonet | Doppler (Factory New)",
    "★ Sport Gloves | Vice (Field-Tested)",
    "★ Sport Gloves | Slingshot (Field-Tested)",
    "Revolution Case",
    "Recoil Case",
    "Fracture Case",
    "Snakebite Case",
    "Clutch Case",
    "Prisma 2 Case",
    "Danger Zone Case",
    "Horizon Case",
    "Gallery Case",
    "Fever Case",
]


def _target_items() -> list[str]:
    seen: set[str] = set()
    if SNAPSHOT_FILE.exists():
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
    for item in EXTRA_LIQUID_ITEMS:
        seen.add(item)
    return sorted(seen)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync real SteamDT 365d OHLC + 1h bars")
    parser.add_argument("--skip-existing", action="store_true", help="Skip items already synced with >=300 daily rows")
    parser.add_argument("--no-hourly", action="store_true", help="Only fetch 365d daily OHLC (faster)")
    args = parser.parse_args()

    if not openapi_configured():
        print("STEAMDT_API_KEY not configured.")
        return 1

    existing_grouped, _ = load_real_kline_dataset()
    items = _target_items()
    print(f"Syncing {len(items)} real CS2 items (skip_existing={args.skip_existing}, hourly={not args.no_hourly})...")
    ok_daily = 0
    ok_hourly = 0
    skipped = 0
    for idx, item in enumerate(items, start=1):
        prev = existing_grouped.get(item)
        if args.skip_existing and prev and len(prev) >= 300:
            skipped += 1
            continue
        try:
            d_rows = load_item_kline(item, kline_type=2, refresh=False)
            ok_daily += 1
        except Exception as exc:
            print(f"  [{idx:03d}/{len(items)}] DAILY FAIL {item}: {exc}")
            d_rows = []
        time.sleep(0.18)
        h_bars = []
        if not args.no_hourly and d_rows:
            try:
                h_bars = load_item_hourly_kline(item, refresh=False)
                ok_hourly += 1
            except Exception as exc:
                print(f"  [{idx:03d}/{len(items)}] HOURLY FAIL {item}: {exc}")
            time.sleep(0.18)
        print(f"  [{idx:03d}/{len(items)}] {item:48s} daily={len(d_rows):3d} hourly={len(h_bars):4d}", flush=True)

    invalidate_panel_cache()
    exported = export_real_dataset_csv()
    status = real_data_status()
    print(
        f"\nDone: daily_ok={ok_daily}, hourly_ok={ok_hourly}, skipped={skipped}, "
        f"dataset_items={status['item_count']}, total_daily_rows={status['total_rows']}, "
        f"total_hourly_bars={status['total_hourly_bars']}",
        flush=True,
    )
    print(f"Exported CSV: {exported['out_file']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
