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
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    "AK-47 | AUTOEXEC (Field-Tested)",
    "AK-47 | Aphrodite (Field-Tested)",
    "AK-47 | Aquamarine Revenge (Field-Tested)",
    "AK-47 | Aquamarine Revenge (Minimal Wear)",
    "AK-47 | Asiimov (Battle-Scarred)",
    "AK-47 | Asiimov (Factory New)",
    "AK-47 | Asiimov (Field-Tested)",
    "AK-47 | Asiimov (Minimal Wear)",
    "AK-47 | B the Monster (Field-Tested)",
    "AK-47 | Baroque Purple (Field-Tested)",
    "AK-47 | Bloodsport (Factory New)",
    "AK-47 | Bloodsport (Field-Tested)",
    "AK-47 | Bloodsport (Minimal Wear)",
    "AK-47 | Blue Laminate (Field-Tested)",
    "AK-47 | Blue Laminate (Minimal Wear)",
    "AK-47 | Cartel (Field-Tested)",
    "AK-47 | Cartel (Minimal Wear)",
    "AK-47 | Case Hardened (Battle-Scarred)",
    "AK-47 | Case Hardened (Field-Tested)",
    "AK-47 | Case Hardened (Minimal Wear)",
    "AK-47 | Crossfade (Field-Tested)",
    "AK-47 | Elite Build (Field-Tested)",
    "AK-47 | Fire Serpent (Factory New)",
    "AK-47 | Fire Serpent (Field-Tested)",
    "AK-47 | Fire Serpent (Minimal Wear)",
    "AK-47 | Frontside Misty (Factory New)",
    "AK-47 | Frontside Misty (Field-Tested)",
    "AK-47 | Frontside Misty (Minimal Wear)",
    "AK-47 | Fuel Injector (Factory New)",
    "AK-47 | Fuel Injector (Field-Tested)",
    "AK-47 | Fuel Injector (Minimal Wear)",
    "AK-47 | Gold Arabesque (Field-Tested)",
    "AK-47 | Head Shot (Factory New)",
    "AK-47 | Head Shot (Field-Tested)",
    "AK-47 | Head Shot (Minimal Wear)",
    "AK-47 | Hydroponic (Field-Tested)",
    "AK-47 | Ice Coaled (Factory New)",
    "AK-47 | Ice Coaled (Field-Tested)",
    "AK-47 | Ice Coaled (Minimal Wear)",
    "AK-47 | Inheritance (Factory New)",
    "AK-47 | Inheritance (Field-Tested)",
    "AK-47 | Inheritance (Minimal Wear)",
    "AK-47 | Jaguar (Field-Tested)",
    "AK-47 | Jaguar (Minimal Wear)",
    "AK-47 | Legion of Anubis (Factory New)",
    "AK-47 | Legion of Anubis (Field-Tested)",
    "AK-47 | Legion of Anubis (Minimal Wear)",
    "AK-47 | Neon Revolution (Field-Tested)",
    "AK-47 | Neon Revolution (Minimal Wear)",
    "AK-47 | Neon Rider (Factory New)",
    "AK-47 | Neon Rider (Field-Tested)",
    "AK-47 | Neon Rider (Minimal Wear)",
    "AK-47 | Nightwish (Factory New)",
    "AK-47 | Nightwish (Field-Tested)",
    "AK-47 | Nightwish (Minimal Wear)",
    "AK-47 | Phantom Disruptor (Field-Tested)",
    "AK-47 | Phantom Disruptor (Minimal Wear)",
    "AK-47 | Point Disarray (Field-Tested)",
    "AK-47 | Point Disarray (Minimal Wear)",
    "AK-47 | Rat Rod (Field-Tested)",
    "AK-47 | Red Laminate (Field-Tested)",
    "AK-47 | Red Laminate (Minimal Wear)",
    "AK-47 | Redline (Field-Tested)",
    "AK-47 | Redline (Minimal Wear)",
    "AK-47 | Redline (Well-Worn)",
    "AK-47 | Slate (Battle-Scarred)",
    "AK-47 | Slate (Factory New)",
    "AK-47 | Slate (Field-Tested)",
    "AK-47 | Slate (Minimal Wear)",
    "AK-47 | The Empress (Field-Tested)",
    "AK-47 | The Empress (Minimal Wear)",
    "AK-47 | Vulcan (Factory New)",
    "AK-47 | Vulcan (Field-Tested)",
    "AK-47 | Vulcan (Minimal Wear)",
    "AK-47 | Wasteland Rebel (Field-Tested)",
    "AK-47 | Wasteland Rebel (Minimal Wear)",
    "AK-47 | Wild Lotus (Field-Tested)",
    "AWP | Asiimov (Battle-Scarred)",
    "AWP | Asiimov (Field-Tested)",
    "AWP | Asiimov (Well-Worn)",
    "AWP | Atheris (Factory New)",
    "AWP | Atheris (Field-Tested)",
    "AWP | Atheris (Minimal Wear)",
    "AWP | BOOM (Field-Tested)",
    "AWP | BOOM (Minimal Wear)",
    "AWP | Capillary (Factory New)",
    "AWP | Chromatic Aberration (Factory New)",
    "AWP | Chromatic Aberration (Field-Tested)",
    "AWP | Chromatic Aberration (Minimal Wear)",
    "AWP | Chrome Cannon (Factory New)",
    "AWP | Chrome Cannon (Field-Tested)",
    "AWP | Chrome Cannon (Minimal Wear)",
    "AWP | Containment Breach (Factory New)",
    "AWP | Containment Breach (Field-Tested)",
    "AWP | Containment Breach (Minimal Wear)",
    "AWP | Desert Hydra (Field-Tested)",
    "AWP | Dragon Lore (Field-Tested)",
    "AWP | Duality (Field-Tested)",
    "AWP | Duality (Minimal Wear)",
    "AWP | Electric Hive (Field-Tested)",
    "AWP | Electric Hive (Minimal Wear)",
    "AWP | Exoskeleton (Field-Tested)",
    "AWP | Exoskeleton (Minimal Wear)",
    "AWP | Fade (Factory New)",
    "AWP | Fade (Minimal Wear)",
    "AWP | Fever Dream (Factory New)",
    "AWP | Fever Dream (Field-Tested)",
    "AWP | Fever Dream (Minimal Wear)",
    "AWP | Graphite (Factory New)",
    "AWP | Graphite (Minimal Wear)",
    "AWP | Hyper Beast (Factory New)",
    "AWP | Hyper Beast (Field-Tested)",
    "AWP | Hyper Beast (Minimal Wear)",
    "AWP | Ice Coaled (Factory New)",
    "AWP | Ice Coaled (Field-Tested)",
    "AWP | Ice Coaled (Minimal Wear)",
    "AWP | Lightning Strike (Factory New)",
    "AWP | Lightning Strike (Minimal Wear)",
    "AWP | Medusa (Field-Tested)",
    "AWP | Mortis (Field-Tested)",
    "AWP | Mortis (Minimal Wear)",
    "AWP | Neo-Noir (Factory New)",
    "AWP | Neo-Noir (Field-Tested)",
    "AWP | Neo-Noir (Minimal Wear)",
    "AWP | Oni Taiji (Field-Tested)",
    "AWP | Oni Taiji (Minimal Wear)",
    "AWP | PAW (Factory New)",
    "AWP | PAW (Field-Tested)",
    "AWP | Phobos (Factory New)",
    "AWP | Phobos (Field-Tested)",
    "AWP | Printstream (Factory New)",
    "AWP | Printstream (Field-Tested)",
    "AWP | Printstream (Minimal Wear)",
    "AWP | Redline (Field-Tested)",
    "AWP | Redline (Minimal Wear)",
    "AWP | Sun in Leo (Factory New)",
    "AWP | Wildfire (Factory New)",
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
    "Desert Eagle | Blaze (Minimal Wear)",
    "Desert Eagle | Blue Ply (Field-Tested)",
    "Desert Eagle | Bronze Deco (Field-Tested)",
    "Desert Eagle | Calligraffiti (Field-Tested)",
    "Desert Eagle | Cobalt Disruption (Factory New)",
    "Desert Eagle | Cobalt Disruption (Field-Tested)",
    "Desert Eagle | Cobalt Disruption (Minimal Wear)",
    "Desert Eagle | Code Red (Factory New)",
    "Desert Eagle | Code Red (Field-Tested)",
    "Desert Eagle | Code Red (Minimal Wear)",
    "Desert Eagle | Conspiracy (Factory New)",
    "Desert Eagle | Conspiracy (Field-Tested)",
    "Desert Eagle | Conspiracy (Minimal Wear)",
    "Desert Eagle | Kumicho Dragon (Factory New)",
    "Desert Eagle | Kumicho Dragon (Field-Tested)",
    "Desert Eagle | Kumicho Dragon (Minimal Wear)",
    "Desert Eagle | Light Rail (Field-Tested)",
    "Desert Eagle | Mecha Industries (Factory New)",
    "Desert Eagle | Mecha Industries (Field-Tested)",
    "Desert Eagle | Mecha Industries (Minimal Wear)",
    "Desert Eagle | Ocean Drive (Factory New)",
    "Desert Eagle | Ocean Drive (Field-Tested)",
    "Desert Eagle | Ocean Drive (Minimal Wear)",
    "Desert Eagle | Printstream (Factory New)",
    "Desert Eagle | Printstream (Field-Tested)",
    "Desert Eagle | Printstream (Minimal Wear)",
    "Dreams & Nightmares Case",
    "FAMAS | 2A2F (Field-Tested)",
    "FAMAS | Commemoration (Field-Tested)",
    "FAMAS | Commemoration (Minimal Wear)",
    "FAMAS | Mecha Industries (Factory New)",
    "FAMAS | Mecha Industries (Field-Tested)",
    "FAMAS | Mecha Industries (Minimal Wear)",
    "FAMAS | Prime Conspiracy (Field-Tested)",
    "Falchion Case",
    "Fever Case",
    "Five-SeveN | Angry Mob (Field-Tested)",
    "Five-SeveN | Fairy Tale (Field-Tested)",
    "Five-SeveN | Hyper Beast (Factory New)",
    "Five-SeveN | Hyper Beast (Field-Tested)",
    "Five-SeveN | Hyper Beast (Minimal Wear)",
    "Fracture Case",
    "Galil AR | Acid Dart (Field-Tested)",
    "Galil AR | Amber Fade (Field-Tested)",
    "Galil AR | Chatterbox (Battle-Scarred)",
    "Galil AR | Chatterbox (Field-Tested)",
    "Galil AR | Chromatic Aberration (Factory New)",
    "Galil AR | Chromatic Aberration (Field-Tested)",
    "Galil AR | Chromatic Aberration (Minimal Wear)",
    "Gallery Case",
    "Gamma 2 Case",
    "Gamma Case",
    "Glock-18 | AXIA (Field-Tested)",
    "Glock-18 | Block-18 (Field-Tested)",
    "Glock-18 | Blue Fissure (Field-Tested)",
    "Glock-18 | Brass (Field-Tested)",
    "Glock-18 | Bullet Queen (Factory New)",
    "Glock-18 | Bullet Queen (Field-Tested)",
    "Glock-18 | Bullet Queen (Minimal Wear)",
    "Glock-18 | Fade (Factory New)",
    "Glock-18 | Fade (Minimal Wear)",
    "Glock-18 | Gamma Doppler (Factory New)",
    "Glock-18 | Gamma Doppler (Field-Tested)",
    "Glock-18 | Moonrise (Factory New)",
    "Glock-18 | Neo-Noir (Factory New)",
    "Glock-18 | Neo-Noir (Field-Tested)",
    "Glock-18 | Neo-Noir (Minimal Wear)",
    "Glock-18 | Royal Legion (Field-Tested)",
    "Glock-18 | Twilight Galaxy (Factory New)",
    "Glock-18 | Twilight Galaxy (Field-Tested)",
    "Glock-18 | Twilight Galaxy (Minimal Wear)",
    "Glock-18 | Vogue (Factory New)",
    "Glock-18 | Vogue (Field-Tested)",
    "Glock-18 | Vogue (Minimal Wear)",
    "Glock-18 | Wasteland Rebel (Field-Tested)",
    "Glock-18 | Wasteland Rebel (Minimal Wear)",
    "Glock-18 | Water Elemental (Factory New)",
    "Glock-18 | Water Elemental (Field-Tested)",
    "Glock-18 | Water Elemental (Minimal Wear)",
    "Glove Case",
    "Horizon Case",
    "Huntsman Weapon Case",
    "Kilowatt Case",
    "Lt. Commander Ricksaw | NSWC SEAL",
    "M4A1-S | Atomic Alloy (Field-Tested)",
    "M4A1-S | Basilisk (Field-Tested)",
    "M4A1-S | Black Lotus (Factory New)",
    "M4A1-S | Black Lotus (Field-Tested)",
    "M4A1-S | Black Lotus (Minimal Wear)",
    "M4A1-S | Blood Tiger (Field-Tested)",
    "M4A1-S | Blue Phosphor (Factory New)",
    "M4A1-S | Boreal Forest (Field-Tested)",
    "M4A1-S | Briefing (Field-Tested)",
    "M4A1-S | Bright Water (Field-Tested)",
    "M4A1-S | Chantico's Fire (Factory New)",
    "M4A1-S | Chantico's Fire (Field-Tested)",
    "M4A1-S | Chantico's Fire (Minimal Wear)",
    "M4A1-S | Control Panel (Field-Tested)",
    "M4A1-S | Cyrex (Factory New)",
    "M4A1-S | Cyrex (Field-Tested)",
    "M4A1-S | Cyrex (Minimal Wear)",
    "M4A1-S | Decimator (Factory New)",
    "M4A1-S | Decimator (Field-Tested)",
    "M4A1-S | Decimator (Minimal Wear)",
    "M4A1-S | Emphorosaur-S (Factory New)",
    "M4A1-S | Fade (Factory New)",
    "M4A1-S | Fade (Minimal Wear)",
    "M4A1-S | Fizzy POP (Factory New)",
    "M4A1-S | Golden Coil (Field-Tested)",
    "M4A1-S | Golden Coil (Minimal Wear)",
    "M4A1-S | Guardian (Field-Tested)",
    "M4A1-S | Guardian (Minimal Wear)",
    "M4A1-S | Hot Rod (Factory New)",
    "M4A1-S | Hyper Beast (Factory New)",
    "M4A1-S | Hyper Beast (Field-Tested)",
    "M4A1-S | Hyper Beast (Minimal Wear)",
    "M4A1-S | Leaded Glass (Field-Tested)",
    "M4A1-S | Mecha Industries (Factory New)",
    "M4A1-S | Mecha Industries (Field-Tested)",
    "M4A1-S | Mecha Industries (Minimal Wear)",
    "M4A1-S | Night Terror (Factory New)",
    "M4A1-S | Nightmare (Factory New)",
    "M4A1-S | Nightmare (Field-Tested)",
    "M4A1-S | Nightmare (Minimal Wear)",
    "M4A1-S | Player Two (Factory New)",
    "M4A1-S | Player Two (Field-Tested)",
    "M4A1-S | Player Two (Minimal Wear)",
    "M4A1-S | Printstream (Factory New)",
    "M4A1-S | Printstream (Field-Tested)",
    "M4A1-S | Printstream (Minimal Wear)",
    "M4A1-S | Vaporwave (Factory New)",
    "M4A1-S | Vaporwave (Field-Tested)",
    "M4A1-S | Vaporwave (Minimal Wear)",
    "M4A4 | Aeolian Dark (Field-Tested)",
    "M4A4 | Asiimov (Field-Tested)",
    "M4A4 | Bullet Rain (Field-Tested)",
    "M4A4 | Buzz Kill (Field-Tested)",
    "M4A4 | Buzz Kill (Minimal Wear)",
    "M4A4 | Choppa (Field-Tested)",
    "M4A4 | Converter (Field-Tested)",
    "M4A4 | Cyber Security (Field-Tested)",
    "M4A4 | Desolate Space (Factory New)",
    "M4A4 | Desolate Space (Field-Tested)",
    "M4A4 | Desolate Space (Minimal Wear)",
    "M4A4 | Evil Daimyo (Factory New)",
    "M4A4 | Evil Daimyo (Field-Tested)",
    "M4A4 | Eye of Horus (Field-Tested)",
    "M4A4 | Faded Zebra (Field-Tested)",
    "M4A4 | Hellfire (Field-Tested)",
    "M4A4 | Hellfire (Minimal Wear)",
    "M4A4 | In Living Color (Field-Tested)",
    "M4A4 | In Living Color (Minimal Wear)",
    "M4A4 | Magnesium (Factory New)",
    "M4A4 | Neo-Noir (Factory New)",
    "M4A4 | Neo-Noir (Field-Tested)",
    "M4A4 | Neo-Noir (Minimal Wear)",
    "M4A4 | Royal Paladin (Field-Tested)",
    "M4A4 | Royal Paladin (Minimal Wear)",
    "M4A4 | Sheet Lightning (Field-Tested)",
    "M4A4 | Spider Lily (Field-Tested)",
    "M4A4 | Spider Lily (Minimal Wear)",
    "M4A4 | Temukau (Factory New)",
    "M4A4 | Temukau (Field-Tested)",
    "M4A4 | Temukau (Minimal Wear)",
    "M4A4 | The Emperor (Battle-Scarred)",
    "M4A4 | The Emperor (Field-Tested)",
    "M4A4 | Tooth Fairy (Field-Tested)",
    "M4A4 | Tooth Fairy (Minimal Wear)",
    "MAC-10 | Amber Fade (Field-Tested)",
    "MAC-10 | Case Hardened (Field-Tested)",
    "MAC-10 | Disco Tech (Field-Tested)",
    "MAC-10 | Fade (Factory New)",
    "MAC-10 | Fade (Minimal Wear)",
    "MAC-10 | Neon Rider (Field-Tested)",
    "MAC-10 | Stalker (Field-Tested)",
    "MP7 | Bloodsport (Field-Tested)",
    "MP7 | Whiteout (Battle-Scarred)",
    "MP7 | Whiteout (Factory New)",
    "MP7 | Whiteout (Minimal Wear)",
    "MP9 | Cobalt Paisley (Field-Tested)",
    "MP9 | Food Chain (Factory New)",
    "MP9 | Food Chain (Field-Tested)",
    "MP9 | Food Chain (Minimal Wear)",
    "MP9 | Mount Fuji (Factory New)",
    "MP9 | Mount Fuji (Field-Tested)",
    "MP9 | Mount Fuji (Minimal Wear)",
    "MP9 | Starlight Protector (Factory New)",
    "MP9 | Starlight Protector (Field-Tested)",
    "MP9 | Starlight Protector (Minimal Wear)",
    "Number K | The Professionals",
    "Operation Bravo Case",
    "Operation Breakout Weapon Case",
    "Operation Broken Fang Case",
    "Operation Hydra Case",
    "Operation Phoenix Weapon Case",
    "Operation Riptide Case",
    "Operation Vanguard Weapon Case",
    "Operation Wildfire Case",
    "P250 | Asiimov (Field-Tested)",
    "P250 | Asiimov (Minimal Wear)",
    "P250 | See Ya Later (Field-Tested)",
    "P250 | Whiteout (Factory New)",
    "P250 | Whiteout (Field-Tested)",
    "P250 | Whiteout (Minimal Wear)",
    "P90 | Aeolian Light (Field-Tested)",
    "P90 | Asiimov (Factory New)",
    "P90 | Asiimov (Field-Tested)",
    "P90 | Asiimov (Minimal Wear)",
    "P90 | Emerald Dragon (Factory New)",
    "P90 | Emerald Dragon (Field-Tested)",
    "P90 | Emerald Dragon (Minimal Wear)",
    "Prisma 2 Case",
    "Prisma Case",
    "Recoil Case",
    "Revolution Case",
    "Revolver Case",
    "SSG 08 | Abyss (Field-Tested)",
    "SSG 08 | Acid Fade (Factory New)",
    "SSG 08 | Azure Glyph (Field-Tested)",
    "SSG 08 | Blood in the Water (Factory New)",
    "SSG 08 | Blood in the Water (Field-Tested)",
    "SSG 08 | Blood in the Water (Minimal Wear)",
    "SSG 08 | Dragonfire (Factory New)",
    "SSG 08 | Dragonfire (Field-Tested)",
    "SSG 08 | Dragonfire (Minimal Wear)",
    "SSG 08 | Fever Dream (Factory New)",
    "SSG 08 | Fever Dream (Field-Tested)",
    "SSG 08 | Fever Dream (Minimal Wear)",
    "SSG 08 | Turbo Peek (Factory New)",
    "SSG 08 | Turbo Peek (Field-Tested)",
    "SSG 08 | Turbo Peek (Minimal Wear)",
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
    "USP-S | 27 (Field-Tested)",
    "USP-S | Alpine Camo (Field-Tested)",
    "USP-S | Ancient Visions (Field-Tested)",
    "USP-S | Black Lotus (Factory New)",
    "USP-S | Black Lotus (Field-Tested)",
    "USP-S | Black Lotus (Minimal Wear)",
    "USP-S | Cortex (Factory New)",
    "USP-S | Cortex (Field-Tested)",
    "USP-S | Cortex (Minimal Wear)",
    "USP-S | Cyrex (Factory New)",
    "USP-S | Cyrex (Field-Tested)",
    "USP-S | Cyrex (Minimal Wear)",
    "USP-S | Guardian (Field-Tested)",
    "USP-S | Jawbreaker (Factory New)",
    "USP-S | Jawbreaker (Field-Tested)",
    "USP-S | Jawbreaker (Minimal Wear)",
    "USP-S | Kill Confirmed (Factory New)",
    "USP-S | Kill Confirmed (Field-Tested)",
    "USP-S | Kill Confirmed (Minimal Wear)",
    "USP-S | Monster Mashup (Factory New)",
    "USP-S | Monster Mashup (Field-Tested)",
    "USP-S | Monster Mashup (Minimal Wear)",
    "USP-S | Neo-Noir (Factory New)",
    "USP-S | Neo-Noir (Field-Tested)",
    "USP-S | Neo-Noir (Minimal Wear)",
    "USP-S | Orion (Factory New)",
    "USP-S | Orion (Field-Tested)",
    "USP-S | Printstream (Factory New)",
    "USP-S | Printstream (Field-Tested)",
    "USP-S | Printstream (Minimal Wear)",
    "USP-S | The Traitor (Factory New)",
    "USP-S | The Traitor (Field-Tested)",
    "USP-S | The Traitor (Minimal Wear)",
    "USP-S | Ticket to Hell (Factory New)",
    "USP-S | Ticket to Hell (Field-Tested)",
    "USP-S | Ticket to Hell (Minimal Wear)",
    "USP-S | Whiteout (Factory New)",
    "USP-S | Whiteout (Field-Tested)",
    "USP-S | Whiteout (Minimal Wear)",
    "Winter Offensive Weapon Case",
    "eSports 2013 Case",
    "eSports 2013 Winter Case",
    "eSports 2014 Summer Case",
    "★ Bayonet | Doppler (Factory New)",
    "★ Bayonet | Doppler (Minimal Wear)",
    "★ Bayonet | Fade (Factory New)",
    "★ Bayonet | Fade (Minimal Wear)",
    "★ Bayonet | Gamma Doppler (Factory New)",
    "★ Bayonet | Gamma Doppler (Minimal Wear)",
    "★ Bayonet | Marble Fade (Factory New)",
    "★ Bayonet | Marble Fade (Minimal Wear)",
    "★ Bayonet | Tiger Tooth (Factory New)",
    "★ Bayonet | Tiger Tooth (Minimal Wear)",
    "★ Bloodhound Gloves | Bronzed (Field-Tested)",
    "★ Bloodhound Gloves | Charred (Field-Tested)",
    "★ Bloodhound Gloves | Guerrilla (Field-Tested)",
    "★ Bloodhound Gloves | Snakebite (Field-Tested)",
    "★ Bowie Knife | Doppler (Factory New)",
    "★ Bowie Knife | Doppler (Minimal Wear)",
    "★ Bowie Knife | Fade (Factory New)",
    "★ Bowie Knife | Fade (Minimal Wear)",
    "★ Bowie Knife | Gamma Doppler (Factory New)",
    "★ Bowie Knife | Gamma Doppler (Minimal Wear)",
    "★ Bowie Knife | Marble Fade (Factory New)",
    "★ Bowie Knife | Marble Fade (Minimal Wear)",
    "★ Bowie Knife | Tiger Tooth (Factory New)",
    "★ Bowie Knife | Tiger Tooth (Minimal Wear)",
    "★ Broken Fang Gloves | Jade (Field-Tested)",
    "★ Broken Fang Gloves | Needle Point (Field-Tested)",
    "★ Broken Fang Gloves | Unhinged (Field-Tested)",
    "★ Broken Fang Gloves | Yellow-banded (Field-Tested)",
    "★ Butterfly Knife | Autotronic (Field-Tested)",
    "★ Butterfly Knife | Doppler (Factory New)",
    "★ Butterfly Knife | Doppler (Minimal Wear)",
    "★ Butterfly Knife | Fade (Factory New)",
    "★ Butterfly Knife | Fade (Minimal Wear)",
    "★ Butterfly Knife | Gamma Doppler (Factory New)",
    "★ Butterfly Knife | Gamma Doppler (Minimal Wear)",
    "★ Butterfly Knife | Lore (Field-Tested)",
    "★ Butterfly Knife | Marble Fade (Factory New)",
    "★ Butterfly Knife | Marble Fade (Minimal Wear)",
    "★ Butterfly Knife | Slaughter (Factory New)",
    "★ Butterfly Knife | Tiger Tooth (Factory New)",
    "★ Butterfly Knife | Tiger Tooth (Minimal Wear)",
    "★ Classic Knife | Fade (Factory New)",
    "★ Classic Knife | Fade (Minimal Wear)",
    "★ Driver Gloves | Black Tie (Field-Tested)",
    "★ Driver Gloves | Brocade Crane (Field-Tested)",
    "★ Driver Gloves | Brocade Flowers (Field-Tested)",
    "★ Driver Gloves | Convoy (Field-Tested)",
    "★ Driver Gloves | Crimson Weave (Field-Tested)",
    "★ Driver Gloves | Diamondback (Field-Tested)",
    "★ Driver Gloves | Dragon Fists (Field-Tested)",
    "★ Driver Gloves | Garden (Field-Tested)",
    "★ Driver Gloves | Hand Sweaters (Field-Tested)",
    "★ Driver Gloves | Imperial Plaid (Field-Tested)",
    "★ Driver Gloves | King Snake (Field-Tested)",
    "★ Driver Gloves | Lunar Weave (Field-Tested)",
    "★ Driver Gloves | Overtake (Field-Tested)",
    "★ Driver Gloves | Plum Quill (Field-Tested)",
    "★ Driver Gloves | Queen Jaguar (Field-Tested)",
    "★ Driver Gloves | Racing Green (Field-Tested)",
    "★ Driver Gloves | Rezan the Red (Field-Tested)",
    "★ Driver Gloves | Seigaiha (Field-Tested)",
    "★ Driver Gloves | Snow Leopard (Field-Tested)",
    "★ Driver Gloves | Wave Chaser (Field-Tested)",
    "★ Falchion Knife | Doppler (Factory New)",
    "★ Falchion Knife | Doppler (Minimal Wear)",
    "★ Falchion Knife | Fade (Factory New)",
    "★ Falchion Knife | Fade (Minimal Wear)",
    "★ Falchion Knife | Gamma Doppler (Factory New)",
    "★ Falchion Knife | Gamma Doppler (Minimal Wear)",
    "★ Falchion Knife | Marble Fade (Factory New)",
    "★ Falchion Knife | Marble Fade (Minimal Wear)",
    "★ Flip Knife | Doppler (Factory New)",
    "★ Flip Knife | Doppler (Minimal Wear)",
    "★ Flip Knife | Fade (Factory New)",
    "★ Flip Knife | Fade (Minimal Wear)",
    "★ Flip Knife | Gamma Doppler (Factory New)",
    "★ Flip Knife | Gamma Doppler (Minimal Wear)",
    "★ Flip Knife | Marble Fade (Factory New)",
    "★ Flip Knife | Marble Fade (Minimal Wear)",
    "★ Hand Wraps | Arboreal (Field-Tested)",
    "★ Hand Wraps | Badlands (Field-Tested)",
    "★ Hand Wraps | CAUTION! (Field-Tested)",
    "★ Hand Wraps | Cobalt Skulls (Field-Tested)",
    "★ Hand Wraps | Constrictor (Field-Tested)",
    "★ Hand Wraps | Desert Shamagh (Field-Tested)",
    "★ Hand Wraps | Duct Tape (Field-Tested)",
    "★ Hand Wraps | Giraffe (Field-Tested)",
    "★ Hand Wraps | Leather (Field-Tested)",
    "★ Hand Wraps | Overprint (Field-Tested)",
    "★ Hand Wraps | Slaughter (Field-Tested)",
    "★ Hand Wraps | Spruce DDPAT (Field-Tested)",
    "★ Huntsman Knife | Doppler (Factory New)",
    "★ Huntsman Knife | Doppler (Minimal Wear)",
    "★ Huntsman Knife | Fade (Factory New)",
    "★ Huntsman Knife | Fade (Minimal Wear)",
    "★ Huntsman Knife | Gamma Doppler (Factory New)",
    "★ Huntsman Knife | Gamma Doppler (Minimal Wear)",
    "★ Huntsman Knife | Marble Fade (Factory New)",
    "★ Huntsman Knife | Marble Fade (Minimal Wear)",
    "★ Hydra Gloves | Case Hardened (Field-Tested)",
    "★ Hydra Gloves | Emerald (Field-Tested)",
    "★ Hydra Gloves | Mangrove (Field-Tested)",
    "★ Hydra Gloves | Rattler (Field-Tested)",
    "★ Karambit | Autotronic (Field-Tested)",
    "★ Karambit | Doppler (Factory New)",
    "★ Karambit | Doppler (Minimal Wear)",
    "★ Karambit | Fade (Factory New)",
    "★ Karambit | Fade (Minimal Wear)",
    "★ Karambit | Gamma Doppler (Factory New)",
    "★ Karambit | Gamma Doppler (Minimal Wear)",
    "★ Karambit | Lore (Field-Tested)",
    "★ Karambit | Marble Fade (Factory New)",
    "★ Karambit | Marble Fade (Minimal Wear)",
    "★ Karambit | Slaughter (Factory New)",
    "★ Karambit | Tiger Tooth (Factory New)",
    "★ Kukri Knife | Fade (Factory New)",
    "★ Kukri Knife | Fade (Minimal Wear)",
    "★ M9 Bayonet | Autotronic (Field-Tested)",
    "★ M9 Bayonet | Doppler (Factory New)",
    "★ M9 Bayonet | Doppler (Minimal Wear)",
    "★ M9 Bayonet | Fade (Factory New)",
    "★ M9 Bayonet | Fade (Minimal Wear)",
    "★ M9 Bayonet | Gamma Doppler (Factory New)",
    "★ M9 Bayonet | Gamma Doppler (Minimal Wear)",
    "★ M9 Bayonet | Lore (Field-Tested)",
    "★ M9 Bayonet | Marble Fade (Factory New)",
    "★ M9 Bayonet | Marble Fade (Minimal Wear)",
    "★ M9 Bayonet | Slaughter (Factory New)",
    "★ M9 Bayonet | Tiger Tooth (Factory New)",
    "★ Moto Gloves | 3rd Commando Company (Field-Tested)",
    "★ Moto Gloves | 3rd Commando Company (Minimal Wear)",
    "★ Moto Gloves | Blood Pressure (Field-Tested)",
    "★ Moto Gloves | Blood Pressure (Minimal Wear)",
    "★ Moto Gloves | Boom! (Field-Tested)",
    "★ Moto Gloves | Cool Mint (Field-Tested)",
    "★ Moto Gloves | Eclipse (Field-Tested)",
    "★ Moto Gloves | Finish Line (Field-Tested)",
    "★ Moto Gloves | POW! (Field-Tested)",
    "★ Moto Gloves | Polygon (Field-Tested)",
    "★ Moto Gloves | Smoke Out (Field-Tested)",
    "★ Moto Gloves | Spearmint (Field-Tested)",
    "★ Moto Gloves | Transport (Field-Tested)",
    "★ Moto Gloves | Turtle (Field-Tested)",
    "★ Nomad Knife | Doppler (Factory New)",
    "★ Nomad Knife | Doppler (Minimal Wear)",
    "★ Nomad Knife | Fade (Factory New)",
    "★ Nomad Knife | Fade (Minimal Wear)",
    "★ Nomad Knife | Marble Fade (Factory New)",
    "★ Nomad Knife | Marble Fade (Minimal Wear)",
    "★ Paracord Knife | Doppler (Factory New)",
    "★ Paracord Knife | Doppler (Minimal Wear)",
    "★ Paracord Knife | Fade (Factory New)",
    "★ Paracord Knife | Fade (Minimal Wear)",
    "★ Paracord Knife | Marble Fade (Factory New)",
    "★ Paracord Knife | Marble Fade (Minimal Wear)",
    "★ Skeleton Knife | Crimson Web (Field-Tested)",
    "★ Skeleton Knife | Doppler (Factory New)",
    "★ Skeleton Knife | Doppler (Minimal Wear)",
    "★ Skeleton Knife | Fade (Factory New)",
    "★ Skeleton Knife | Fade (Minimal Wear)",
    "★ Skeleton Knife | Marble Fade (Factory New)",
    "★ Skeleton Knife | Marble Fade (Minimal Wear)",
    "★ Skeleton Knife | Slaughter (Factory New)",
    "★ Specialist Gloves | Big Swell (Field-Tested)",
    "★ Specialist Gloves | Big Swell (Minimal Wear)",
    "★ Specialist Gloves | Blackbook (Field-Tested)",
    "★ Specialist Gloves | Blackbook (Minimal Wear)",
    "★ Specialist Gloves | Buckshot (Field-Tested)",
    "★ Specialist Gloves | Buckshot (Minimal Wear)",
    "★ Specialist Gloves | Chocolate Chesterfield (Field-Tested)",
    "★ Specialist Gloves | Chocolate Chesterfield (Minimal Wear)",
    "★ Specialist Gloves | Cloud Chaser (Field-Tested)",
    "★ Specialist Gloves | Cloud Chaser (Minimal Wear)",
    "★ Specialist Gloves | Crimson Kimono (Field-Tested)",
    "★ Specialist Gloves | Crimson Kimono (Minimal Wear)",
    "★ Specialist Gloves | Crimson Web (Field-Tested)",
    "★ Specialist Gloves | Crimson Web (Minimal Wear)",
    "★ Specialist Gloves | Emerald Web (Field-Tested)",
    "★ Specialist Gloves | Emerald Web (Minimal Wear)",
    "★ Specialist Gloves | Fade (Field-Tested)",
    "★ Specialist Gloves | Fade (Minimal Wear)",
    "★ Specialist Gloves | Field Agent (Field-Tested)",
    "★ Specialist Gloves | Field Agent (Minimal Wear)",
    "★ Specialist Gloves | Forest DDPAT (Field-Tested)",
    "★ Specialist Gloves | Forest DDPAT (Minimal Wear)",
    "★ Specialist Gloves | Foundation (Field-Tested)",
    "★ Specialist Gloves | Foundation (Minimal Wear)",
    "★ Specialist Gloves | Lime Polycam (Field-Tested)",
    "★ Specialist Gloves | Lime Polycam (Minimal Wear)",
    "★ Specialist Gloves | Lt. Commander (Field-Tested)",
    "★ Specialist Gloves | Lt. Commander (Minimal Wear)",
    "★ Specialist Gloves | Marble Fade (Field-Tested)",
    "★ Specialist Gloves | Marble Fade (Minimal Wear)",
    "★ Specialist Gloves | Mogul (Field-Tested)",
    "★ Specialist Gloves | Mogul (Minimal Wear)",
    "★ Specialist Gloves | Pillow Punchers (Field-Tested)",
    "★ Specialist Gloves | Pillow Punchers (Minimal Wear)",
    "★ Specialist Gloves | Sunburst (Field-Tested)",
    "★ Specialist Gloves | Sunburst (Minimal Wear)",
    "★ Specialist Gloves | Tiger Strike (Field-Tested)",
    "★ Specialist Gloves | Tiger Strike (Minimal Wear)",
    "★ Sport Gloves | Amphibious (Field-Tested)",
    "★ Sport Gloves | Amphibious (Minimal Wear)",
    "★ Sport Gloves | Arid (Field-Tested)",
    "★ Sport Gloves | Arid (Minimal Wear)",
    "★ Sport Gloves | Big Game (Field-Tested)",
    "★ Sport Gloves | Big Game (Minimal Wear)",
    "★ Sport Gloves | Blaze (Field-Tested)",
    "★ Sport Gloves | Blaze (Minimal Wear)",
    "★ Sport Gloves | Bronze Morph (Field-Tested)",
    "★ Sport Gloves | Bronze Morph (Minimal Wear)",
    "★ Sport Gloves | Creme Pinstripe (Field-Tested)",
    "★ Sport Gloves | Creme Pinstripe (Minimal Wear)",
    "★ Sport Gloves | Frosty (Field-Tested)",
    "★ Sport Gloves | Frosty (Minimal Wear)",
    "★ Sport Gloves | Hedge Maze (Field-Tested)",
    "★ Sport Gloves | Hedge Maze (Minimal Wear)",
    "★ Sport Gloves | Nocts (Field-Tested)",
    "★ Sport Gloves | Nocts (Minimal Wear)",
    "★ Sport Gloves | Occult (Field-Tested)",
    "★ Sport Gloves | Occult (Minimal Wear)",
    "★ Sport Gloves | Omega (Field-Tested)",
    "★ Sport Gloves | Omega (Minimal Wear)",
    "★ Sport Gloves | Pandora's Box (Field-Tested)",
    "★ Sport Gloves | Pandora's Box (Minimal Wear)",
    "★ Sport Gloves | Red Racer (Field-Tested)",
    "★ Sport Gloves | Red Racer (Minimal Wear)",
    "★ Sport Gloves | Scarlet Shamagh (Field-Tested)",
    "★ Sport Gloves | Scarlet Shamagh (Minimal Wear)",
    "★ Sport Gloves | Slingshot (Field-Tested)",
    "★ Sport Gloves | Slingshot (Minimal Wear)",
    "★ Sport Gloves | Superconductor (Field-Tested)",
    "★ Sport Gloves | Superconductor (Minimal Wear)",
    "★ Sport Gloves | Ultra Violent (Field-Tested)",
    "★ Sport Gloves | Ultra Violent (Minimal Wear)",
    "★ Sport Gloves | Vice (Field-Tested)",
    "★ Sport Gloves | Vice (Minimal Wear)",
    "★ Sport Gloves | Violet Beadwork (Field-Tested)",
    "★ Sport Gloves | Violet Beadwork (Minimal Wear)",
    "★ Stiletto Knife | Doppler (Factory New)",
    "★ Stiletto Knife | Doppler (Minimal Wear)",
    "★ Stiletto Knife | Fade (Factory New)",
    "★ Stiletto Knife | Fade (Minimal Wear)",
    "★ Stiletto Knife | Marble Fade (Factory New)",
    "★ Stiletto Knife | Marble Fade (Minimal Wear)",
    "★ Stiletto Knife | Tiger Tooth (Factory New)",
    "★ Survival Knife | Doppler (Factory New)",
    "★ Survival Knife | Doppler (Minimal Wear)",
    "★ Survival Knife | Fade (Factory New)",
    "★ Survival Knife | Fade (Minimal Wear)",
    "★ Survival Knife | Marble Fade (Factory New)",
    "★ Survival Knife | Marble Fade (Minimal Wear)",
    "★ Talon Knife | Doppler (Factory New)",
    "★ Talon Knife | Doppler (Minimal Wear)",
    "★ Talon Knife | Fade (Factory New)",
    "★ Talon Knife | Fade (Minimal Wear)",
    "★ Talon Knife | Marble Fade (Factory New)",
    "★ Talon Knife | Marble Fade (Minimal Wear)",
    "★ Talon Knife | Tiger Tooth (Factory New)",
    "★ Ursus Knife | Doppler (Factory New)",
    "★ Ursus Knife | Doppler (Minimal Wear)",
    "★ Ursus Knife | Fade (Factory New)",
    "★ Ursus Knife | Fade (Minimal Wear)",
    "★ Ursus Knife | Marble Fade (Factory New)",
    "★ Ursus Knife | Marble Fade (Minimal Wear)",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


#: 冷启动优先同步的高流动性锚点标的（确保新部署服务器前 10 秒内即可在总览/排行看到核心真实标的数据）
PRIORITY_SYNC_ITEMS: tuple[str, ...] = (
    "AK-47 | Redline (Field-Tested)",
    "AK-47 | Asiimov (Battle-Scarred)",
    "AK-47 | Asiimov (Field-Tested)",
    "AWP | Asiimov (Field-Tested)",
    "AWP | Asiimov (Battle-Scarred)",
    "M4A1-S | Printstream (Field-Tested)",
    "M4A4 | The Emperor (Field-Tested)",
    "USP-S | Printstream (Field-Tested)",
    "Glock-18 | Vogue (Field-Tested)",
    "Desert Eagle | Printstream (Field-Tested)",
    "Dreams & Nightmares Case",
    "Kilowatt Case",
    "Revolution Case",
    "Recoil Case",
    "Fracture Case",
    "★ Karambit | Doppler (Factory New)",
    "★ Butterfly Knife | Fade (Factory New)",
    "★ Sport Gloves | Vice (Field-Tested)",
    "★ Specialist Gloves | Marble Fade (Field-Tested)",
    "AK-47 | Inheritance (Field-Tested)",
    "AK-47 | Slate (Field-Tested)",
    "AWP | Atheris (Field-Tested)",
    "M4A1-S | Black Lotus (Field-Tested)",
    "M4A4 | Temukau (Field-Tested)",
)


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
    ordered_rest = sorted(seen)
    priority = [iid for iid in PRIORITY_SYNC_ITEMS if iid in seen]
    prio_set = set(priority)
    return priority + [iid for iid in ordered_rest if iid not in prio_set]


def _sync_workers(default: int = 4) -> int:
    try:
        return max(1, min(int(os.environ.get("AUTO_SYNC_WORKERS", str(default))), 8))
    except ValueError:
        return default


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

        # 2) 快通道：多线程并发 + 持久 Keep-Alive + 温和令牌桶同步缺失或未更新至今日的 365 日真实日线 OHLC
        sync_started = time.monotonic()
        updated_daily = 0
        failed_daily = 0
        done_count = 0
        need_daily: list[str] = []
        for item in targets:
            recs = existing_grouped.get(item)
            if recs and len(recs) >= 300 and recs[-1].date.isoformat() >= today_iso:
                done_count += 1
                continue
            need_daily.append(item)

        with _LOCK:
            _STATE["done"] = done_count
            _STATE["workers"] = _sync_workers(4)

        def _fetch_daily_one(item: str) -> tuple[str, bool, bool, str | None]:
            if _STOP_EVENT.is_set():
                return item, False, False, None
            is_new = item not in existing_grouped
            try:
                rows = load_item_kline(item, kline_type=2, refresh=False)
                return item, bool(rows), is_new, None
            except Exception as exc:
                return item, False, is_new, str(exc)[:120]

        if need_daily and not _STOP_EVENT.is_set():
            daily_workers = _sync_workers(4)
            is_cold = len(existing_grouped) < 80
            flush_step = 20 if is_cold else 100
            with ThreadPoolExecutor(max_workers=daily_workers, thread_name_prefix="sync-daily") as pool:
                futures = [pool.submit(_fetch_daily_one, item) for item in need_daily]
                for fut in as_completed(futures):
                    if _STOP_EVENT.is_set():
                        pool.shutdown(wait=False, cancel_futures=True)
                        return
                    item, ok, is_new, err = fut.result()
                    done_count += 1
                    should_flush = False
                    with _LOCK:
                        _STATE["done"] = done_count
                        _STATE["current_item"] = item
                        if ok:
                            updated_daily += 1
                            if is_new:
                                _STATE["pool_count"] = int(_STATE.get("pool_count") or 0) + 1
                            if updated_daily % flush_step == 0:
                                should_flush = True
                        elif err is not None:
                            failed_daily += 1
                            _STATE["failed"] = failed_daily
                            _STATE["last_error"] = f"{item}: {err}"
                        elapsed = max(0.1, time.monotonic() - sync_started)
                        _STATE["sync_elapsed_sec"] = round(elapsed, 1)
                        _STATE["sync_rps"] = round((updated_daily + failed_daily) / elapsed, 2)
                    if should_flush:
                        invalidate_panel_cache()

        invalidate_panel_cache()
        if updated_daily > 0:
            export_real_dataset_csv()

        # 3) 补全通道：并发补齐缺失 1 小时线微观结构（每轮最多 100 个，保持 3 线程 Keep-Alive 温和拉齐）
        hourly_done = 0
        if include_hourly and not _STOP_EVENT.is_set():
            with _LOCK:
                _STATE["phase"] = "hourly"
            _, summaries = load_real_kline_dataset()
            missing_hourly = [s.item_id for s in summaries if not s.has_hourly_micro][:100]

            def _fetch_hourly_one(item: str) -> tuple[str, bool]:
                if _STOP_EVENT.is_set():
                    return item, False
                try:
                    bars = load_item_hourly_kline(item, refresh=False)
                    return item, bool(bars)
                except Exception:
                    return item, False

            if missing_hourly:
                hourly_workers = min(3, _sync_workers(4))
                with ThreadPoolExecutor(max_workers=hourly_workers, thread_name_prefix="sync-hourly") as pool:
                    futures = [pool.submit(_fetch_hourly_one, item) for item in missing_hourly]
                    for fut in as_completed(futures):
                        if _STOP_EVENT.is_set():
                            pool.shutdown(wait=False, cancel_futures=True)
                            return
                        item, ok = fut.result()
                        if ok:
                            hourly_done += 1
                        with _LOCK:
                            _STATE["current_item"] = item
            if hourly_done > 0:
                invalidate_panel_cache()
                export_real_dataset_csv()

        # 3b) 每 30 分钟：强制并发刷新在仓饰品的最新盘中真实价格，并自动重估 AI 托管与模拟实盘账户（满 T+7 自动执行止盈止损）
        last_mtm_at: str | None = None
        if not _STOP_EVENT.is_set():
            try:
                from .ai_autopilot import load_autopilot_account, mark_autopilot_live
                from .paper_trading import load_account as load_paper_account, mark_to_market as mark_paper_mtm

                held_items: set[str] = set()
                try:
                    ap_acc = load_autopilot_account()
                    held_items.update(str(lot.get("item_id")) for lot in ap_acc.get("open_lots", []) if lot.get("item_id"))
                except Exception:
                    pass
                try:
                    p_acc = load_paper_account()
                    held_items.update(str(lot.get("item_id")) for lot in p_acc.get("positions", []) if lot.get("item_id"))
                except Exception:
                    pass

                refreshed_held = 0
                sorted_held = sorted(held_items)
                if sorted_held:
                    def _refresh_held_one(h_item: str) -> bool:
                        if _STOP_EVENT.is_set():
                            return False
                        try:
                            load_item_kline(h_item, kline_type=2, refresh=True)
                            return True
                        except Exception:
                            return False

                    with ThreadPoolExecutor(max_workers=min(4, _sync_workers(4)), thread_name_prefix="sync-held") as pool:
                        for ok in pool.map(_refresh_held_one, sorted_held):
                            if ok:
                                refreshed_held += 1
                if refreshed_held > 0:
                    invalidate_panel_cache()

                # 自动盯市更新 AI 托管账户净值与止盈止损
                mark_autopilot_live(execute_exits=True)

                # 自动盯市与自动调仓：有 ≥20 个真实标的时，自动完成到期的 T+1 挂单成交并规划今日新买单
                g_mtm, _ = load_real_kline_dataset()
                if g_mtm:
                    quotes_mtm = {iid: float(recs[-1].price) for iid, recs in g_mtm.items() if recs and recs[-1].price > 0}
                    if quotes_mtm:
                        mark_paper_mtm(quotes_mtm)
                    if len(g_mtm) >= 20:
                        try:
                            from .ai_autopilot import _latest_real_closes, step_autopilot_live

                            ap_now = load_autopilot_account()
                            as_of_d, _ = _latest_real_closes(g_mtm)
                            as_of_iso = as_of_d.isoformat()
                            has_due_pending = any(
                                str(o.get("signal_date") or "") < as_of_iso
                                for o in (ap_now.get("pending_buys") or []) + (ap_now.get("pending_sells") or [])
                            )
                            current_hour_slot = datetime.now().strftime("%Y-%m-%d %H:00")
                            need_step = (
                                str(ap_now.get("last_hourly_decision_slot") or "") != current_hour_slot
                                or str(ap_now.get("last_step_date") or "") != date.today().isoformat()
                                or has_due_pending
                            )
                            if need_step and not ap_now.get("kill_switch_triggered"):
                                # 每 1 小时自动重评并写入决策记录（不传 grouped，确保 is_real_data=True）
                                step_autopilot_live(trigger_source="hourly_auto")
                                with _LOCK:
                                    _STATE["last_hourly_decision_slot"] = current_hour_slot
                                    _STATE["last_hourly_decision_at"] = _now_iso()
                        except Exception:
                            pass
                    try:
                        from .paper_strategy import step_paper_strategy

                        step_paper_strategy(grouped=g_mtm)
                    except Exception:
                        pass
                last_mtm_at = _now_iso()
            except Exception:
                pass

            # 每 30 分钟同步刷新 SteamDT 官方大盘实时指数缓存
            try:
                from .market_overview import get_market_overview

                get_market_overview(refresh=True)
            except Exception:
                pass

            # 每 30 天（每月 1 次）自动运行多 AI 协助训练诊断与白名单参数体检
            try:
                from .monthly_ai_trainer import maybe_run_monthly_ai_training

                maybe_run_monthly_ai_training()
            except Exception:
                pass

            # 增量同步 steamdt_kline 日线缓存至 SQLite kline_daily（保持 GPU 神经模型数据源零滞后）
            try:
                from .collector.store import sync_daily_bars_from_cache

                sync_daily_bars_from_cache()
            except Exception:
                pass

            # 每日自动刷新一次三层市场情绪快照；若 hybrid_live 快照过期（非今日）同步重算
            try:
                from .market_sentiment import SENTIMENT_LATEST_FILE, build_latest_sentiment_snapshot
                from .hybrid_live import HYBRID_LIVE_FILE, generate_hybrid_live_snapshot

                today_iso = datetime.now(timezone.utc).date().isoformat()
                sent_stale = True
                if SENTIMENT_LATEST_FILE.exists():
                    s_obj = json.loads(SENTIMENT_LATEST_FILE.read_text(encoding="utf-8"))
                    sent_stale = str(s_obj.get("as_of_date") or "")[:10] < today_iso
                if sent_stale:
                    build_latest_sentiment_snapshot(g_mtm)
                hyb_stale = True
                if HYBRID_LIVE_FILE.exists():
                    h_obj = json.loads(HYBRID_LIVE_FILE.read_text(encoding="utf-8"))
                    hyb_stale = str(h_obj.get("as_of_date") or "")[:10] < today_iso
                    from .hybrid_live import LIVE_NEURAL_FILE
                    if not hyb_stale and LIVE_NEURAL_FILE.exists():
                        n_obj = json.loads(LIVE_NEURAL_FILE.read_text(encoding="utf-8"))
                        hyb_stale = str(n_obj.get("as_of_date") or "")[:10] > str(h_obj.get("neural_as_of_date") or "")[:10]
                if hyb_stale:
                    generate_hybrid_live_snapshot(g_mtm)
            except Exception:
                pass

            # 每 30 分钟批量刷新持仓与核心流动标的的多平台实时报价并归档价差历史（1 次 batch 请求）
            try:
                from .platform_compare import fetch_batch_platform_quotes

                batch_targets = sorted(held_items) if "held_items" in dir() else []
                for extra_id in list(CORE_LIQUID_ITEMS)[:30]:
                    if extra_id not in batch_targets:
                        batch_targets.append(extra_id)
                if batch_targets:
                    fetch_batch_platform_quotes(batch_targets[:50], refresh=True)
            except Exception:
                pass

            # 更新统一训练数据留存清单 manifest
            try:
                from .training_manifest import build_training_data_inventory

                build_training_data_inventory(save_manifest=True)
            except Exception:
                pass

            # 每 30 分钟自动巡检真实账户持仓（仅在满 T+7 且触发止盈/止损时生成卖出指令并推送 Webhook）
            try:
                from .real_desk import generate_real_tickets

                generate_real_tickets(max_buy_tickets=0)
            except Exception:
                pass

            # 每 30 分钟自动对在仓/关注/基准标的重新预测并追加保留历史预测曲线档案
            reforecast_meta: dict[str, Any] = {}
            try:
                from .forecast_history_30m import run_30m_system_reforecast

                rf = run_30m_system_reforecast(extra_items=sorted(held_items) if 'held_items' in dir() else [], horizon=14)
                reforecast_meta = {
                    "last_reforecast_at": _now_iso(),
                    "last_reforecast_slot": rf.get("slot_30m"),
                    "last_reforecast_count": int(rf.get("recorded") or 0),
                    "history_30m_kept": int(rf.get("archive_kept") or 0),
                }
            except Exception:
                reforecast_meta = {}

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
                    "last_mtm_at": last_mtm_at,
                    "next_run_epoch": time.time() + SYNC_INTERVAL_SECONDS,
                    **reforecast_meta,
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
        if not openapi_configured():
            with _LOCK:
                _STATE.update({"enabled": False, "running": False, "phase": "no_api_key", "last_error": "未配置 STEAMDT_API_KEY"})
            # 未配密钥时每 30 秒重试检测（避免写完密钥后干等 30 分钟！）
            if _STOP_EVENT.wait(30.0):
                return
            continue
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
