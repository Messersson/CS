"""三平台真实账户工作台（C5GAME / 悠悠有品 / 网易 BUFF）· 机构级安全半自动执行终端。

设计原则（严格合规与资金安全）：
  - **绝不保存**任何平台的登录密码、网页 Cookie 或 Steam API Key；
  - 仅允许以 **AES-256-GCM** 只写不读加密保存 **C5GAME 官方开放平台 `app-key`** 与 **通知 Webhook URL**；
  - 支持通过 C5GAME 官方开放平台 ``GET https://openapi.c5game.com/merchant/account/v2/balance`` 只读同步真实余额；
  - 指令引擎具备 **分平台真实余额预算感知 + 5 档价格分散 + 零头资金回收 + Steam T+7 解锁后跨三平台最优卖出路由**；
  - 完整维护 **外部钱包 ⇄ 三平台充提账本**（充入 0% 费，提现按平台真实费率实扣，总资产严格守恒）与每日真实净值曲线；
  - 每笔确认成交自动捕获 **17 维量化特征快照**（``entry_features`` / ``entry_analysis``），满 T+7 平仓后回流至 ``ai_trade_journal.jsonl``，
    以 **1.5× 实盘权重**反哺每 2 周递归自优化器。
"""

from __future__ import annotations

import csv
from datetime import date, datetime, timedelta, timezone
import gzip
import io
import json
import math
from pathlib import Path
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import uuid

from .config import DATA_DIR
from .real_data import get_chinese_name_map, load_real_kline_dataset
from .secret_store import (
    STEAMDT_MASTER_KEY_FILE,
    _chmod_private,
    _decrypt,
    _encrypt,
    _fingerprint,
    _load_or_create_master_key,
    _mask_secret,
    _shred_file,
)
from .security import STATE_LOCK
from .trade_journal import DEFAULT_JOURNAL_FILE, append_journal_entries

REAL_ACCOUNTS_FILE = DATA_DIR / "real_accounts.json"
C5_KEY_ENC_FILE = DATA_DIR / "c5_api_key.enc"
WEBHOOK_ENC_FILE = DATA_DIR / "alert_webhook.enc"
JOURNAL_FILE = DEFAULT_JOURNAL_FILE

C5_OPENAPI_BASE = "https://openapi.c5game.com"

PLATFORMS: dict[str, dict[str, Any]] = {
    "BUFF": {"label": "网易 BUFF", "sell_fee": 0.025, "withdraw_fee": 0.01, "has_official_api": False},
    "YOUPIN": {"label": "悠悠有品", "sell_fee": 0.020, "withdraw_fee": 0.01, "has_official_api": False},
    "C5": {"label": "C5GAME", "sell_fee": 0.020, "withdraw_fee": 0.01, "has_official_api": True},
}

PRICE_TIERS: tuple[tuple[str, str, float, float], ...] = (
    ("sub50", "超低价<¥50", 0.0, 50.0),
    ("t50_100", "几十元¥50-99", 50.0, 100.0),
    ("t100_300", "百元低¥100-299", 100.0, 300.0),
    ("t300_1000", "百元高¥300-999", 300.0, 1000.0),
    ("t1000_plus", "千元档≥¥1000", 1000.0, 1e12),
)

DEFAULT_STRATEGY: dict[str, Any] = {
    "take_profit_pct": 0.12,
    "stop_loss_pct": 0.08,
    "max_single_weight": 0.30,
    "max_buy_tickets": 6,
    "diversify_tiers": True,
    "allow_cross_deposit_hint": True,
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_date(val: str) -> date:
    return date.fromisoformat(str(val)[:10])


def _price_tier(px: float) -> tuple[str, str]:
    p = float(px)
    for key, label, lo, hi in PRICE_TIERS:
        if lo <= p < hi:
            return key, label
    return "t1000_plus", "千元档≥¥1000"


def _sanitize_secret_msg(msg: str, secret: str) -> str:
    s = str(msg or "")
    if secret and len(secret) >= 4:
        s = s.replace(secret, "***")
    return re.sub(r"(app-key=)[^&\s]+", r"\1***", s)


# ==================== 加密凭证（C5 官方 API Key & 通知 Webhook） ====================


def save_c5_api_key(
    app_key: str,
    app_secret: str = "",
    *,
    enc_file: Path = C5_KEY_ENC_FILE,
    master_key_file: Path = STEAMDT_MASTER_KEY_FILE,
) -> dict[str, Any]:
    clean_k = str(app_key or "").strip()
    clean_s = str(app_secret or "").strip()
    if len(clean_k) < 6 or any(c.isspace() for c in clean_k):
        raise ValueError("C5GAME app-key 格式无效（长度至少 6 位且不含空格）")
    if clean_s and any(c.isspace() for c in clean_s):
        raise ValueError("C5GAME app-secret 不能包含空格或换行")

    mk, _ = _load_or_create_master_key(create=True, master_key_file=master_key_file)
    assert mk is not None
    raw_json = json.dumps({"app_key": clean_k, "app_secret": clean_s}, ensure_ascii=False)
    token, cipher_name = _encrypt(raw_json, mk)
    payload = {
        "version": 2 if cipher_name == "AES-256-GCM" else 1,
        "cipher": cipher_name,
        "ciphertext": token,
        "masked_key": _mask_secret(clean_k),
        "has_secret": bool(clean_s),
        "fingerprint": _fingerprint(clean_k),
        "updated_at": _now_iso(),
    }
    enc_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = enc_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(enc_file)
    _chmod_private(enc_file)
    return get_c5_key_status(enc_file=enc_file, master_key_file=master_key_file)


def _read_c5_credentials_internal(
    *,
    enc_file: Path = C5_KEY_ENC_FILE,
    master_key_file: Path = STEAMDT_MASTER_KEY_FILE,
) -> tuple[str, str] | None:
    if not enc_file.exists():
        return None
    try:
        payload = json.loads(enc_file.read_text(encoding="utf-8"))
        mk, _ = _load_or_create_master_key(create=False, master_key_file=master_key_file)
        if not mk:
            return None
        plain = _decrypt(str(payload.get("ciphertext") or ""), mk)
        if not plain:
            return None
        obj = json.loads(plain)
        ak = str(obj.get("app_key") or "").strip()
        sk = str(obj.get("app_secret") or "").strip()
        return (ak, sk) if ak else None
    except Exception:
        return None


def get_c5_key_status(
    *,
    enc_file: Path = C5_KEY_ENC_FILE,
    master_key_file: Path = STEAMDT_MASTER_KEY_FILE,
) -> dict[str, Any]:
    if not enc_file.exists():
        return {
            "configured": False,
            "encrypted": False,
            "cipher": "AES-256-GCM",
            "masked_key": "",
            "has_secret": False,
            "fingerprint": "",
            "updated_at": None,
            "viewable": False,
            "label": "未配置 C5 官方 OpenAPI 密钥（仅用于只读同步，不存密码/Cookie）",
        }
    try:
        payload = json.loads(enc_file.read_text(encoding="utf-8"))
        usable = _read_c5_credentials_internal(enc_file=enc_file, master_key_file=master_key_file) is not None
        return {
            "configured": usable,
            "encrypted": True,
            "cipher": str(payload.get("cipher") or "AES-256-GCM"),
            "masked_key": str(payload.get("masked_key") or "••••"),
            "has_secret": bool(payload.get("has_secret")),
            "fingerprint": str(payload.get("fingerprint") or ""),
            "updated_at": payload.get("updated_at"),
            "viewable": False,
            "label": "已加密保存（不可还原查看 · 支持官方余额只读同步）" if usable else "密文存在但主密钥不匹配",
        }
    except (OSError, json.JSONDecodeError):
        return {"configured": False, "encrypted": False, "viewable": False, "label": "密钥文件读取异常"}


def clear_c5_api_key(*, enc_file: Path = C5_KEY_ENC_FILE, master_key_file: Path = STEAMDT_MASTER_KEY_FILE) -> dict[str, Any]:
    _shred_file(enc_file)
    return get_c5_key_status(enc_file=enc_file, master_key_file=master_key_file)


def fetch_c5_balance_readonly(
    *,
    enc_file: Path = C5_KEY_ENC_FILE,
    master_key_file: Path = STEAMDT_MASTER_KEY_FILE,
    base_url: str = C5_OPENAPI_BASE,
) -> dict[str, Any]:
    """调用 C5GAME 官方开放平台 ``GET /merchant/account/v2/balance`` 只读查询余额（零明文泄露）。"""
    creds = _read_c5_credentials_internal(enc_file=enc_file, master_key_file=master_key_file)
    if not creds:
        return {"ok": False, "error": "尚未配置有效的 C5GAME 官方 app-key"}
    app_key, _ = creds
    url = f"{base_url.rstrip('/')}/merchant/account/v2/balance?app-key={quote(app_key)}"
    req = Request(
        url,
        headers={
            "Accept": "application/json",
            "Accept-Encoding": "gzip, deflate",
            "User-Agent": "cs-skin-quant/1.17",
        },
        method="GET",
    )
    try:
        with urlopen(req, timeout=10) as resp:
            raw_bytes = resp.read()
            enc_hdr = (resp.headers.get("Content-Encoding") or "").lower()
            if "gzip" in enc_hdr or raw_bytes[:2] == b"\x1f\x8b":
                raw_bytes = gzip.decompress(raw_bytes)
            data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        ok_flag = bool(data.get("success")) or str(data.get("errorCode") or data.get("code") or "") in {"0", "200"}
        if not ok_flag:
            err_msg = str(data.get("errorMsg") or data.get("message") or data.get("msg") or "C5 接口返回未授权或错误")
            return {"ok": False, "error": _sanitize_secret_msg(err_msg, app_key)[:180]}
        d_field = data.get("data")
        bal_val: float | None = None
        if isinstance(d_field, (int, float, str)):
            try:
                bal_val = float(d_field)
            except ValueError:
                bal_val = None
        elif isinstance(d_field, dict):
            for k in ("balance", "amount", "availableBalance", "money", "cash"):
                if d_field.get(k) is not None:
                    try:
                        bal_val = float(d_field[k])
                        break
                    except (TypeError, ValueError):
                        continue
        if bal_val is None:
            return {"ok": False, "error": "C5 接口连通，但未解析到余额字段"}
        return {"ok": True, "balance": round(max(0.0, bal_val), 2), "checked_at": _now_iso()}
    except HTTPError as exc:
        body_txt = ""
        try:
            raw_err = exc.read()
            if raw_err[:2] == b"\x1f\x8b":
                raw_err = gzip.decompress(raw_err)
            body_txt = raw_err.decode("utf-8", errors="replace")[:140]
        except Exception:
            pass
        return {"ok": False, "error": _sanitize_secret_msg(f"C5 HTTP {exc.code}: {body_txt}", app_key)}
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": _sanitize_secret_msg(f"连接 C5 官方接口失败：{exc}", app_key)[:180]}


def sync_c5_balance_to_ledger(
    *,
    path: Path = REAL_ACCOUNTS_FILE,
    enc_file: Path = C5_KEY_ENC_FILE,
    master_key_file: Path = STEAMDT_MASTER_KEY_FILE,
) -> dict[str, Any]:
    res = fetch_c5_balance_readonly(enc_file=enc_file, master_key_file=master_key_file)
    if not res.get("ok"):
        return {**res, "desk": build_real_desk_snapshot(path=path)}
    bal = float(res["balance"])
    acc = load_real_accounts(path)
    _ensure_account_schema(acc)
    prev_c5 = float(acc["balances"].get("C5", 0.0))
    acc["balances"]["C5"] = bal
    # 若首次同步且累计投入本金低于当前现金总和，自动对齐本金基准以免虚增假盈利
    tot_cash = sum(float(acc["balances"].get(k, 0.0)) for k in ("BUFF", "YOUPIN", "C5"))
    inv_cost = sum(float(l.get("cost_basis", 0.0)) for l in acc.get("holdings", []))
    if float(acc.get("total_deposited", 0.0)) <= 0.0 and (tot_cash + inv_cost) > 0:
        acc["total_deposited"] = round(tot_cash + inv_cost, 2)
    elif bal > prev_c5 and float(acc.get("total_deposited", 0.0)) < (tot_cash + inv_cost - float(acc.get("realized_pnl", 0.0))):
        acc["total_deposited"] = round(float(acc["total_deposited"]) + (bal - prev_c5), 2)
    acc["last_c5_sync_at"] = res["checked_at"]
    _record_equity_point(acc)
    save_real_accounts(acc, path)
    return {"ok": True, "balance": bal, "checked_at": res["checked_at"], "desk": build_real_desk_snapshot(path=path)}


def save_webhook_config(
    url: str,
    channel: str = "feishu",
    *,
    enc_file: Path = WEBHOOK_ENC_FILE,
    master_key_file: Path = STEAMDT_MASTER_KEY_FILE,
) -> dict[str, Any]:
    clean_url = str(url or "").strip()
    if not (clean_url.startswith("https://") or clean_url.startswith("http://")):
        raise ValueError("Webhook 地址必须以 https:// 或 http:// 开头")
    ch = str(channel or "feishu").strip().lower()
    if ch not in {"feishu", "dingtalk", "wecom", "serverchan", "generic"}:
        ch = "generic"

    mk, _ = _load_or_create_master_key(create=True, master_key_file=master_key_file)
    assert mk is not None
    raw_json = json.dumps({"url": clean_url, "channel": ch}, ensure_ascii=False)
    token, cipher_name = _encrypt(raw_json, mk)
    host_hint = clean_url.split("/")[2] if len(clean_url.split("/")) >= 3 else ""
    payload = {
        "version": 2 if cipher_name == "AES-256-GCM" else 1,
        "channel": ch,
        "cipher": cipher_name,
        "ciphertext": token,
        "masked_url": f"{host_hint}/••••{clean_url[-4:]}" if len(clean_url) > 8 else "••••",
        "fingerprint": _fingerprint(clean_url),
        "updated_at": _now_iso(),
    }
    enc_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = enc_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(enc_file)
    _chmod_private(enc_file)
    return get_webhook_status(enc_file=enc_file)


def get_webhook_status(*, enc_file: Path = WEBHOOK_ENC_FILE) -> dict[str, Any]:
    if not enc_file.exists():
        return {"configured": False, "channel": "feishu", "masked_url": "", "encrypted": False, "viewable": False}
    try:
        payload = json.loads(enc_file.read_text(encoding="utf-8"))
        return {
            "configured": True,
            "channel": str(payload.get("channel") or "feishu"),
            "cipher": str(payload.get("cipher") or "AES-256-GCM"),
            "masked_url": str(payload.get("masked_url") or "••••"),
            "fingerprint": str(payload.get("fingerprint") or ""),
            "encrypted": True,
            "updated_at": payload.get("updated_at"),
            "viewable": False,
        }
    except (OSError, json.JSONDecodeError):
        return {"configured": False, "channel": "feishu", "masked_url": "", "encrypted": False, "viewable": False}


def clear_webhook_config(*, enc_file: Path = WEBHOOK_ENC_FILE) -> dict[str, Any]:
    _shred_file(enc_file)
    return get_webhook_status(enc_file=enc_file)


def send_webhook_alert(
    title: str,
    content: str,
    *,
    enc_file: Path = WEBHOOK_ENC_FILE,
    master_key_file: Path = STEAMDT_MASTER_KEY_FILE,
) -> dict[str, Any]:
    if not enc_file.exists():
        return {"ok": False, "error": "尚未配置通知 Webhook"}
    try:
        payload = json.loads(enc_file.read_text(encoding="utf-8"))
        mk, _ = _load_or_create_master_key(create=False, master_key_file=master_key_file)
        if not mk:
            return {"ok": False, "error": "主密钥缺失，无法解密 Webhook"}
        raw = _decrypt(str(payload.get("ciphertext") or ""), mk)
        if not raw:
            return {"ok": False, "error": "Webhook 解密失败"}
        cfg = json.loads(raw)
        url = str(cfg.get("url") or "")
        ch = str(cfg.get("channel") or "generic")
        text = f"【CS QUANT PRO】{title}\n{content}"
        if ch == "feishu":
            body_obj: dict[str, Any] = {"msg_type": "text", "content": {"text": text}}
        elif ch == "dingtalk":
            body_obj = {"msgtype": "text", "text": {"content": text}}
        elif ch == "wecom":
            body_obj = {"msgtype": "text", "text": {"content": text}}
        elif ch == "serverchan":
            body_obj = {"title": title, "desp": content}
        else:
            body_obj = {"title": title, "content": content}

        req = Request(
            url,
            data=json.dumps(body_obj, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=8) as resp:
            return {"ok": 200 <= resp.status < 300, "status": resp.status, "channel": ch}
    except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": f"发送失败：{str(exc)[:160]}"}


# ==================== 三平台真实账户账本、外部钱包与半自动指令单 ====================


def _default_ledger() -> dict[str, Any]:
    return {
        "updated_at": _now_iso(),
        "balances": {"BUFF": 0.0, "YOUPIN": 0.0, "C5": 0.0},
        "wallet_balance": 0.0,
        "total_deposited": 0.0,
        "total_withdrawn_gross": 0.0,
        "total_withdrawn_net": 0.0,
        "total_withdraw_fees_paid": 0.0,
        "wallet_ledger": [],
        "strategy": dict(DEFAULT_STRATEGY),
        "realized_pnl": 0.0,
        "total_fees_paid": 0.0,
        "holdings": [],
        "tickets": [],
        "fills": [],
        "equity_curve": [],
        "last_c5_sync_at": None,
    }


def _ensure_account_schema(acc: dict[str, Any]) -> None:
    acc.setdefault("balances", {"BUFF": 0.0, "YOUPIN": 0.0, "C5": 0.0})
    for k in ("BUFF", "YOUPIN", "C5"):
        acc["balances"].setdefault(k, 0.0)
    acc.setdefault("holdings", [])
    acc.setdefault("tickets", [])
    acc.setdefault("fills", [])
    acc.setdefault("realized_pnl", 0.0)
    acc.setdefault("total_fees_paid", 0.0)
    acc.setdefault("wallet_balance", 0.0)
    acc.setdefault("total_withdrawn_gross", 0.0)
    acc.setdefault("total_withdrawn_net", 0.0)
    acc.setdefault("total_withdraw_fees_paid", 0.0)
    acc.setdefault("wallet_ledger", [])
    acc.setdefault("equity_curve", [])
    strat = dict(DEFAULT_STRATEGY)
    if isinstance(acc.get("strategy"), dict):
        strat.update(acc["strategy"])
    acc["strategy"] = strat
    if "total_deposited" not in acc or acc.get("total_deposited") is None:
        tot_cash = sum(float(acc["balances"].get(k, 0.0)) for k in ("BUFF", "YOUPIN", "C5"))
        inv_cost = sum(float(l.get("cost_basis", 0.0)) for l in acc.get("holdings", []))
        acc["total_deposited"] = round(tot_cash + inv_cost, 2)


def load_real_accounts(path: Path = REAL_ACCOUNTS_FILE) -> dict[str, Any]:
    with STATE_LOCK:
        if not path.exists():
            acc = _default_ledger()
            save_real_accounts(acc, path)
            return acc
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "balances" in data:
                _ensure_account_schema(data)
                return data
        except (OSError, json.JSONDecodeError):
            pass
        acc = _default_ledger()
        save_real_accounts(acc, path)
        return acc


def save_real_accounts(acc: dict[str, Any], path: Path = REAL_ACCOUNTS_FILE) -> None:
    with STATE_LOCK:
        _ensure_account_schema(acc)
        acc["updated_at"] = _now_iso()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(acc, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)


def _record_equity_point(
    acc: dict[str, Any],
    latest_px: dict[str, float] | None = None,
) -> None:
    today_s = date.today().isoformat()
    tot_cash = sum(float(acc["balances"].get(k, 0.0)) for k in ("BUFF", "YOUPIN", "C5"))
    mv = 0.0
    for lot in acc.get("holdings", []):
        px = float((latest_px or {}).get(lot["item_id"], lot.get("buy_price", 0.0)))
        mv += px * int(lot.get("qty", 1))
    w_bal = float(acc.get("wallet_balance", 0.0))
    tot_eq = round(tot_cash + mv + w_bal, 2)
    pt = {
        "date": today_s,
        "total_with_wallet": tot_eq,
        "in_platform_equity": round(tot_cash + mv, 2),
        "cash": round(tot_cash, 2),
        "inventory_value": round(mv, 2),
        "wallet_balance": round(w_bal, 2),
        "total_deposited": round(float(acc.get("total_deposited", 0.0)), 2),
    }
    curve = acc.setdefault("equity_curve", [])
    if curve and curve[-1].get("date") == today_s:
        curve[-1] = pt
    else:
        curve.append(pt)
    if len(curve) > 365:
        acc["equity_curve"] = curve[-365:]


def _resolve_item_id(raw_item: str, grouped: dict[str, list[Any]] | None = None) -> str:
    """支持直接输入英文 marketHashName 或中文饰品名，自动对齐到标准 item_id。"""
    s = str(raw_item or "").strip()
    if not s:
        return ""
    if grouped is None:
        try:
            grouped, _ = load_real_kline_dataset()
        except Exception:
            grouped = {}
    if not grouped:
        return s
    if s in grouped:
        return s
    low = s.lower()
    for iid in grouped:
        if iid.lower() == low:
            return iid
    zh_map = get_chinese_name_map(list(grouped.keys()))
    for iid, zh in zh_map.items():
        if zh == s or zh.lower() == low:
            return iid
    for iid, zh in zh_map.items():
        if low in zh.lower() or low in iid.lower():
            return iid
    return s


def _lookup_17d_signal(
    item_id: str,
    grouped: dict[str, list[Any]] | None,
) -> tuple[dict[str, Any], list[float]]:
    """提取标的在最新真实交易日的 17 维特征与子模型概率 ``(analysis, features)``（严格零前视）。"""
    if not grouped or item_id not in grouped:
        return {}, []
    try:
        from .ai_autopilot import _fit_engines_as_of, _prepare_panel_data, _score_universe

        panel = _prepare_panel_data(grouped)
        all_dates = panel.get("dates") or []
        if not all_dates:
            return {}, []
        as_of = all_dates[-1]
        bundle = _fit_engines_as_of(panel, as_of, 7, "blend")
        scores = _score_universe(bundle, panel, as_of)
        sc = scores.get(item_id)
        if not sc:
            return {}, []
        analysis = {
            "p_up": sc.get("p_up"),
            "p_lr": sc.get("p_lr"),
            "p_hgb": sc.get("p_hgb"),
            "p_et": sc.get("p_et"),
            "edge": sc.get("edge"),
            "exp_ret": sc.get("exp_ret"),
            "vol_30d": sc.get("vol"),
            "driver": sc.get("driver"),
        }
        feats = [float(x) for x in (sc.get("features") or [])]
        return analysis, feats
    except Exception:
        return {}, []


def _record_journal_safely(
    entries: list[dict[str, Any]],
    is_real_env: bool,
    journal_path: Path | None = None,
) -> None:
    if not entries or (not is_real_env and journal_path is None):
        return
    try:
        append_journal_entries(entries, journal_path=journal_path or JOURNAL_FILE)
    except Exception:
        pass


def update_real_strategy(
    strategy: dict[str, Any],
    *,
    path: Path = REAL_ACCOUNTS_FILE,
) -> dict[str, Any]:
    acc = load_real_accounts(path)
    st = acc["strategy"]
    if "take_profit_pct" in strategy and strategy["take_profit_pct"] is not None:
        v = float(strategy["take_profit_pct"])
        st["take_profit_pct"] = round(max(0.02, min(2.0, v / 100.0 if v > 1.5 else v)), 4)
    if "stop_loss_pct" in strategy and strategy["stop_loss_pct"] is not None:
        v = float(strategy["stop_loss_pct"])
        st["stop_loss_pct"] = round(max(0.02, min(0.80, v / 100.0 if v > 0.9 else v)), 4)
    if "max_single_weight" in strategy and strategy["max_single_weight"] is not None:
        v = float(strategy["max_single_weight"])
        st["max_single_weight"] = round(max(0.05, min(1.0, v / 100.0 if v > 1.0 else v)), 4)
    if "max_buy_tickets" in strategy and strategy["max_buy_tickets"] is not None:
        st["max_buy_tickets"] = max(1, min(30, int(strategy["max_buy_tickets"])))
    if "diversify_tiers" in strategy:
        st["diversify_tiers"] = bool(strategy["diversify_tiers"])
    if "allow_cross_deposit_hint" in strategy:
        st["allow_cross_deposit_hint"] = bool(strategy["allow_cross_deposit_hint"])
    save_real_accounts(acc, path)
    return build_real_desk_snapshot(path=path)


def update_platform_balances(
    balances: dict[str, float],
    *,
    sync_capital: bool = True,
    path: Path = REAL_ACCOUNTS_FILE,
) -> dict[str, Any]:
    acc = load_real_accounts(path)
    old_cash = sum(float(acc["balances"].get(k, 0.0)) for k in ("BUFF", "YOUPIN", "C5"))
    for k in ("BUFF", "YOUPIN", "C5"):
        if k in balances and balances[k] not in (None, ""):
            val = round(max(0.0, float(balances[k])), 2)
            acc["balances"][k] = val
    new_cash = sum(float(acc["balances"].get(k, 0.0)) for k in ("BUFF", "YOUPIN", "C5"))
    if sync_capital:
        inv_cost = sum(float(l.get("cost_basis", 0.0)) for l in acc.get("holdings", []))
        if float(acc.get("total_deposited", 0.0)) <= 0.0:
            acc["total_deposited"] = round(new_cash + inv_cost, 2)
        else:
            # 直接校准现金余额时，同步按现金差额调整累计投入本金，防止校准余额被误算为盈亏
            delta = new_cash - old_cash
            acc["total_deposited"] = round(max(0.0, float(acc["total_deposited"]) + delta), 2)
    _record_equity_point(acc)
    save_real_accounts(acc, path)
    return build_real_desk_snapshot(path=path)


def transfer_real_wallet(
    *,
    direction: str,
    platform: str,
    amount: float,
    note: str = "",
    path: Path = REAL_ACCOUNTS_FILE,
) -> dict[str, Any]:
    """外部钱包 ⇄ 指定平台资金划转（充值 0% 费；提现按平台真实提现费率实扣一次）。"""
    plat = str(platform or "BUFF").strip().upper()
    if plat not in PLATFORMS:
        raise ValueError("platform 仅支持 BUFF / YOUPIN / C5")
    amt = round(float(amount or 0.0), 2)
    if amt <= 0:
        raise ValueError("划转金额必须大于 0")
    act = str(direction or "").strip().lower()
    if act not in {"deposit", "withdraw"}:
        raise ValueError("direction 仅支持 deposit 或 withdraw")

    acc = load_real_accounts(path)
    pmeta = PLATFORMS[plat]
    cur_bal = float(acc["balances"].get(plat, 0.0))

    if act == "deposit":
        w_bal = float(acc.get("wallet_balance", 0.0))
        from_wallet = round(min(w_bal, amt), 2) if w_bal > 0 else 0.0
        fresh_ext = round(max(0.0, amt - from_wallet), 2)
        acc["balances"][plat] = round(cur_bal + amt, 2)
        acc["wallet_balance"] = round(max(0.0, w_bal - from_wallet), 2)
        acc["total_deposited"] = round(float(acc.get("total_deposited", 0.0)) + fresh_ext, 2)
        rec = {
            "id": uuid.uuid4().hex[:8],
            "timestamp": _now_iso(),
            "date": date.today().isoformat(),
            "type": "DEPOSIT",
            "platform": plat,
            "platform_label": pmeta["label"],
            "amount": amt,
            "fee": 0.0,
            "net_amount": amt,
            "platform_cash_after": acc["balances"][plat],
            "wallet_balance_after": round(float(acc.get("wallet_balance", 0.0)), 2),
            "note": note.strip() or f"充入 {pmeta['label']}（0% 手续费）",
        }
    else:
        if amt > cur_bal + 1e-6:
            raise ValueError(f"{pmeta['label']} 可用余额不足（申请提现 ¥{amt:.2f}，当前可用 ¥{cur_bal:.2f}）")
        amt = min(amt, cur_bal)
        w_rate = float(pmeta["withdraw_fee"])
        fee = round(amt * w_rate, 2)
        net_amt = round(amt - fee, 2)
        acc["balances"][plat] = round(max(0.0, cur_bal - amt), 2)
        acc["wallet_balance"] = round(float(acc.get("wallet_balance", 0.0)) + net_amt, 2)
        acc["total_withdrawn_gross"] = round(float(acc.get("total_withdrawn_gross", 0.0)) + amt, 2)
        acc["total_withdrawn_net"] = round(float(acc.get("total_withdrawn_net", 0.0)) + net_amt, 2)
        acc["total_withdraw_fees_paid"] = round(float(acc.get("total_withdraw_fees_paid", 0.0)) + fee, 2)
        rec = {
            "id": uuid.uuid4().hex[:8],
            "timestamp": _now_iso(),
            "date": date.today().isoformat(),
            "type": "WITHDRAW",
            "platform": plat,
            "platform_label": pmeta["label"],
            "amount": amt,
            "fee": fee,
            "fee_rate": w_rate,
            "net_amount": net_amt,
            "platform_cash_after": acc["balances"][plat],
            "wallet_balance_after": acc["wallet_balance"],
            "note": note.strip() or f"从 {pmeta['label']} 提现至钱包（实扣 {w_rate*100:.1f}% 提现费 ¥{fee:.2f}）",
        }

    acc.setdefault("wallet_ledger", []).append(rec)
    _record_equity_point(acc)
    save_real_accounts(acc, path)
    return build_real_desk_snapshot(path=path)


def add_manual_holding(
    *,
    platform: str,
    item_id: str,
    qty: int,
    buy_price: float,
    buy_date: str | None = None,
    note: str = "",
    deduct_cash: bool = False,
    path: Path = REAL_ACCOUNTS_FILE,
) -> dict[str, Any]:
    plat = str(platform or "BUFF").strip().upper()
    if plat not in PLATFORMS:
        raise ValueError("platform 仅支持 BUFF / YOUPIN / C5")
    is_real_env = path == REAL_ACCOUNTS_FILE
    grouped = None
    if is_real_env:
        try:
            grouped, _ = load_real_kline_dataset()
        except Exception:
            grouped = None
    iid = _resolve_item_id(item_id, grouped) if is_real_env else str(item_id or "").strip()
    if not iid:
        raise ValueError("请选择或输入饰品名称")
    q = max(1, int(qty))
    px = round(float(buy_price), 2)
    if px <= 0:
        raise ValueError("买入价格必须大于 0")
    bd = _parse_date(buy_date) if buy_date else date.today()
    unlock = bd + timedelta(days=7)
    cost = round(px * q, 2)

    acc = load_real_accounts(path)
    if deduct_cash:
        bal = float(acc["balances"].get(plat, 0.0))
        if cost > bal + 1e-6:
            raise ValueError(f"{PLATFORMS[plat]['label']} 余额不足以扣减 ¥{cost:.2f}（当前 ¥{bal:.2f}）")
        acc["balances"][plat] = round(bal - cost, 2)
    else:
        # 录入已有场外持仓时同步计入本金基数，防止把存量持仓市值误计为纯利润
        acc["total_deposited"] = round(float(acc.get("total_deposited", 0.0)) + cost, 2)

    analysis, feats = _lookup_17d_signal(iid, grouped) if is_real_env else ({}, [])
    tier_k, tier_lbl = _price_tier(px)
    acc["holdings"].append(
        {
            "lot_id": uuid.uuid4().hex[:8],
            "platform": plat,
            "item_id": iid,
            "qty": q,
            "buy_price": px,
            "cost_basis": cost,
            "buy_date": bd.isoformat(),
            "unlock_date": unlock.isoformat(),
            "price_tier": tier_k,
            "price_tier_label": tier_lbl,
            "entry_prob": analysis.get("p_up"),
            "entry_analysis": analysis,
            "entry_features": feats,
            "note": str(note or "手工录入真实持仓").strip()[:120],
            "created_at": _now_iso(),
        }
    )
    _record_equity_point(acc)
    save_real_accounts(acc, path)
    return build_real_desk_snapshot(path=path, grouped=grouped)


def import_holdings_csv(
    csv_text: str,
    *,
    path: Path = REAL_ACCOUNTS_FILE,
) -> dict[str, Any]:
    """批量导入持仓 CSV（支持列：``platform,item_id,qty,buy_price,buy_date,note``，中英文名均可）。"""
    raw = str(csv_text or "").strip().lstrip("\ufeff")
    if not raw:
        raise ValueError("CSV 内容不能为空")
    is_real_env = path == REAL_ACCOUNTS_FILE
    grouped = None
    if is_real_env:
        try:
            grouped, _ = load_real_kline_dataset()
        except Exception:
            grouped = None

    acc = load_real_accounts(path)
    reader = csv.reader(io.StringIO(raw))
    imported = 0
    for idx, row in enumerate(reader):
        cols = [c.strip() for c in row if c is not None]
        if not cols or not any(cols):
            continue
        first_low = cols[0].lower()
        if idx == 0 and first_low in {"platform", "平台"}:
            continue
        if len(cols) < 4:
            raise ValueError(f"第 {idx + 1} 行格式错误：至少需要「平台,饰品名,数量,买入单价」4 列")
        p_raw = cols[0].upper()
        plat_alias = {"网易BUFF": "BUFF", "BUFF": "BUFF", "悠悠有品": "YOUPIN", "悠悠": "YOUPIN", "UU": "YOUPIN", "YOUPIN": "YOUPIN", "C5": "C5", "C5GAME": "C5"}
        plat = plat_alias.get(p_raw.replace(" ", ""), p_raw)
        if plat not in PLATFORMS:
            raise ValueError(f"第 {idx + 1} 行平台不支持：{cols[0]}（仅支持 BUFF / YOUPIN / C5）")
        iid = _resolve_item_id(cols[1], grouped) if is_real_env else cols[1]
        qty = max(1, int(float(cols[2])))
        px = round(float(cols[3]), 2)
        if px <= 0:
            raise ValueError(f"第 {idx + 1} 行买入单价必须大于 0")
        bd = _parse_date(cols[4]) if len(cols) >= 5 and cols[4] else date.today()
        note = cols[5][:120] if len(cols) >= 6 and cols[5] else "CSV 批量导入"
        cost = round(px * qty, 2)
        tier_k, tier_lbl = _price_tier(px)
        acc["holdings"].append(
            {
                "lot_id": uuid.uuid4().hex[:8],
                "platform": plat,
                "item_id": iid,
                "qty": qty,
                "buy_price": px,
                "cost_basis": cost,
                "buy_date": bd.isoformat(),
                "unlock_date": (bd + timedelta(days=7)).isoformat(),
                "price_tier": tier_k,
                "price_tier_label": tier_lbl,
                "entry_analysis": {},
                "entry_features": [],
                "note": note,
                "created_at": _now_iso(),
            }
        )
        acc["total_deposited"] = round(float(acc.get("total_deposited", 0.0)) + cost, 2)
        imported += 1

    if imported == 0:
        raise ValueError("未解析到任何有效持仓行")
    _record_equity_point(acc)
    save_real_accounts(acc, path)
    snap = build_real_desk_snapshot(path=path, grouped=grouped)
    snap["imported_count"] = imported
    return snap


def _three_platform_quote_book(
    item_ids: list[str],
    fallback_px: dict[str, float],
    *,
    fetch_live: bool = False,
) -> dict[str, dict[str, Any]]:
    """查询三平台（BUFF / YOUPIN / C5）各饰品在售价、最优买与最优卖出平台。"""
    out: dict[str, dict[str, Any]] = {}
    if not item_ids:
        return out
    raw_map: dict[str, list[dict[str, Any]]] = {}
    try:
        from . import platform_compare as pc

        if fetch_live:
            raw_map = pc.fetch_batch_platform_quotes(item_ids[:50], refresh=False)
        else:
            pc._ensure_disk_loaded()
            with pc._LOCK:
                raw_map = {iid: pc._QUOTE_CACHE[iid][1] for iid in item_ids if iid in pc._QUOTE_CACHE}
    except Exception:
        raw_map = {}

    for iid in item_ids:
        fb = float(fallback_px.get(iid, 0.0))
        by_p: dict[str, float] = {}
        for q in raw_map.get(iid, []):
            pcode = str(q.get("platform") or "").upper()
            spx = float(q.get("sell_price") or 0.0)
            scnt = int(q.get("sell_count") or 0)
            if pcode in PLATFORMS and spx > 0 and scnt > 0:
                by_p[pcode] = round(spx, 2)
        if not by_p and fb > 0:
            by_p = {k: round(fb, 2) for k in ("BUFF", "YOUPIN", "C5")}
        if not by_p:
            continue
        best_buy_p = min(by_p.keys(), key=lambda p: by_p[p])
        best_sell_in_p = max(by_p.keys(), key=lambda p: by_p[p] * (1.0 - PLATFORMS[p]["sell_fee"]))
        best_sell_out_p = max(
            by_p.keys(),
            key=lambda p: by_p[p] * (1.0 - PLATFORMS[p]["sell_fee"]) * (1.0 - PLATFORMS[p]["withdraw_fee"]),
        )
        out[iid] = {
            "prices": by_p,
            "best_buy_platform": best_buy_p,
            "best_buy_price": by_p[best_buy_p],
            "best_sell_in_platform": best_sell_in_p,
            "best_sell_in_price": by_p[best_sell_in_p],
            "best_sell_in_net": round(by_p[best_sell_in_p] * (1.0 - PLATFORMS[best_sell_in_p]["sell_fee"]), 2),
            "best_sell_out_platform": best_sell_out_p,
            "best_sell_out_price": by_p[best_sell_out_p],
            "best_sell_out_net": round(
                by_p[best_sell_out_p]
                * (1.0 - PLATFORMS[best_sell_out_p]["sell_fee"])
                * (1.0 - PLATFORMS[best_sell_out_p]["withdraw_fee"]),
                2,
            ),
        }
    return out


def generate_real_tickets(
    *,
    max_buy_tickets: int | None = None,
    strategy_overrides: dict[str, Any] | None = None,
    grouped: dict[str, list[Any]] | None = None,
    path: Path = REAL_ACCOUNTS_FILE,
) -> dict[str, Any]:
    """分平台余额感知 + 5 档价格分散 + T+7 跨三平台最优卖出指令生成引擎。"""
    acc = load_real_accounts(path)
    if strategy_overrides:
        update_real_strategy(strategy_overrides, path=path)
        acc = load_real_accounts(path)
    strat = acc["strategy"]
    tp_line = float(strat.get("take_profit_pct", 0.12))
    sl_line = float(strat.get("stop_loss_pct", 0.08))
    max_w = float(strat.get("max_single_weight", 0.30))
    diversify = bool(strat.get("diversify_tiers", True))
    allow_hint = bool(strat.get("allow_cross_deposit_hint", True))
    buy_cap = int(strat.get("max_buy_tickets", 6)) if max_buy_tickets is None else max(0, int(max_buy_tickets))

    is_real_env = grouped is None and path == REAL_ACCOUNTS_FILE
    if grouped is None:
        try:
            grouped, _ = load_real_kline_dataset()
        except Exception:
            grouped = {}
    zh_map = get_chinese_name_map(list(grouped.keys())) if grouped else {}
    latest_px = {iid: float(recs[-1].price) for iid, recs in grouped.items() if recs and recs[-1].price > 0}
    today = date.today()

    existing_pending_keys = {
        (t["action"], t["item_id"], t.get("lot_id", ""))
        for t in acc.get("tickets", [])
        if t.get("status") == "PENDING"
    }

    # 1) 已解锁持仓跨三平台最优卖出扫描（Steam 解锁后可在任意平台挂售，选净到手最高平台！）
    hold_ids = sorted({str(l["item_id"]) for l in acc.get("holdings", []) if l.get("item_id")})
    hold_quotes = _three_platform_quote_book(hold_ids, latest_px, fetch_live=is_real_env)

    new_tickets: list[dict[str, Any]] = []
    for lot in acc.get("holdings", []):
        unlock_d = _parse_date(lot["unlock_date"])
        if today < unlock_d:
            continue
        iid = str(lot["item_id"])
        qbook = hold_quotes.get(iid)
        orig_plat = str(lot["platform"]).upper()
        orig_meta = PLATFORMS.get(orig_plat, PLATFORMS["BUFF"])
        if qbook:
            sell_plat = str(qbook["best_sell_in_platform"])
            sell_px = float(qbook["best_sell_in_price"])
            net_unit = float(qbook["best_sell_in_net"])
            orig_px = float(qbook["prices"].get(orig_plat, sell_px))
            orig_net_unit = orig_px * (1.0 - orig_meta["sell_fee"])
            extra_gain = round((net_unit - orig_net_unit) * int(lot["qty"]), 2)
        else:
            sell_plat = orig_plat
            sell_px = float(latest_px.get(iid, lot["buy_price"]))
            net_unit = sell_px * (1.0 - orig_meta["sell_fee"])
            extra_gain = 0.0

        smeta = PLATFORMS[sell_plat]
        est_net_ret = (net_unit - float(lot["buy_price"])) / max(float(lot["buy_price"]), 1e-6)
        if est_net_ret >= tp_line or est_net_ret <= -sl_line:
            key = ("SELL", iid, lot["lot_id"])
            if key in existing_pending_keys:
                continue
            trig = f"达到止盈线 ≥+{tp_line*100:.0f}%" if est_net_ret >= tp_line else f"触发止损线 ≤-{sl_line*100:.0f}%"
            route_tip = (
                f"（跨平台优选 {smeta['label']} 卖，比原 {orig_meta['label']} 多收 ¥{extra_gain:.2f}）"
                if (sell_plat != orig_plat and extra_gain > 0.5)
                else f"（已过 T+7，建议在 {smeta['label']} 挂售）"
            )
            new_tickets.append(
                {
                    "ticket_id": uuid.uuid4().hex[:8],
                    "action": "SELL",
                    "lot_id": lot["lot_id"],
                    "item_id": iid,
                    "display_name": zh_map.get(iid, iid),
                    "platform": sell_plat,
                    "origin_platform": orig_plat,
                    "platform_label": smeta["label"],
                    "suggested_price": round(sell_px, 2),
                    "qty": int(lot["qty"]),
                    "est_sell_platform": sell_plat,
                    "est_sell_fee_rate": smeta["sell_fee"],
                    "est_withdraw_fee_rate": smeta["withdraw_fee"],
                    "est_net_return": round(est_net_ret, 4),
                    "reason": f"{trig}，扣 {smeta['sell_fee']*100:.1f}% 卖出费后净收益 {est_net_ret*100:+.2f}%{route_tip}",
                    "status": "PENDING",
                    "created_at": _now_iso(),
                }
            )
            existing_pending_keys.add(key)

    # 2) 分平台可用现金 + 多价格档位分散 + 零头资金回收生成低买指令单
    rem_by_plat = {
        k: round(float(acc["balances"].get(k, 0.0)), 2)
        for k in ("BUFF", "YOUPIN", "C5")
    }
    # 扣除已挂出的 PENDING BUY 冻结预算，避免重复超配同一平台现金
    for pt in acc.get("tickets", []):
        if pt.get("status") == "PENDING" and pt.get("action") == "BUY":
            pk = str(pt.get("platform") or "").upper()
            if pk in rem_by_plat:
                rem_by_plat[pk] = max(0.0, round(rem_by_plat[pk] - float(pt.get("suggested_price", 0.0)) * int(pt.get("qty", 1)), 2))

    avail_total = sum(rem_by_plat.values())
    inv_mv_now = sum(float(latest_px.get(l["item_id"], l["buy_price"])) * int(l["qty"]) for l in acc.get("holdings", []))
    total_eq_now = max(avail_total + inv_mv_now, 100.0)
    single_cap = max(50.0, total_eq_now * max_w)

    if buy_cap > 0 and avail_total >= 10.0 and grouped:
        cands: list[dict[str, Any]] = []
        panel_scores: dict[str, dict[str, Any]] = {}
        try:
            from .ai_autopilot import _fit_engines_as_of, _prepare_panel_data, _score_universe

            panel = _prepare_panel_data(grouped)
            all_dates = panel.get("dates") or []
            if all_dates:
                as_of = all_dates[-1]
                bundle = _fit_engines_as_of(panel, as_of, 7, "blend")
                panel_scores = _score_universe(bundle, panel, as_of)
        except Exception:
            panel_scores = {}

        held_ids = {l["item_id"] for l in acc.get("holdings", [])}
        held_tiers: dict[str, int] = {}
        for l in acc.get("holdings", []):
            tk, _ = _price_tier(float(latest_px.get(l["item_id"], l["buy_price"])))
            held_tiers[tk] = held_tiers.get(tk, 0) + 1

        raw_pool: list[tuple[str, float, dict[str, Any]]] = []
        for iid, sc in panel_scores.items():
            if iid in held_ids or ("BUY", iid, "") in existing_pending_keys:
                continue
            px0 = float(latest_px.get(iid, 0.0))
            if px0 <= 0:
                continue
            exp_r = float(sc.get("exp_ret") or 0.0)
            edge = float(sc.get("edge") or 0.0)
            net_est = (1.0 + exp_r) * 0.98 - 1.0
            if edge < 0.06 or net_est <= 0.002:
                continue
            rank_sc = net_est * max(0.05, edge)
            raw_pool.append((iid, rank_sc, sc))

        raw_pool.sort(key=lambda x: x[1], reverse=True)
        top_ids = [x[0] for x in raw_pool[:45]]
        qbook_map = _three_platform_quote_book(top_ids, latest_px, fetch_live=is_real_env)

        for iid, _, sc in raw_pool[:45]:
            qb = qbook_map.get(iid)
            if not qb:
                continue
            prices_3 = qb["prices"]
            # 在当前余额买得起的平台中选在售价最低的一家
            affordable_plats = [p for p, px in prices_3.items() if rem_by_plat.get(p, 0.0) >= px and px <= single_cap]
            if not affordable_plats:
                continue
            exec_plat = min(affordable_plats, key=lambda p: prices_3[p])
            exec_px = float(prices_3[exec_plat])
            cheapest_plat = str(qb["best_buy_platform"])
            cheapest_px = float(qb["best_buy_price"])
            sell_plat = str(qb["best_sell_in_platform"])
            smeta = PLATFORMS[sell_plat]
            exp_r = float(sc.get("exp_ret") or 0.0)
            # 考虑买入价与未来在最优平台卖出的预期净收益率
            sell_anchor = float(qb["best_sell_in_price"])
            true_net_ret = ((sell_anchor * (1.0 + exp_r) * (1.0 - smeta["sell_fee"])) / exec_px) - 1.0
            if true_net_ret <= 0.002:
                continue
            tk, tlbl = _price_tier(exec_px)
            hint = ""
            if allow_hint and cheapest_plat != exec_plat and cheapest_px < exec_px * 0.98:
                save_unit = round(exec_px - cheapest_px, 2)
                hint = f"提示：{PLATFORMS[cheapest_plat]['label']} 现价更低 ¥{cheapest_px:.2f}（单件省 ¥{save_unit:.2f}，充值后可改选该平台）"
            cands.append(
                {
                    "iid": iid,
                    "sc": sc,
                    "prices_3": prices_3,
                    "exec_plat": exec_plat,
                    "exec_px": exec_px,
                    "sell_plat": sell_plat,
                    "true_net_ret": true_net_ret,
                    "rank_score": true_net_ret * max(0.05, float(sc.get("edge") or 0.0)),
                    "tier": tk,
                    "tier_label": tlbl,
                    "cross_hint": hint,
                }
            )

        cands.sort(key=lambda x: x["rank_score"], reverse=True)

        # 分层挑选：先覆盖未持有的价格档位，再按收益×跨档系数补齐
        picked: list[dict[str, Any]] = []
        picked_ids: set[str] = set()
        tier_cnt = dict(held_tiers)

        def _pick_usable(cand: dict[str, Any]) -> tuple[str, float] | None:
            aff = [p for p, px in cand["prices_3"].items() if rem_by_plat.get(p, 0.0) >= px and px <= single_cap]
            if not aff:
                return None
            bp = min(aff, key=lambda p: cand["prices_3"][p])
            return bp, float(cand["prices_3"][bp])

        if diversify:
            by_t: dict[str, list[dict[str, Any]]] = {}
            for c in cands:
                by_t.setdefault(c["tier"], []).append(c)
            uncov = [t for t, _, _, _ in PRICE_TIERS if t in by_t and tier_cnt.get(t, 0) == 0]
            uncov.sort(key=lambda t: by_t[t][0]["rank_score"], reverse=True)
            for t in uncov:
                if len(picked) >= buy_cap:
                    break
                for c in by_t[t]:
                    res_p = _pick_usable(c)
                    if res_p:
                        bp, bpx = res_p
                        c["exec_plat"] = bp
                        c["exec_px"] = bpx
                        rem_by_plat[bp] = round(rem_by_plat[bp] - bpx, 2)
                        c["qty"] = 1
                        picked.append(c)
                        picked_ids.add(c["iid"])
                        tier_cnt[t] = tier_cnt.get(t, 0) + 1
                        break

        while len(picked) < buy_cap:
            best_c = None
            best_val = -1.0
            best_pair: tuple[str, float] | None = None
            for c in cands:
                if c["iid"] in picked_ids:
                    continue
                res_p = _pick_usable(c)
                if not res_p:
                    continue
                pen = (0.85 ** tier_cnt.get(c["tier"], 0)) if diversify else 1.0
                val = c["rank_score"] * pen
                if val > best_val:
                    best_val = val
                    best_c = c
                    best_pair = res_p
            if best_c is None or best_pair is None:
                break
            bp, bpx = best_pair
            best_c["exec_plat"] = bp
            best_c["exec_px"] = bpx
            best_c["qty"] = 1
            rem_by_plat[bp] = round(rem_by_plat[bp] - bpx, 2)
            picked.append(best_c)
            picked_ids.add(best_c["iid"])
            tier_cnt[best_c["tier"]] = tier_cnt.get(best_c["tier"], 0) + 1

        # 零头现金回收：在各平台剩余可用现金与单品上限内逐件增加购入件数
        while True:
            best_add = None
            best_val = -1.0
            for c in picked:
                bp = c["exec_plat"]
                bpx = c["exec_px"]
                if rem_by_plat.get(bp, 0.0) + 1e-9 < bpx:
                    continue
                if (c["qty"] + 1) * bpx > single_cap + 1e-9:
                    continue
                val = c["rank_score"] / ((c["qty"] + 1) ** 0.45)
                if val > best_val:
                    best_val = val
                    best_add = c
            if best_add is None:
                break
            bp = best_add["exec_plat"]
            best_add["qty"] += 1
            rem_by_plat[bp] = round(rem_by_plat[bp] - best_add["exec_px"], 2)

        for c in picked:
            iid = c["iid"]
            sc = c["sc"]
            bp = c["exec_plat"]
            sp = c["sell_plat"]
            pmeta = PLATFORMS[bp]
            smeta = PLATFORMS[sp]
            analysis = {
                "p_up": sc.get("p_up"),
                "p_lr": sc.get("p_lr"),
                "p_hgb": sc.get("p_hgb"),
                "p_et": sc.get("p_et"),
                "edge": sc.get("edge"),
                "exp_ret": sc.get("exp_ret"),
                "vol_30d": sc.get("vol"),
                "driver": sc.get("driver"),
                "price_tier": c["tier"],
                "buy_platform": bp,
                "best_sell_platform": sp,
            }
            feats = [float(x) for x in (sc.get("features") or [])]
            reason_parts = [
                f"[{c['tier_label']}] P(UP)={float(sc.get('p_up') or 0.5)*100:.0f}% · {sc.get('driver') or '量价共振'}",
                f"建议 {pmeta['label']} 买 → 满 T+7 优选 {smeta['label']} 卖",
            ]
            if c["cross_hint"]:
                reason_parts.append(c["cross_hint"])
            new_tickets.append(
                {
                    "ticket_id": uuid.uuid4().hex[:8],
                    "action": "BUY",
                    "lot_id": "",
                    "item_id": iid,
                    "display_name": zh_map.get(iid, iid),
                    "platform": bp,
                    "platform_label": pmeta["label"],
                    "suggested_price": round(c["exec_px"], 2),
                    "qty": int(c["qty"]),
                    "price_tier": c["tier"],
                    "price_tier_label": c["tier_label"],
                    "est_sell_platform": sp,
                    "est_sell_platform_label": smeta["label"],
                    "est_sell_fee_rate": smeta["sell_fee"],
                    "est_withdraw_fee_rate": smeta["withdraw_fee"],
                    "est_net_return": round(c["true_net_ret"], 4),
                    "cross_hint": c["cross_hint"],
                    "entry_analysis": analysis,
                    "entry_features": feats,
                    "reason": " · ".join(reason_parts),
                    "status": "PENDING",
                    "created_at": _now_iso(),
                }
            )

    if new_tickets:
        # 可选：为新生成的实盘建议单附加多 AI 联合趋势与风险意见（严格仅作人工确认参考）
        if is_real_env:
            try:
                from .ai_committee import evaluate_committee_for_decision, get_committee_settings

                c_cfg = get_committee_settings()
                if c_cfg.get("realdesk_enabled"):
                    t_ids = [t["item_id"] for t in new_tickets if t.get("item_id")]
                    c_res = evaluate_committee_for_decision(
                        t_ids,
                        mode=str(c_cfg.get("realdesk_mode") or "advisory"),
                        horizon=7,
                        platform="buff",
                        profile_ids=list(c_cfg.get("profile_ids") or []),
                        source="real_desk",
                        as_of_date=today.isoformat(),
                    )
                    ops = c_res.get("opinions") or {}
                    vetoed = set(c_res.get("vetoed_items") or [])
                    for t in new_tickets:
                        op = ops.get(t["item_id"])
                        if op:
                            t["ai_opinion"] = {
                                "action": op.get("action"),
                                "target_price": op.get("target_price"),
                                "expected_return": op.get("expected_return"),
                                "net_return_sell_fee_only": op.get("net_return_sell_fee_only"),
                                "smart_money_attitude": op.get("smart_money_attitude"),
                                "votes": op.get("votes"),
                                "model_count": op.get("model_count"),
                                "summary": op.get("summary"),
                                "buy_advice": op.get("buy_advice"),
                                "vetoed": t["item_id"] in vetoed,
                            }
                            v_txt = f" · AI {op.get('action')} ({(op.get('votes') or {}).get('BUY', 0)}买/{(op.get('votes') or {}).get('SELL', 0)}卖)"
                            if t["item_id"] in vetoed:
                                v_txt += " ⚠看空警示"
                            t["reason"] = f"{t.get('reason', '')}{v_txt}"
            except Exception:
                pass
        acc.setdefault("tickets", []).extend(new_tickets)
        save_real_accounts(acc, path)
        if is_real_env and get_webhook_status().get("configured"):
            lines = [f"- [{t['action']}] {t['display_name']} ×{t['qty']} @¥{t['suggested_price']} ({t['platform_label']})" for t in new_tickets[:8]]
            send_webhook_alert(f"新增 {len(new_tickets)} 条待执行指令单", "\n".join(lines))
    return build_real_desk_snapshot(path=path, grouped=grouped)


def confirm_ticket_execution(
    ticket_id: str,
    actual_price: float,
    *,
    actual_qty: int | None = None,
    actual_platform: str | None = None,
    note: str = "",
    path: Path = REAL_ACCOUNTS_FILE,
    journal_path: Path | None = None,
) -> dict[str, Any]:
    """人工在官方 App 成交后回写确认（BUY 0% 费 + T+7 锁定；SELL 支持跨平台结算并回流 17 维训练样本）。"""
    acc = load_real_accounts(path)
    ticket = next((t for t in acc.get("tickets", []) if t["ticket_id"] == ticket_id), None)
    if not ticket or ticket.get("status") != "PENDING":
        raise ValueError("指令单不存在或已处理")

    px = round(float(actual_price), 2)
    if px <= 0:
        raise ValueError("实际成交价必须大于 0")
    plat = str(actual_platform or ticket["platform"]).strip().upper()
    if plat not in PLATFORMS:
        plat = ticket["platform"]
    qty = max(1, int(actual_qty or ticket["qty"]))
    today = date.today()
    pmeta = PLATFORMS[plat]
    is_real_env = path == REAL_ACCOUNTS_FILE
    grouped = None
    if is_real_env:
        try:
            grouped, _ = load_real_kline_dataset()
        except Exception:
            grouped = None

    if ticket["action"] == "BUY":
        cost = round(px * qty, 2)
        bal = float(acc["balances"].get(plat, 0.0))
        if cost > bal + 1e-6:
            raise ValueError(f"{pmeta['label']} 余额不足（需 ¥{cost:.2f}，当前 ¥{bal:.2f}，请先充值或校准该平台余额）")
        acc["balances"][plat] = round(bal - cost, 2)
        unlock = today + timedelta(days=7)
        analysis = ticket.get("entry_analysis") or {}
        feats = ticket.get("entry_features") or []
        if not feats and is_real_env:
            analysis, feats = _lookup_17d_signal(ticket["item_id"], grouped)
        tk, tlbl = _price_tier(px)
        lot_id = uuid.uuid4().hex[:8]
        lot = {
            "lot_id": lot_id,
            "platform": plat,
            "item_id": ticket["item_id"],
            "qty": qty,
            "buy_price": px,
            "cost_basis": cost,
            "buy_date": today.isoformat(),
            "unlock_date": unlock.isoformat(),
            "price_tier": tk,
            "price_tier_label": tlbl,
            "entry_prob": analysis.get("p_up"),
            "entry_analysis": analysis,
            "entry_features": feats,
            "note": note.strip() or ticket.get("reason", ""),
            "created_at": _now_iso(),
        }
        acc["holdings"].append(lot)
        ticket["status"] = "CONFIRMED"
        ticket["executed_at"] = _now_iso()
        ticket["actual_price"] = px
        ticket["actual_qty"] = qty
        ticket["actual_platform"] = plat
        acc["fills"].append(
            {
                "date": today.isoformat(),
                "action": "BUY",
                "platform": plat,
                "item_id": ticket["item_id"],
                "qty": qty,
                "price": px,
                "fee": 0.0,
                "pnl": 0.0,
                "note": note.strip() or "指令确认买入",
            }
        )
        _record_journal_safely(
            [
                {
                    "account_mode": "real_desk_live",
                    "engine": "blend",
                    "platform": plat.lower(),
                    "trade_lock_days": 7,
                    "action": "BUY",
                    "lot_id": lot_id,
                    "item_id": ticket["item_id"],
                    "signal_date": today.isoformat(),
                    "exec_date": today.isoformat(),
                    "exec_price_basis": "real_user_fill",
                    "raw_market_price": px,
                    "exec_price": px,
                    "qty": qty,
                    "notional": cost,
                    "trade_fee": 0.0,
                    "slippage_fee": 0.0,
                    "unlock_date": unlock.isoformat(),
                    "p_up": analysis.get("p_up"),
                    "buy_reason": ticket.get("reason", ""),
                    "buy_analysis": analysis,
                    "features": feats,
                }
            ],
            is_real_env,
            journal_path=journal_path,
        )
    else:
        lot_id = ticket.get("lot_id")
        lot = next((l for l in acc.get("holdings", []) if l["lot_id"] == lot_id), None)
        if not lot:
            raise ValueError("对应持仓已不存在")
        hold_days = (today - _parse_date(lot["buy_date"])).days
        if today < _parse_date(lot["unlock_date"]) or hold_days < 7:
            raise ValueError(f"该持仓仍在 T+7 冷却期（解锁日 {lot['unlock_date']}）")
        sell_qty = min(int(lot["qty"]), qty)
        gross = px * sell_qty
        fee = round(gross * pmeta["sell_fee"], 2)
        net_proc = round(gross - fee, 2)
        cost_part = round(float(lot["buy_price"]) * sell_qty, 2)
        pnl = round(net_proc - cost_part, 2)
        net_ret = round(pnl / max(cost_part, 1e-6), 4)

        acc["balances"][plat] = round(float(acc["balances"].get(plat, 0.0)) + net_proc, 2)
        acc["total_fees_paid"] = round(float(acc["total_fees_paid"]) + fee, 2)
        acc["realized_pnl"] = round(float(acc["realized_pnl"]) + pnl, 2)
        if sell_qty >= int(lot["qty"]):
            acc["holdings"] = [l for l in acc["holdings"] if l["lot_id"] != lot_id]
        else:
            lot["qty"] = int(lot["qty"]) - sell_qty
            lot["cost_basis"] = round(float(lot["buy_price"]) * lot["qty"], 2)
        ticket["status"] = "CONFIRMED"
        ticket["executed_at"] = _now_iso()
        ticket["actual_price"] = px
        ticket["actual_qty"] = sell_qty
        ticket["actual_platform"] = plat
        ticket["net_pnl"] = pnl
        acc["fills"].append(
            {
                "date": today.isoformat(),
                "action": "SELL",
                "platform": plat,
                "item_id": ticket["item_id"],
                "qty": sell_qty,
                "price": px,
                "fee": fee,
                "pnl": pnl,
                "note": note.strip() or f"指令确认卖出（原 {lot.get('platform', plat)} 买）",
            }
        )
        _record_journal_safely(
            [
                {
                    "account_mode": "real_desk_live",
                    "engine": "blend",
                    "platform": plat.lower(),
                    "trade_lock_days": 7,
                    "action": "SELL",
                    "lot_id": lot["lot_id"],
                    "item_id": ticket["item_id"],
                    "signal_date": lot["buy_date"],
                    "exec_date": today.isoformat(),
                    "exec_price_basis": "real_user_fill",
                    "raw_market_price": px,
                    "exec_price": round(net_proc / max(sell_qty, 1), 2),
                    "qty": sell_qty,
                    "notional": net_proc,
                    "trade_fee": fee,
                    "slippage_fee": 0.0,
                    "entry_date": lot["buy_date"],
                    "entry_raw_price": lot["buy_price"],
                    "hold_days": hold_days,
                    "exit_reason": "REAL_DESK_TICKET_SELL",
                    "gross_return": round((px / max(float(lot["buy_price"]), 1e-6)) - 1.0, 4),
                    "net_pnl": pnl,
                    "net_return": net_ret,
                    "label_win": 1 if pnl > 0 else 0,
                    "p_up": lot.get("entry_prob"),
                    "buy_reason": lot.get("note", ""),
                    "entry_analysis": lot.get("entry_analysis") or {},
                    "entry_features": lot.get("entry_features") or [],
                }
            ],
            is_real_env,
            journal_path=journal_path,
        )

    _record_equity_point(acc)
    save_real_accounts(acc, path)
    return build_real_desk_snapshot(path=path, grouped=grouped)


def cancel_ticket(ticket_id: str, *, path: Path = REAL_ACCOUNTS_FILE) -> dict[str, Any]:
    acc = load_real_accounts(path)
    for t in acc.get("tickets", []):
        if t["ticket_id"] == ticket_id and t.get("status") == "PENDING":
            t["status"] = "CANCELLED"
            t["executed_at"] = _now_iso()
            break
    save_real_accounts(acc, path)
    return build_real_desk_snapshot(path=path)


def clear_pending_tickets(*, path: Path = REAL_ACCOUNTS_FILE) -> dict[str, Any]:
    acc = load_real_accounts(path)
    now = _now_iso()
    for t in acc.get("tickets", []):
        if t.get("status") == "PENDING":
            t["status"] = "CANCELLED"
            t["executed_at"] = now
    save_real_accounts(acc, path)
    return build_real_desk_snapshot(path=path)


def platform_search_url(platform: str, item_id: str) -> str:
    q = quote(str(item_id or "").strip())
    p = str(platform or "BUFF").upper()
    if p == "C5":
        return f"https://www.c5game.com/csgo?keyword={q}"
    if p == "YOUPIN":
        return f"https://www.youpin898.com/market/csgo?search={q}"
    return f"https://buff.163.com/market/csgo#tab=selling&page_num=1&search={q}"


def sell_holding_manual(
    lot_id: str,
    actual_price: float,
    *,
    actual_qty: int | None = None,
    actual_platform: str | None = None,
    note: str = "",
    path: Path = REAL_ACCOUNTS_FILE,
    journal_path: Path | None = None,
) -> dict[str, Any]:
    """手工卖出已过 T+7 的真实持仓（支持跨平台卖出，实扣该卖出平台手续费并回流 17 维训练样本）。"""
    acc = load_real_accounts(path)
    lot = next((l for l in acc.get("holdings", []) if l["lot_id"] == lot_id), None)
    if not lot:
        raise ValueError("持仓记录不存在")
    today = date.today()
    hold_days = (today - _parse_date(lot["buy_date"])).days
    if today < _parse_date(lot["unlock_date"]) or hold_days < 7:
        raise ValueError(f"该持仓仍在 T+7 冷却期（解锁日 {lot['unlock_date']}）")
    px = round(float(actual_price), 2)
    if px <= 0:
        raise ValueError("实际卖出价必须大于 0")
    plat = str(actual_platform or lot["platform"]).strip().upper()
    if plat not in PLATFORMS:
        plat = lot["platform"]
    pmeta = PLATFORMS[plat]
    sell_qty = min(int(lot["qty"]), max(1, int(actual_qty or lot["qty"])))
    gross = px * sell_qty
    fee = round(gross * pmeta["sell_fee"], 2)
    net_proc = round(gross - fee, 2)
    cost_part = round(float(lot["buy_price"]) * sell_qty, 2)
    pnl = round(net_proc - cost_part, 2)
    net_ret = round(pnl / max(cost_part, 1e-6), 4)

    acc["balances"][plat] = round(float(acc["balances"].get(plat, 0.0)) + net_proc, 2)
    acc["total_fees_paid"] = round(float(acc["total_fees_paid"]) + fee, 2)
    acc["realized_pnl"] = round(float(acc["realized_pnl"]) + pnl, 2)
    if sell_qty >= int(lot["qty"]):
        acc["holdings"] = [l for l in acc.get("holdings", []) if l["lot_id"] != lot_id]
    else:
        lot["qty"] = int(lot["qty"]) - sell_qty
        lot["cost_basis"] = round(float(lot["buy_price"]) * lot["qty"], 2)
    acc.setdefault("fills", []).append(
        {
            "date": today.isoformat(),
            "action": "SELL",
            "platform": plat,
            "item_id": lot["item_id"],
            "qty": sell_qty,
            "price": px,
            "fee": fee,
            "pnl": pnl,
            "note": note.strip() or "手工平仓",
        }
    )
    _record_journal_safely(
        [
            {
                "account_mode": "real_desk_live",
                "engine": "blend",
                "platform": plat.lower(),
                "trade_lock_days": 7,
                "action": "SELL",
                "lot_id": lot["lot_id"],
                "item_id": lot["item_id"],
                "signal_date": lot["buy_date"],
                "exec_date": today.isoformat(),
                "exec_price_basis": "real_user_fill",
                "raw_market_price": px,
                "exec_price": round(net_proc / max(sell_qty, 1), 2),
                "qty": sell_qty,
                "notional": net_proc,
                "trade_fee": fee,
                "slippage_fee": 0.0,
                "entry_date": lot["buy_date"],
                "entry_raw_price": lot["buy_price"],
                "hold_days": hold_days,
                "exit_reason": "REAL_DESK_MANUAL_SELL",
                "gross_return": round((px / max(float(lot["buy_price"]), 1e-6)) - 1.0, 4),
                "net_pnl": pnl,
                "net_return": net_ret,
                "label_win": 1 if pnl > 0 else 0,
                "p_up": lot.get("entry_prob"),
                "buy_reason": lot.get("note", ""),
                "entry_analysis": lot.get("entry_analysis") or {},
                "entry_features": lot.get("entry_features") or [],
            }
        ],
        path == REAL_ACCOUNTS_FILE,
        journal_path=journal_path,
    )
    _record_equity_point(acc)
    save_real_accounts(acc, path)
    return build_real_desk_snapshot(path=path)


def delete_holding_manual(lot_id: str, *, path: Path = REAL_ACCOUNTS_FILE) -> dict[str, Any]:
    """删除误录持仓（同步退回当时计入的存量本金基数，不修改现金余额与已实现盈亏）。"""
    acc = load_real_accounts(path)
    target = next((l for l in acc.get("holdings", []) if l["lot_id"] == lot_id), None)
    if not target:
        raise ValueError("未找到对应持仓记录")
    acc["holdings"] = [l for l in acc.get("holdings", []) if l["lot_id"] != lot_id]
    if "手工录入" in str(target.get("note") or "") or "批量导入" in str(target.get("note") or ""):
        acc["total_deposited"] = round(max(0.0, float(acc.get("total_deposited", 0.0)) - float(target.get("cost_basis", 0.0))), 2)
    _record_equity_point(acc)
    save_real_accounts(acc, path)
    return build_real_desk_snapshot(path=path)


def export_real_fills_csv(*, path: Path = REAL_ACCOUNTS_FILE) -> str:
    acc = load_real_accounts(path)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["date", "action", "platform", "item_id", "qty", "price", "fee", "net_pnl", "note"])
    for f in acc.get("fills", []):
        writer.writerow(
            [
                f.get("date", ""),
                f.get("action", ""),
                f.get("platform", ""),
                f.get("item_id", ""),
                f.get("qty", ""),
                f.get("price", ""),
                f.get("fee", ""),
                f.get("pnl", ""),
                f.get("note", ""),
            ]
        )
    return buf.getvalue()


def build_real_desk_snapshot(
    *,
    path: Path = REAL_ACCOUNTS_FILE,
    grouped: dict[str, list[Any]] | None = None,
) -> dict[str, Any]:
    acc = load_real_accounts(path)
    if grouped is None:
        try:
            grouped, _ = load_real_kline_dataset()
        except Exception:
            grouped = {}
    latest_px = {iid: float(recs[-1].price) for iid, recs in grouped.items() if recs and recs[-1].price > 0}
    zh_map = get_chinese_name_map(list(grouped.keys())) if grouped else {}
    today = date.today()

    hold_ids = sorted({str(l["item_id"]) for l in acc.get("holdings", []) if l.get("item_id")})
    qbook_map = _three_platform_quote_book(hold_ids, latest_px, fetch_live=False)

    total_cash = round(sum(float(acc["balances"].get(k, 0.0)) for k in ("BUFF", "YOUPIN", "C5")), 2)
    wallet_bal = round(float(acc.get("wallet_balance", 0.0)), 2)
    total_dep = round(float(acc.get("total_deposited", 0.0)), 2)
    paid_w_fees = round(float(acc.get("total_withdraw_fees_paid", 0.0)), 2)

    inv_mv = 0.0
    inv_cost = 0.0
    unlocked_mv = 0.0
    locked_mv = 0.0
    est_exit_fees = 0.0
    est_inv_withdraw_fees = 0.0
    holdings_out: list[dict[str, Any]] = []

    for lot in acc.get("holdings", []):
        iid = str(lot["item_id"])
        plat = str(lot["platform"]).upper()
        pmeta = PLATFORMS.get(plat, PLATFORMS["BUFF"])
        qb = qbook_map.get(iid)
        if qb:
            best_sp = str(qb["best_sell_in_platform"])
            mark = float(qb["best_sell_in_price"])
            best_smeta = PLATFORMS[best_sp]
            best_sell_net_unit = float(qb["best_sell_in_net"])
        else:
            best_sp = plat
            mark = float(latest_px.get(iid, lot["buy_price"]))
            best_smeta = pmeta
            best_sell_net_unit = round(mark * (1.0 - pmeta["sell_fee"]), 2)

        q = int(lot["qty"])
        mv = round(mark * q, 2)
        cost = round(float(lot["cost_basis"]), 2)
        upnl = round(mv - cost, 2)
        net_after_sell = round(best_sell_net_unit * q, 2)
        net_sell_pnl = round(net_after_sell - cost, 2)
        sfee = max(0.0, mv - net_after_sell)
        wfee = net_after_sell * best_smeta["withdraw_fee"]
        unlock = _parse_date(lot["unlock_date"])
        days_left = max(0, (unlock - today).days)
        is_unlocked = days_left == 0

        inv_mv += mv
        inv_cost += cost
        if is_unlocked:
            unlocked_mv += mv
        else:
            locked_mv += mv
        est_exit_fees += sfee
        est_inv_withdraw_fees += wfee
        tk, tlbl = _price_tier(float(lot["buy_price"]))
        holdings_out.append(
            {
                **lot,
                "display_name": zh_map.get(iid, iid),
                "platform_label": pmeta["label"],
                "best_sell_platform": best_sp,
                "best_sell_platform_label": best_smeta["label"],
                "best_sell_fee_rate": best_smeta["sell_fee"],
                "price_tier": lot.get("price_tier") or tk,
                "price_tier_label": lot.get("price_tier_label") or tlbl,
                "mark_price": round(mark, 2),
                "market_value": mv,
                "unrealized_pnl": upnl,
                "unrealized_return": round(upnl / cost, 4) if cost > 0 else 0.0,
                "est_net_sell_pnl": net_sell_pnl,
                "est_net_sell_return": round(net_sell_pnl / cost, 4) if cost > 0 else 0.0,
                "days_to_unlock": days_left,
                "unlocked": is_unlocked,
                "search_url": platform_search_url(best_sp, iid),
            }
        )

    cash_w_fee = sum(float(acc["balances"].get(k, 0.0)) * PLATFORMS[k]["withdraw_fee"] for k in ("BUFF", "YOUPIN", "C5"))
    in_plat_equity = round(total_cash + inv_mv, 2)
    total_with_wallet = round(in_plat_equity + wallet_bal, 2)
    in_plat_cash_out = max(0.0, in_plat_equity - est_exit_fees - est_inv_withdraw_fees - cash_w_fee)
    cash_out_with_wallet = round(in_plat_cash_out + wallet_bal, 2)

    base_cap = total_dep if total_dep > 0 else in_plat_equity
    net_pnl_in_plat = round(total_with_wallet - base_cap, 2) if base_cap > 0 else 0.0
    net_ret_in_plat = round(net_pnl_in_plat / base_cap, 4) if base_cap > 0 else 0.0
    net_pnl_cash_out = round(cash_out_with_wallet - base_cap, 2) if base_cap > 0 else 0.0
    net_ret_cash_out = round(net_pnl_cash_out / base_cap, 4) if base_cap > 0 else 0.0

    sell_fills = [f for f in acc.get("fills", []) if f.get("action") == "SELL"]
    win_sells = [f for f in sell_fills if float(f.get("pnl", 0.0)) > 0]
    win_rate = round(len(win_sells) / len(sell_fills), 4) if sell_fills else None

    pending = [t for t in acc.get("tickets", []) if t.get("status") == "PENDING"]
    done = [t for t in reversed(acc.get("tickets", [])[-40:]) if t.get("status") != "PENDING"]

    _record_equity_point(acc, latest_px)

    return {
        "updated_at": acc.get("updated_at"),
        "last_c5_sync_at": acc.get("last_c5_sync_at"),
        "platforms_meta": PLATFORMS,
        "strategy": acc.get("strategy", dict(DEFAULT_STRATEGY)),
        "balances": {k: round(float(acc["balances"].get(k, 0.0)), 2) for k in ("BUFF", "YOUPIN", "C5")},
        "wallet": {
            "wallet_balance": wallet_bal,
            "total_deposited": total_dep,
            "total_withdrawn_gross": round(float(acc.get("total_withdrawn_gross", 0.0)), 2),
            "total_withdrawn_net": round(float(acc.get("total_withdrawn_net", 0.0)), 2),
            "total_withdraw_fees_paid": paid_w_fees,
            "ledger": list(reversed((acc.get("wallet_ledger") or [])[-25:])),
        },
        "summary": {
            "total_cash": total_cash,
            "wallet_balance": wallet_bal,
            "total_deposited": total_dep,
            "inventory_value": round(inv_mv, 2),
            "inventory_cost": round(inv_cost, 2),
            "unlocked_value": round(unlocked_mv, 2),
            "locked_value": round(locked_mv, 2),
            "total_equity": in_plat_equity,
            "total_with_wallet_equity": total_with_wallet,
            "unrealized_pnl": round(inv_mv - inv_cost, 2),
            "realized_pnl": round(float(acc.get("realized_pnl", 0.0)), 2),
            "total_fees_paid": round(float(acc.get("total_fees_paid", 0.0)), 2),
            "total_withdraw_fees_paid": paid_w_fees,
            "est_exit_sell_fee": round(est_exit_fees, 2),
            "est_inv_withdraw_fee": round(est_inv_withdraw_fees, 2),
            "est_cash_withdraw_fee": round(cash_w_fee, 2),
            "cash_out_equity": round(in_plat_cash_out, 2),
            "cash_out_with_wallet_equity": cash_out_with_wallet,
            "in_platform_net_pnl": net_pnl_in_plat,
            "in_platform_return": net_ret_in_plat,
            "cash_out_net_pnl": net_pnl_cash_out,
            "cash_out_return": net_ret_cash_out,
            "holding_count": len(holdings_out),
            "pending_ticket_count": len(pending),
            "pending_buy_count": sum(1 for t in pending if t.get("action") == "BUY"),
            "pending_sell_count": sum(1 for t in pending if t.get("action") == "SELL"),
            "fill_count": len(acc.get("fills", [])),
            "closed_sell_count": len(sell_fills),
            "win_rate": win_rate,
        },
        "equity_curve": (acc.get("equity_curve") or [])[-120:],
        "holdings": holdings_out,
        "pending_tickets": [
            {**t, "search_url": platform_search_url(t.get("platform", "BUFF"), t.get("item_id", ""))}
            for t in pending
        ],
        "ticket_history": done[:20],
        "fills": list(reversed(acc.get("fills", [])[-50:])),
        "c5_api": get_c5_key_status(),
        "webhook": get_webhook_status(),
    }

