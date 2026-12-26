"""三平台真实账户工作台（C5GAME / 悠悠有品 / 网易 BUFF）· 安全半自动执行。

设计原则（严格合规与资金安全）：
  - **绝不保存**任何平台的登录密码、网页 Cookie 或 Steam API Key；
  - 仅允许以 **AES-256-GCM** 只写不读加密保存 **C5GAME 官方开放平台 `app-key`** 与 **通知 Webhook URL**；
  - 资金与成交执行采用 **AI 生成跨平台指令单 → 用户在官方 App 下单 → 回页面点「我已成交」** 模式，
    自动更新三平台真实余额与持仓、启动 T+7 解锁倒计时，并将真实成交回流至训练数据库。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import csv
import io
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

REAL_ACCOUNTS_FILE = DATA_DIR / "real_accounts.json"
C5_KEY_ENC_FILE = DATA_DIR / "c5_api_key.enc"
WEBHOOK_ENC_FILE = DATA_DIR / "alert_webhook.enc"
JOURNAL_FILE = DATA_DIR / "ai_trade_journal.jsonl"

PLATFORMS: dict[str, dict[str, Any]] = {
    "BUFF": {"label": "网易 BUFF", "sell_fee": 0.025, "withdraw_fee": 0.01, "has_official_api": False},
    "YOUPIN": {"label": "悠悠有品", "sell_fee": 0.020, "withdraw_fee": 0.01, "has_official_api": False},
    "C5": {"label": "C5GAME", "sell_fee": 0.020, "withdraw_fee": 0.01, "has_official_api": True},
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_date(val: str) -> date:
    return date.fromisoformat(str(val)[:10])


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
        return {
            "configured": True,
            "encrypted": True,
            "cipher": str(payload.get("cipher") or "AES-256-GCM"),
            "masked_key": str(payload.get("masked_key") or "••••"),
            "has_secret": bool(payload.get("has_secret")),
            "fingerprint": str(payload.get("fingerprint") or ""),
            "updated_at": payload.get("updated_at"),
            "viewable": False,
            "label": "已加密保存（不可还原查看 · 只读安全模式）",
        }
    except (OSError, json.JSONDecodeError):
        return {"configured": False, "encrypted": False, "viewable": False, "label": "密钥文件读取异常"}


def clear_c5_api_key(*, enc_file: Path = C5_KEY_ENC_FILE, master_key_file: Path = STEAMDT_MASTER_KEY_FILE) -> dict[str, Any]:
    _shred_file(enc_file)
    return get_c5_key_status(enc_file=enc_file, master_key_file=master_key_file)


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


# ==================== 三平台真实账户账本与半自动指令单 ====================


def _default_ledger() -> dict[str, Any]:
    return {
        "updated_at": _now_iso(),
        "balances": {"BUFF": 0.0, "YOUPIN": 0.0, "C5": 0.0},
        "realized_pnl": 0.0,
        "total_fees_paid": 0.0,
        "holdings": [],
        "tickets": [],
        "fills": [],
    }


def load_real_accounts(path: Path = REAL_ACCOUNTS_FILE) -> dict[str, Any]:
    with STATE_LOCK:
        if not path.exists():
            acc = _default_ledger()
            save_real_accounts(acc, path)
            return acc
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "balances" in data:
                data.setdefault("holdings", [])
                data.setdefault("tickets", [])
                data.setdefault("fills", [])
                data.setdefault("realized_pnl", 0.0)
                data.setdefault("total_fees_paid", 0.0)
                return data
        except (OSError, json.JSONDecodeError):
            pass
        acc = _default_ledger()
        save_real_accounts(acc, path)
        return acc


def save_real_accounts(acc: dict[str, Any], path: Path = REAL_ACCOUNTS_FILE) -> None:
    with STATE_LOCK:
        acc["updated_at"] = _now_iso()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(acc, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)


def _append_real_fill_journal(entry: dict[str, Any]) -> None:
    try:
        JOURNAL_FILE.parent.mkdir(parents=True, exist_ok=True)
        with JOURNAL_FILE.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def update_platform_balances(
    balances: dict[str, float],
    *,
    path: Path = REAL_ACCOUNTS_FILE,
) -> dict[str, Any]:
    acc = load_real_accounts(path)
    for k in ("BUFF", "YOUPIN", "C5"):
        if k in balances and balances[k] not in (None, ""):
            val = round(max(0.0, float(balances[k])), 2)
            acc["balances"][k] = val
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
    path: Path = REAL_ACCOUNTS_FILE,
) -> dict[str, Any]:
    plat = str(platform or "BUFF").strip().upper()
    if plat not in PLATFORMS:
        raise ValueError("platform 仅支持 BUFF / YOUPIN / C5")
    iid = str(item_id or "").strip()
    if not iid:
        raise ValueError("请选择或输入饰品名称")
    q = max(1, int(qty))
    px = round(float(buy_price), 2)
    if px <= 0:
        raise ValueError("买入价格必须大于 0")
    bd = _parse_date(buy_date) if buy_date else date.today()
    unlock = bd + timedelta(days=7)

    acc = load_real_accounts(path)
    acc["holdings"].append(
        {
            "lot_id": uuid.uuid4().hex[:8],
            "platform": plat,
            "item_id": iid,
            "qty": q,
            "buy_price": px,
            "cost_basis": round(px * q, 2),
            "buy_date": bd.isoformat(),
            "unlock_date": unlock.isoformat(),
            "note": str(note or "手工录入真实持仓").strip()[:120],
            "created_at": _now_iso(),
        }
    )
    save_real_accounts(acc, path)
    return build_real_desk_snapshot(path=path)


def generate_real_tickets(
    *,
    max_buy_tickets: int = 5,
    path: Path = REAL_ACCOUNTS_FILE,
) -> dict[str, Any]:
    """结合真实持仓 T+7 状态与最新跨平台信号生成半自动待执行指令单。"""
    acc = load_real_accounts(path)
    grouped, _ = load_real_kline_dataset()
    zh_map = get_chinese_name_map(list(grouped.keys())) if grouped else {}
    latest_px = {iid: float(recs[-1].price) for iid, recs in grouped.items() if recs and recs[-1].price > 0}
    today = date.today()

    existing_pending_keys = {
        (t["action"], t["item_id"], t.get("lot_id", ""))
        for t in acc.get("tickets", [])
        if t.get("status") == "PENDING"
    }

    # 1) 检查已解锁且浮盈 >= 12% 或浮亏 <= -8% 的真实持仓生成卖出指令
    new_tickets: list[dict[str, Any]] = []
    for lot in acc.get("holdings", []):
        cur_px = float(latest_px.get(lot["item_id"], lot["buy_price"]))
        unlock_d = _parse_date(lot["unlock_date"])
        if today < unlock_d:
            continue
        pmeta = PLATFORMS.get(lot["platform"], PLATFORMS["BUFF"])
        est_net_ret = (cur_px * (1.0 - pmeta["sell_fee"]) - float(lot["buy_price"])) / max(float(lot["buy_price"]), 1e-6)
        if est_net_ret >= 0.12 or est_net_ret <= -0.08:
            key = ("SELL", lot["item_id"], lot["lot_id"])
            if key in existing_pending_keys:
                continue
            reason = "达到止盈线（已过 T+7）" if est_net_ret >= 0.12 else "触发止损线（已过 T+7）"
            new_tickets.append(
                {
                    "ticket_id": uuid.uuid4().hex[:8],
                    "action": "SELL",
                    "lot_id": lot["lot_id"],
                    "item_id": lot["item_id"],
                    "display_name": zh_map.get(lot["item_id"], lot["item_id"]),
                    "platform": lot["platform"],
                    "platform_label": pmeta["label"],
                    "suggested_price": round(cur_px, 2),
                    "qty": int(lot["qty"]),
                    "est_sell_platform": lot["platform"],
                    "est_sell_fee_rate": pmeta["sell_fee"],
                    "est_withdraw_fee_rate": pmeta["withdraw_fee"],
                    "est_net_return": round(est_net_ret, 4),
                    "reason": f"{reason}，扣卖出费后预估 {est_net_ret*100:+.2f}%",
                    "status": "PENDING",
                    "created_at": _now_iso(),
                }
            )
            existing_pending_keys.add(key)

    # 2) 按可用余额合计从跨平台缓存 + 近期预测里生成低买指令单（仅用真实数据）
    total_cash = sum(float(acc["balances"].get(k, 0.0)) for k in ("BUFF", "YOUPIN", "C5"))
    if total_cash >= 50.0 and grouped:
        try:
            from .buy_ranking import build_real_buy_ranking
            from .costs import sell_fee_only_model

            rk = build_real_buy_ranking(horizon=7, cost_model=sell_fee_only_model("youpin"), focus="all", limit=40)
            cands = rk.get("candidates") or rk.get("items") or []
        except Exception:
            cands = []
        held_ids = {l["item_id"] for l in acc.get("holdings", [])}
        rem_cash = total_cash
        added_buys = 0
        for c in cands:
            if added_buys >= max_buy_tickets or rem_cash < 50.0:
                break
            iid = str(c.get("item_id") or "")
            if not iid or iid in held_ids:
                continue
            key = ("BUY", iid, "")
            if key in existing_pending_keys:
                continue
            net_r = float(c.get("net_return_fee_only") or c.get("net_return") or 0.0)
            if net_r <= 0:
                continue
            buy_plat = str(c.get("buy_platform") or "YOUPIN").upper()
            if buy_plat not in PLATFORMS:
                buy_plat = max(("BUFF", "YOUPIN", "C5"), key=lambda k: float(acc["balances"].get(k, 0.0)))
            sell_plat = str(c.get("best_sell_platform") or buy_plat).upper()
            if sell_plat not in PLATFORMS:
                sell_plat = buy_plat
            px = float(c.get("best_buy_price") or c.get("latest_price") or latest_px.get(iid, 0.0))
            if px <= 0 or px > rem_cash:
                continue
            qty = max(1, min(3, int((rem_cash * 0.35) // px)))
            if qty * px > rem_cash:
                qty = 1
            pmeta = PLATFORMS[buy_plat]
            smeta = PLATFORMS[sell_plat]
            new_tickets.append(
                {
                    "ticket_id": uuid.uuid4().hex[:8],
                    "action": "BUY",
                    "lot_id": "",
                    "item_id": iid,
                    "display_name": zh_map.get(iid, c.get("display_name") or iid),
                    "platform": buy_plat,
                    "platform_label": pmeta["label"],
                    "suggested_price": round(px, 2),
                    "qty": qty,
                    "est_sell_platform": sell_plat,
                    "est_sell_fee_rate": smeta["sell_fee"],
                    "est_withdraw_fee_rate": smeta["withdraw_fee"],
                    "est_net_return": round(net_r, 4),
                    "reason": f"P(UP)={float(c.get('p_up') or 0.5)*100:.0f}% · {c.get('driver') or '多平台择优'}（建议 {pmeta['label']} 买 → {smeta['label']} 卖）",
                    "status": "PENDING",
                    "created_at": _now_iso(),
                }
            )
            rem_cash -= qty * px
            added_buys += 1
            existing_pending_keys.add(key)

    if new_tickets:
        acc.setdefault("tickets", []).extend(new_tickets)
        save_real_accounts(acc, path)
        if get_webhook_status().get("configured"):
            lines = [f"- [{t['action']}] {t['display_name']} ×{t['qty']} @¥{t['suggested_price']} ({t['platform_label']})" for t in new_tickets[:6]]
            send_webhook_alert(f"新增 {len(new_tickets)} 条待执行指令单", "\n".join(lines))
    return build_real_desk_snapshot(path=path)


def confirm_ticket_execution(
    ticket_id: str,
    actual_price: float,
    *,
    actual_qty: int | None = None,
    actual_platform: str | None = None,
    note: str = "",
    path: Path = REAL_ACCOUNTS_FILE,
) -> dict[str, Any]:
    """人工在官方 App 成交后回写确认（BUY 0% 费 + T+7 锁定；SELL 实扣卖出费）。"""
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

    if ticket["action"] == "BUY":
        cost = round(px * qty, 2)
        bal = float(acc["balances"].get(plat, 0.0))
        if cost > bal + 1e-6:
            raise ValueError(f"{pmeta['label']} 余额不足（需 ¥{cost:.2f}，当前 ¥{bal:.2f}，请先更新平台余额）")
        acc["balances"][plat] = round(bal - cost, 2)
        unlock = today + timedelta(days=7)
        lot = {
            "lot_id": uuid.uuid4().hex[:8],
            "platform": plat,
            "item_id": ticket["item_id"],
            "qty": qty,
            "buy_price": px,
            "cost_basis": cost,
            "buy_date": today.isoformat(),
            "unlock_date": unlock.isoformat(),
            "note": note.strip() or ticket.get("reason", ""),
            "created_at": _now_iso(),
        }
        acc["holdings"].append(lot)
        ticket["status"] = "CONFIRMED"
        ticket["executed_at"] = _now_iso()
        ticket["actual_price"] = px
        ticket["actual_qty"] = qty
        acc["fills"].append({"date": today.isoformat(), "action": "BUY", "platform": plat, "item_id": ticket["item_id"], "qty": qty, "price": px, "fee": 0.0, "pnl": 0.0})
        _append_real_fill_journal(
            {
                "action": "BUY",
                "account_mode": "real_desk_manual",
                "exec_date": today.isoformat(),
                "item_id": ticket["item_id"],
                "platform": plat,
                "qty": qty,
                "price": px,
                "fee": 0.0,
                "reason": ticket.get("reason", ""),
                "note": note.strip(),
            }
        )
    else:
        lot_id = ticket.get("lot_id")
        lot = next((l for l in acc.get("holdings", []) if l["lot_id"] == lot_id), None)
        if not lot:
            raise ValueError("对应持仓已不存在")
        if today < _parse_date(lot["unlock_date"]):
            raise ValueError(f"该持仓仍在 T+7 冷却期（解锁日 {lot['unlock_date']}）")
        sell_qty = min(int(lot["qty"]), qty)
        gross = px * sell_qty
        fee = round(gross * pmeta["sell_fee"], 2)
        net_proc = round(gross - fee, 2)
        cost_part = round(float(lot["buy_price"]) * sell_qty, 2)
        pnl = round(net_proc - cost_part, 2)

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
        ticket["net_pnl"] = pnl
        acc["fills"].append({"date": today.isoformat(), "action": "SELL", "platform": plat, "item_id": ticket["item_id"], "qty": sell_qty, "price": px, "fee": fee, "pnl": pnl})
        _append_real_fill_journal(
            {
                "action": "SELL",
                "account_mode": "real_desk_manual",
                "exec_date": today.isoformat(),
                "item_id": ticket["item_id"],
                "platform": plat,
                "qty": sell_qty,
                "price": px,
                "fee": fee,
                "net_pnl": pnl,
                "reason": ticket.get("reason", ""),
                "note": note.strip(),
            }
        )

    save_real_accounts(acc, path)
    return build_real_desk_snapshot(path=path)


def cancel_ticket(ticket_id: str, *, path: Path = REAL_ACCOUNTS_FILE) -> dict[str, Any]:
    acc = load_real_accounts(path)
    for t in acc.get("tickets", []):
        if t["ticket_id"] == ticket_id and t.get("status") == "PENDING":
            t["status"] = "CANCELLED"
            t["executed_at"] = _now_iso()
            break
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
) -> dict[str, Any]:
    """手工卖出已过 T+7 的真实持仓（严格执行 T+7 锁定与实扣卖出平台手续费）。"""
    acc = load_real_accounts(path)
    lot = next((l for l in acc.get("holdings", []) if l["lot_id"] == lot_id), None)
    if not lot:
        raise ValueError("持仓记录不存在")
    today = date.today()
    if today < _parse_date(lot["unlock_date"]):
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
    _append_real_fill_journal(
        {
            "action": "SELL",
            "account_mode": "real_desk_manual",
            "exec_date": today.isoformat(),
            "item_id": lot["item_id"],
            "platform": plat,
            "qty": sell_qty,
            "price": px,
            "fee": fee,
            "net_pnl": pnl,
            "note": note.strip() or "手工平仓",
        }
    )
    save_real_accounts(acc, path)
    return build_real_desk_snapshot(path=path)


def delete_holding_manual(lot_id: str, *, path: Path = REAL_ACCOUNTS_FILE) -> dict[str, Any]:
    """删除误录持仓（不修改余额与盈亏）。"""
    acc = load_real_accounts(path)
    before = len(acc.get("holdings", []))
    acc["holdings"] = [l for l in acc.get("holdings", []) if l["lot_id"] != lot_id]
    if len(acc["holdings"]) == before:
        raise ValueError("未找到对应持仓记录")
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

    total_cash = round(sum(float(acc["balances"].get(k, 0.0)) for k in ("BUFF", "YOUPIN", "C5")), 2)
    inv_mv = 0.0
    inv_cost = 0.0
    est_exit_fees = 0.0
    est_withdraw_fees = 0.0
    holdings_out: list[dict[str, Any]] = []
    for lot in acc.get("holdings", []):
        iid = str(lot["item_id"])
        plat = str(lot["platform"]).upper()
        pmeta = PLATFORMS.get(plat, PLATFORMS["BUFF"])
        mark = float(latest_px.get(iid, lot["buy_price"]))
        q = int(lot["qty"])
        mv = round(mark * q, 2)
        cost = round(float(lot["cost_basis"]), 2)
        upnl = round(mv - cost, 2)
        sfee = mv * pmeta["sell_fee"]
        wfee = (mv - sfee) * pmeta["withdraw_fee"]
        unlock = _parse_date(lot["unlock_date"])
        days_left = max(0, (unlock - today).days)
        inv_mv += mv
        inv_cost += cost
        est_exit_fees += sfee
        est_withdraw_fees += wfee
        holdings_out.append(
            {
                **lot,
                "display_name": zh_map.get(iid, iid),
                "platform_label": pmeta["label"],
                "mark_price": round(mark, 2),
                "market_value": mv,
                "unrealized_pnl": upnl,
                "unrealized_return": round(upnl / cost, 4) if cost > 0 else 0.0,
                "days_to_unlock": days_left,
                "unlocked": days_left == 0,
            }
        )

    cash_w_fee = sum(float(acc["balances"].get(k, 0.0)) * PLATFORMS[k]["withdraw_fee"] for k in ("BUFF", "YOUPIN", "C5"))
    total_equity = round(total_cash + inv_mv, 2)
    cash_out_equity = round(max(0.0, total_equity - est_exit_fees - est_withdraw_fees - cash_w_fee), 2)

    pending = [t for t in acc.get("tickets", []) if t.get("status") == "PENDING"]
    done = [t for t in reversed(acc.get("tickets", [])[-40:]) if t.get("status") != "PENDING"]

    return {
        "updated_at": acc.get("updated_at"),
        "platforms_meta": PLATFORMS,
        "balances": {k: round(float(acc["balances"].get(k, 0.0)), 2) for k in ("BUFF", "YOUPIN", "C5")},
        "summary": {
            "total_cash": total_cash,
            "inventory_value": round(inv_mv, 2),
            "inventory_cost": round(inv_cost, 2),
            "total_equity": total_equity,
            "unrealized_pnl": round(inv_mv - inv_cost, 2),
            "realized_pnl": round(float(acc.get("realized_pnl", 0.0)), 2),
            "total_fees_paid": round(float(acc.get("total_fees_paid", 0.0)), 2),
            "cash_out_equity": cash_out_equity,
            "holding_count": len(holdings_out),
            "pending_ticket_count": len(pending),
            "fill_count": len(acc.get("fills", [])),
        },
        "holdings": holdings_out,
        "pending_tickets": [{**t, "search_url": platform_search_url(t.get("platform", "BUFF"), t.get("item_id", ""))} for t in pending],
        "ticket_history": done[:20],
        "fills": list(reversed(acc.get("fills", [])[-40:])),
        "c5_api": get_c5_key_status(),
        "webhook": get_webhook_status(),
    }
