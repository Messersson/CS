"""SteamDT OpenAPI 密钥加密存储（严格只写不读，前端与 API 永不返回明文）。

设计原则：
- 因为后端请求 ``open.steamdt.com`` 必须携带真实密钥，不能用单向哈希替代；
- 因此采用 **静态认证加密（AES-256-GCM；无 cryptography 时降级为 HMAC-SHA256 认证流密码）** + **独立主密钥分离存储** + **严格只写接口**；
- 任何 HTTP GET/POST 响应、日志、前端 DOM 都只返回掩码（``••••abcd``）、SHA-256 指纹与配置状态，**不提供明文读取或解密 API**。
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
from typing import Any

from .config import DATA_DIR

STEAMDT_ENC_FILE = DATA_DIR / "steamdt_api_key.enc"
STEAMDT_BACKUP_ENC_FILE = DATA_DIR / "steamdt_api_key_backup.enc"
STEAMDT_MASTER_KEY_FILE = DATA_DIR / ".steamdt_master.key"
STEAMDT_LEGACY_KEY_FILE = DATA_DIR / "steamdt_api_key.txt"

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # type: ignore

    _HAS_AESGCM = True
except Exception:
    AESGCM = None  # type: ignore
    _HAS_AESGCM = False


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _chmod_private(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _mask_secret(secret: str) -> str:
    s = secret.strip()
    if len(s) <= 4:
        return "•" * len(s)
    return "•" * min(12, max(4, len(s) - 4)) + s[-4:]


def _fingerprint(secret: str) -> str:
    digest = hashlib.sha256(secret.strip().encode("utf-8")).hexdigest()
    return f"sha256:{digest[:12]}"


def _load_or_create_master_key(
    *,
    create: bool,
    master_key_file: Path = STEAMDT_MASTER_KEY_FILE,
) -> tuple[bytes | None, str]:
    env_raw = (os.environ.get("STEAMDT_MASTER_KEY") or "").strip()
    if env_raw:
        try:
            decoded = base64.urlsafe_b64decode(env_raw.encode("ascii"))
            if len(decoded) == 32:
                return decoded, "env"
        except Exception:
            pass
        return hashlib.sha256(env_raw.encode("utf-8")).digest(), "env"

    if master_key_file.exists():
        raw = master_key_file.read_text(encoding="utf-8").strip()
        try:
            decoded = base64.urlsafe_b64decode(raw.encode("ascii"))
            if len(decoded) == 32:
                return decoded, "file"
        except Exception:
            return hashlib.sha256(raw.encode("utf-8")).digest(), "file"

    if not create:
        return None, "missing"

    key = secrets.token_bytes(32)
    master_key_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = master_key_file.with_suffix(".tmp")
    tmp.write_text(base64.urlsafe_b64encode(key).decode("ascii"), encoding="ascii")
    tmp.replace(master_key_file)
    _chmod_private(master_key_file)
    return key, "file"


def _xor_keystream(data: bytes, key: bytes, nonce: bytes) -> bytes:
    out = bytearray(len(data))
    counter = 0
    pos = 0
    while pos < len(data):
        block = hashlib.sha256(key + nonce + counter.to_bytes(8, "big")).digest()
        take = min(len(block), len(data) - pos)
        for i in range(take):
            out[pos + i] = data[pos + i] ^ block[i]
        pos += take
        counter += 1
    return bytes(out)


def _encrypt(plaintext: str, key: bytes) -> tuple[str, str]:
    pt_bytes = plaintext.encode("utf-8")
    if _HAS_AESGCM and AESGCM is not None:
        nonce = secrets.token_bytes(12)
        ct = AESGCM(key).encrypt(nonce, pt_bytes, b"cs-skin-quant:steamdt-api-key")
        token = f"v2:aes256gcm:{base64.urlsafe_b64encode(nonce).decode('ascii')}:{base64.urlsafe_b64encode(ct).decode('ascii')}"
        return token, "AES-256-GCM"

    nonce = secrets.token_bytes(16)
    ct = _xor_keystream(pt_bytes, key, nonce)
    mac = hmac.new(key, nonce + ct, hashlib.sha256).digest()
    token = (
        f"v1:hmac_ctr:{base64.urlsafe_b64encode(nonce).decode('ascii')}:"
        f"{base64.urlsafe_b64encode(mac).decode('ascii')}:"
        f"{base64.urlsafe_b64encode(ct).decode('ascii')}"
    )
    return token, "HMAC-SHA256-CTR"


def _decrypt(token: str, key: bytes) -> str | None:
    try:
        parts = token.split(":")
        if len(parts) == 4 and parts[0] == "v2" and parts[1] == "aes256gcm":
            if not (_HAS_AESGCM and AESGCM is not None):
                return None
            nonce = base64.urlsafe_b64decode(parts[2].encode("ascii"))
            ct = base64.urlsafe_b64decode(parts[3].encode("ascii"))
            pt = AESGCM(key).decrypt(nonce, ct, b"cs-skin-quant:steamdt-api-key")
            return pt.decode("utf-8")
        if len(parts) == 5 and parts[0] == "v1" and parts[1] == "hmac_ctr":
            nonce = base64.urlsafe_b64decode(parts[2].encode("ascii"))
            mac = base64.urlsafe_b64decode(parts[3].encode("ascii"))
            ct = base64.urlsafe_b64decode(parts[4].encode("ascii"))
            expect = hmac.new(key, nonce + ct, hashlib.sha256).digest()
            if not hmac.compare_digest(mac, expect):
                return None
            return _xor_keystream(ct, key, nonce).decode("utf-8")
    except Exception:
        return None
    return None


def _shred_file(path: Path) -> None:
    if not path.exists():
        return
    try:
        size = max(64, path.stat().st_size)
        path.write_bytes(secrets.token_bytes(size))
    except OSError:
        pass
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _read_encrypted_file(enc_file: Path, master_key_file: Path) -> str | None:
    if not enc_file.exists():
        return None
    try:
        payload = json.loads(enc_file.read_text(encoding="utf-8"))
        token = str(payload.get("ciphertext") or "")
        m_key, _ = _load_or_create_master_key(create=False, master_key_file=master_key_file)
        if m_key and token:
            plain = _decrypt(token, m_key)
            if plain and plain.strip():
                return plain.strip().lstrip("\ufeff")
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    return None


def read_steamdt_api_key_internal(
    *,
    enc_file: Path = STEAMDT_ENC_FILE,
    master_key_file: Path = STEAMDT_MASTER_KEY_FILE,
    legacy_file: Path = STEAMDT_LEGACY_KEY_FILE,
) -> str | None:
    """仅供后端请求 SteamDT OpenAPI 时内部读取主密钥，严禁透传至前端或任何接口响应。"""
    env_key = os.environ.get("STEAMDT_API_KEY") or os.environ.get("STEAMDT_OPENAPI_KEY")
    if env_key and env_key.strip():
        return env_key.strip().lstrip("\ufeff")

    dec = _read_encrypted_file(enc_file, master_key_file)
    if dec:
        return dec

    if legacy_file.exists():
        try:
            val = legacy_file.read_text(encoding="utf-8-sig").strip().lstrip("\ufeff")
            return val or None
        except OSError:
            pass
    return None


def read_steamdt_backup_key_internal(
    *,
    backup_enc_file: Path = STEAMDT_BACKUP_ENC_FILE,
    master_key_file: Path = STEAMDT_MASTER_KEY_FILE,
) -> str | None:
    """仅供后端主密钥鉴权失效时容灾切换读取备用密钥，严禁透传至前端。"""
    env_bk = os.environ.get("STEAMDT_BACKUP_API_KEY") or os.environ.get("STEAMDT_API_KEY_BACKUP")
    if env_bk and env_bk.strip():
        return env_bk.strip().lstrip("\ufeff")
    return _read_encrypted_file(backup_enc_file, master_key_file)


def read_steamdt_api_keys_internal(
    *,
    enc_file: Path = STEAMDT_ENC_FILE,
    backup_enc_file: Path = STEAMDT_BACKUP_ENC_FILE,
    master_key_file: Path = STEAMDT_MASTER_KEY_FILE,
    legacy_file: Path = STEAMDT_LEGACY_KEY_FILE,
) -> list[tuple[str, str]]:
    """按优先级返回 ``[("primary", key1), ("backup", key2)]``（自动去重，仅后端内部使用）。"""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    p = read_steamdt_api_key_internal(
        enc_file=enc_file,
        master_key_file=master_key_file,
        legacy_file=legacy_file,
    )
    if p and p not in seen:
        out.append(("primary", p))
        seen.add(p)
    b = read_steamdt_backup_key_internal(
        backup_enc_file=backup_enc_file,
        master_key_file=master_key_file,
    )
    if b and b not in seen:
        out.append(("backup", b))
        seen.add(b)
    return out


def _single_backup_status(
    *,
    backup_enc_file: Path = STEAMDT_BACKUP_ENC_FILE,
    master_key_file: Path = STEAMDT_MASTER_KEY_FILE,
) -> dict[str, Any]:
    default_cipher = "AES-256-GCM" if _HAS_AESGCM else "HMAC-SHA256-CTR"
    env_bk = os.environ.get("STEAMDT_BACKUP_API_KEY") or os.environ.get("STEAMDT_API_KEY_BACKUP")
    if env_bk and env_bk.strip():
        ek = env_bk.strip().lstrip("\ufeff")
        return {
            "configured": True,
            "source": "env",
            "source_label": "环境变量 STEAMDT_BACKUP_API_KEY",
            "encrypted": True,
            "cipher": "ENV_INJECTED",
            "masked": _mask_secret(ek),
            "fingerprint": _fingerprint(ek),
            "updated_at": None,
            "viewable": False,
        }
    if backup_enc_file.exists():
        try:
            payload = json.loads(backup_enc_file.read_text(encoding="utf-8"))
            usable = bool(_read_encrypted_file(backup_enc_file, master_key_file))
            return {
                "configured": usable,
                "source": "encrypted_file" if usable else "encrypted_unreadable",
                "source_label": "已加密（仅主密钥失效时自动切换）" if usable else "密文存在但主密钥不匹配",
                "encrypted": True,
                "cipher": str(payload.get("cipher") or default_cipher),
                "masked": str(payload.get("masked") or "••••"),
                "fingerprint": str(payload.get("fingerprint") or ""),
                "updated_at": payload.get("updated_at"),
                "viewable": False,
            }
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return {
        "configured": False,
        "source": "none",
        "source_label": "未配置备用密钥",
        "encrypted": False,
        "cipher": default_cipher,
        "masked": "",
        "fingerprint": "",
        "updated_at": None,
        "viewable": False,
    }


def get_steamdt_key_status(
    *,
    enc_file: Path = STEAMDT_ENC_FILE,
    backup_enc_file: Path = STEAMDT_BACKUP_ENC_FILE,
    master_key_file: Path = STEAMDT_MASTER_KEY_FILE,
    legacy_file: Path = STEAMDT_LEGACY_KEY_FILE,
) -> dict[str, Any]:
    """返回不含明文的主/备密钥状态摘要（只返回掩码与指纹）。"""
    env_key = os.environ.get("STEAMDT_API_KEY") or os.environ.get("STEAMDT_OPENAPI_KEY")
    legacy_exists = False
    legacy_masked = None
    legacy_fp = None
    if legacy_file.exists():
        try:
            raw_leg = legacy_file.read_text(encoding="utf-8-sig").strip().lstrip("\ufeff")
            if raw_leg:
                legacy_exists = True
                legacy_masked = _mask_secret(raw_leg)
                legacy_fp = _fingerprint(raw_leg)
        except OSError:
            pass

    _, mk_source = _load_or_create_master_key(create=False, master_key_file=master_key_file)
    default_cipher = "AES-256-GCM" if _HAS_AESGCM else "HMAC-SHA256-CTR"
    backup_status = _single_backup_status(
        backup_enc_file=backup_enc_file,
        master_key_file=master_key_file,
    )

    if env_key and env_key.strip():
        ek = env_key.strip().lstrip("\ufeff")
        return {
            "configured": True,
            "source": "env",
            "source_label": "环境变量 STEAMDT_API_KEY",
            "encrypted": True,
            "cipher": "ENV_INJECTED",
            "masked": _mask_secret(ek),
            "fingerprint": _fingerprint(ek),
            "updated_at": None,
            "legacy_plaintext_exists": legacy_exists,
            "master_key_source": mk_source,
            "viewable": False,
            "backup": backup_status,
        }

    if enc_file.exists():
        try:
            payload = json.loads(enc_file.read_text(encoding="utf-8"))
            usable = bool(
                read_steamdt_api_key_internal(
                    enc_file=enc_file,
                    master_key_file=master_key_file,
                    legacy_file=Path("__nonexistent__"),
                )
            )
            return {
                "configured": usable,
                "source": "encrypted_file" if usable else "encrypted_unreadable",
                "source_label": "加密保险箱（不可还原查看）" if usable else "密文存在但主密钥不匹配",
                "encrypted": True,
                "cipher": str(payload.get("cipher") or default_cipher),
                "masked": str(payload.get("masked") or "••••"),
                "fingerprint": str(payload.get("fingerprint") or ""),
                "updated_at": payload.get("updated_at"),
                "legacy_plaintext_exists": legacy_exists,
                "master_key_source": mk_source,
                "viewable": False,
                "backup": backup_status,
            }
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    if legacy_exists:
        return {
            "configured": True,
            "source": "legacy_file",
            "source_label": "旧版明文文件 data/steamdt_api_key.txt（建议立即加密迁移）",
            "encrypted": False,
            "cipher": "PLAINTEXT_LEGACY",
            "masked": legacy_masked,
            "fingerprint": legacy_fp,
            "updated_at": None,
            "legacy_plaintext_exists": True,
            "master_key_source": mk_source,
            "viewable": False,
            "backup": backup_status,
        }

    return {
        "configured": False,
        "source": "none",
        "source_label": "未配置",
        "encrypted": False,
        "cipher": default_cipher,
        "masked": "",
        "fingerprint": "",
        "updated_at": None,
        "legacy_plaintext_exists": False,
        "master_key_source": mk_source,
        "viewable": False,
        "backup": backup_status,
    }


def save_steamdt_api_key(
    api_key: str,
    *,
    slot: str = "primary",
    remove_legacy: bool = True,
    enc_file: Path = STEAMDT_ENC_FILE,
    backup_enc_file: Path = STEAMDT_BACKUP_ENC_FILE,
    master_key_file: Path = STEAMDT_MASTER_KEY_FILE,
    legacy_file: Path = STEAMDT_LEGACY_KEY_FILE,
) -> dict[str, Any]:
    """将用户提交的 SteamDT 密钥加密落盘（``slot="primary"`` 或 ``"backup"``）。"""
    clean = str(api_key or "").strip().lstrip("\ufeff")
    if len(clean) < 8:
        raise ValueError("密钥格式无效：长度至少 8 个字符")
    if any(ch.isspace() for ch in clean):
        raise ValueError("密钥不能包含空格或换行符")

    slot_norm = str(slot or "primary").strip().lower()
    if slot_norm not in {"primary", "backup"}:
        raise ValueError("slot 仅支持 primary 或 backup")

    master_key, _ = _load_or_create_master_key(create=True, master_key_file=master_key_file)
    assert master_key is not None
    token, cipher_name = _encrypt(clean, master_key)
    payload = {
        "version": 2 if cipher_name == "AES-256-GCM" else 1,
        "slot": slot_norm,
        "cipher": cipher_name,
        "ciphertext": token,
        "masked": _mask_secret(clean),
        "fingerprint": _fingerprint(clean),
        "updated_at": _now_iso(),
    }
    target_file = backup_enc_file if slot_norm == "backup" else enc_file
    target_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(target_file)
    _chmod_private(target_file)

    if slot_norm == "primary" and remove_legacy and legacy_file.exists():
        _shred_file(legacy_file)

    return get_steamdt_key_status(
        enc_file=enc_file,
        backup_enc_file=backup_enc_file,
        master_key_file=master_key_file,
        legacy_file=legacy_file,
    )


def migrate_legacy_steamdt_key(
    *,
    enc_file: Path = STEAMDT_ENC_FILE,
    backup_enc_file: Path = STEAMDT_BACKUP_ENC_FILE,
    master_key_file: Path = STEAMDT_MASTER_KEY_FILE,
    legacy_file: Path = STEAMDT_LEGACY_KEY_FILE,
) -> dict[str, Any]:
    """将旧版明文 ``data/steamdt_api_key.txt`` 一键迁移为加密主密钥并覆写销毁明文。"""
    if not legacy_file.exists():
        raise ValueError("未检测到旧版明文文件 data/steamdt_api_key.txt")
    raw = legacy_file.read_text(encoding="utf-8-sig").strip().lstrip("\ufeff")
    if not raw:
        raise ValueError("旧版明文文件为空")
    return save_steamdt_api_key(
        raw,
        slot="primary",
        remove_legacy=True,
        enc_file=enc_file,
        backup_enc_file=backup_enc_file,
        master_key_file=master_key_file,
        legacy_file=legacy_file,
    )


def clear_steamdt_api_key(
    *,
    slot: str = "primary",
    enc_file: Path = STEAMDT_ENC_FILE,
    backup_enc_file: Path = STEAMDT_BACKUP_ENC_FILE,
    master_key_file: Path = STEAMDT_MASTER_KEY_FILE,
    legacy_file: Path = STEAMDT_LEGACY_KEY_FILE,
) -> dict[str, Any]:
    """覆写并清除本地加密密钥（支持 ``primary`` / ``backup`` / ``all``）。"""
    slot_norm = str(slot or "primary").strip().lower()
    if slot_norm in {"primary", "all"}:
        _shred_file(enc_file)
        _shred_file(legacy_file)
    if slot_norm in {"backup", "all"}:
        _shred_file(backup_enc_file)
    return get_steamdt_key_status(
        enc_file=enc_file,
        backup_enc_file=backup_enc_file,
        master_key_file=master_key_file,
        legacy_file=legacy_file,
    )
