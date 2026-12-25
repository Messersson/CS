from __future__ import annotations

from pathlib import Path

import pytest

from cs_quant.secret_store import (
    clear_steamdt_api_key,
    get_steamdt_key_status,
    migrate_legacy_steamdt_key,
    read_steamdt_api_key_internal,
    save_steamdt_api_key,
)


def test_secret_store_encrypts_and_never_exposes_plaintext(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STEAMDT_API_KEY", raising=False)
    monkeypatch.delenv("STEAMDT_OPENAPI_KEY", raising=False)
    monkeypatch.delenv("STEAMDT_MASTER_KEY", raising=False)

    enc = tmp_path / "steamdt_api_key.enc"
    mk = tmp_path / ".steamdt_master.key"
    leg = tmp_path / "steamdt_api_key.txt"
    secret = "sk_steamdt_TEST_SUPER_SECRET_9876543210"

    status = save_steamdt_api_key(secret, enc_file=enc, master_key_file=mk, legacy_file=leg)
    assert status["configured"] is True
    assert status["encrypted"] is True
    assert status["source"] == "encrypted_file"
    assert status["viewable"] is False
    assert status["masked"].endswith("3210")
    assert status["fingerprint"].startswith("sha256:")
    # Status payload and encrypted file MUST NOT contain plaintext
    assert secret not in str(status)
    assert secret not in enc.read_text(encoding="utf-8")
    assert secret not in mk.read_text(encoding="utf-8")

    # Internal backend reader decrypts cleanly
    assert read_steamdt_api_key_internal(enc_file=enc, master_key_file=mk, legacy_file=leg) == secret

    # Wrong/missing master key fails safely
    other_mk = tmp_path / "other.key"
    other_mk.write_text("wrong-master-key", encoding="utf-8")
    assert read_steamdt_api_key_internal(enc_file=enc, master_key_file=other_mk, legacy_file=leg) is None


def test_secret_store_migrates_and_shreds_legacy_plaintext(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STEAMDT_API_KEY", raising=False)
    monkeypatch.delenv("STEAMDT_OPENAPI_KEY", raising=False)
    monkeypatch.delenv("STEAMDT_MASTER_KEY", raising=False)

    enc = tmp_path / "steamdt_api_key.enc"
    mk = tmp_path / ".steamdt_master.key"
    leg = tmp_path / "steamdt_api_key.txt"
    secret = "legacy_steamdt_key_abcdef1234"
    leg.write_text(secret, encoding="utf-8")

    st_before = get_steamdt_key_status(enc_file=enc, master_key_file=mk, legacy_file=leg)
    assert st_before["source"] == "legacy_file"
    assert st_before["encrypted"] is False
    assert st_before["legacy_plaintext_exists"] is True

    st_after = migrate_legacy_steamdt_key(enc_file=enc, master_key_file=mk, legacy_file=leg)
    assert st_after["source"] == "encrypted_file"
    assert st_after["encrypted"] is True
    assert not leg.exists()  # plaintext file shredded and deleted
    assert secret not in enc.read_text(encoding="utf-8")
    assert read_steamdt_api_key_internal(enc_file=enc, master_key_file=mk, legacy_file=leg) == secret

    # Clear removes encrypted file
    st_cleared = clear_steamdt_api_key(enc_file=enc, master_key_file=mk, legacy_file=leg)
    assert st_cleared["configured"] is False
    assert not enc.exists()


def test_secret_store_rejects_invalid_keys(tmp_path: Path) -> None:
    enc = tmp_path / "k.enc"
    mk = tmp_path / ".m.key"
    leg = tmp_path / "k.txt"
    with pytest.raises(ValueError, match="至少 8"):
        save_steamdt_api_key("short", enc_file=enc, master_key_file=mk, legacy_file=leg)
    with pytest.raises(ValueError, match="空格"):
        save_steamdt_api_key("has space inside key", enc_file=enc, master_key_file=mk, legacy_file=leg)
