from __future__ import annotations

import re

from cs_quant import updater
from cs_quant.config import ROOT_DIR


def test_get_local_version_info_fields() -> None:
    info = updater.get_local_version_info()
    expected = (ROOT_DIR / "VERSION").read_text(encoding="utf-8").strip()
    assert re.fullmatch(r"\d+\.\d+\.\d+", info["current_version"])
    assert info["current_version"] == expected
    assert info["repo_url"].startswith("https://github.com/")
    assert isinstance(info["has_git"], bool)
    assert isinstance(info["dirty"], bool)


def test_check_for_updates_unreachable(monkeypatch) -> None:
    monkeypatch.setattr(updater, "_fetch_latest_release", lambda: None)
    monkeypatch.setattr(updater, "_ls_remote_refs", lambda: (False, "", [], "timeout"))
    monkeypatch.setattr(updater, "_fetch_remote_refs_api", lambda: (False, "", []))
    res = updater.check_for_updates()
    assert res["status"] == "unreachable"
    assert res["has_update"] is False
    assert "无法连接 GitHub" in res["message"]


def test_check_for_updates_detects_new_release(monkeypatch) -> None:
    monkeypatch.setattr(
        updater,
        "get_local_version_info",
        lambda: {
            "current_version": "1.1.0",
            "local_commit": "aaa1111",
            "local_commit_full": "a" * 40,
            "branch": "main",
            "has_git": True,
            "dirty": False,
            "repo_url": updater.DEFAULT_REPO_URL,
        },
    )
    monkeypatch.setattr(
        updater,
        "_fetch_latest_release",
        lambda: {"tag_name": "v1.2.0", "name": "v1.2.0", "body": "notes", "html_url": updater.DEFAULT_REPO_URL},
    )
    monkeypatch.setattr(updater, "_ls_remote_refs", lambda: (True, "a" * 40, ["v1.2.0"], ""))
    res = updater.check_for_updates()
    assert res["status"] == "update_available"
    assert res["has_update"] is True
    assert res["update_type"] == "release"
    assert res["latest_version"] == "1.2.0"


def test_check_for_updates_ahead_not_false_positive(monkeypatch) -> None:
    monkeypatch.setattr(
        updater,
        "get_local_version_info",
        lambda: {
            "current_version": "1.1.0",
            "local_commit": "bbb2222",
            "local_commit_full": "b" * 40,
            "branch": "main",
            "has_git": True,
            "dirty": False,
            "repo_url": updater.DEFAULT_REPO_URL,
        },
    )
    monkeypatch.setattr(updater, "_fetch_latest_release", lambda: None)
    monkeypatch.setattr(updater, "_ls_remote_refs", lambda: (True, "a" * 40, ["v1.1.0"], ""))
    monkeypatch.setattr(updater, "_git", lambda args, timeout=12: (0, "", ""))
    res = updater.check_for_updates()
    assert res["status"] == "up_to_date"
    assert res["has_update"] is False
    assert res["ahead_of_remote"] is True


def test_check_for_updates_detects_new_commit(monkeypatch) -> None:
    monkeypatch.setattr(
        updater,
        "get_local_version_info",
        lambda: {
            "current_version": "1.1.0",
            "local_commit": "aaa1111",
            "local_commit_full": "a" * 40,
            "branch": "main",
            "has_git": True,
            "dirty": False,
            "repo_url": updater.DEFAULT_REPO_URL,
        },
    )
    monkeypatch.setattr(updater, "_fetch_latest_release", lambda: None)
    monkeypatch.setattr(updater, "_ls_remote_refs", lambda: (True, "c" * 40, ["v1.1.0"], ""))
    monkeypatch.setattr(updater, "_git", lambda args, timeout=12: (1, "", ""))
    res = updater.check_for_updates()
    assert res["status"] == "update_available"
    assert res["has_update"] is True
    assert res["update_type"] == "commit"
    assert res["remote_commit"] == "ccccccc"


def test_apply_update_refuses_dirty_tree(monkeypatch) -> None:
    monkeypatch.setattr(
        updater,
        "get_local_version_info",
        lambda: {
            "current_version": "1.1.0",
            "local_commit": "aaa1111",
            "local_commit_full": "a" * 40,
            "branch": "main",
            "has_git": True,
            "dirty": True,
            "repo_url": updater.DEFAULT_REPO_URL,
        },
    )
    res = updater.apply_update(restart=False)
    assert res["ok"] is False
    assert res["updated"] is False
    assert "未提交" in res["message"]


def test_apply_update_fetches_and_pulls_cleanly(monkeypatch) -> None:
    calls: list[list[str]] = []
    states = iter(
        [
            {
                "current_version": "1.1.0",
                "local_commit": "aaa1111",
                "local_commit_full": "a" * 40,
                "branch": "main",
                "has_git": True,
                "dirty": False,
                "repo_url": updater.DEFAULT_REPO_URL,
            },
            {
                "current_version": "1.2.0",
                "local_commit": "bbb2222",
                "local_commit_full": "b" * 40,
                "branch": "main",
                "has_git": True,
                "dirty": False,
                "repo_url": updater.DEFAULT_REPO_URL,
            },
        ]
    )
    monkeypatch.setattr(updater, "get_local_version_info", lambda: next(states))

    def _fake_git(args: list[str], timeout: int = 12) -> tuple[int, str, str]:
        calls.append(args)
        return 0, "Updating aaa1111..bbb2222", ""

    monkeypatch.setattr(updater, "_git", _fake_git)
    res = updater.apply_update(restart=False)
    assert res["ok"] is True
    assert res["updated"] is True
    assert res["current_version"] == "1.2.0"
    assert ["fetch", "origin", "main", "--tags"] in calls
    assert ["pull", "--ff-only", "origin", "main"] in calls


def test_host_updater_webhook_end_to_end(monkeypatch, tmp_path) -> None:
    import importlib.util
    import json
    import threading
    import time
    from http.server import ThreadingHTTPServer
    from urllib.request import Request, urlopen

    import pytest

    spec = importlib.util.spec_from_file_location("host_updater", ROOT_DIR / "deploy" / "host_updater.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with pytest.raises(ValueError, match="16"):
        mod.UpdaterRunner(token="short", log_path=tmp_path / "u.log")

    token = "super_secret_updater_token_1234567890"
    runs: list[str] = []

    def _fake_cmd() -> tuple[int, str]:
        runs.append("ok")
        return 0, "done"

    runner = mod.UpdaterRunner(token=token, log_path=tmp_path / "u.log", cooldown_sec=30.0, command_fn=_fake_cmd)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), mod.make_handler(runner))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}/update"
        monkeypatch.setattr(
            updater,
            "get_local_version_info",
            lambda: {
                "current_version": "1.25.0",
                "local_commit": "",
                "local_commit_full": "",
                "branch": "main",
                "has_git": False,
                "dirty": False,
                "repo_url": updater.DEFAULT_REPO_URL,
                "host_updater_configured": True,
            },
        )

        # 1) Wrong token -> 401 friendly error, no secret leaked
        monkeypatch.setenv("HOST_UPDATE_WEBHOOK_URL", url)
        monkeypatch.setenv("HOST_UPDATE_WEBHOOK_TOKEN", "wrong_token_value_1234567890")
        res_bad = updater.apply_update(restart=True)
        assert res_bad["ok"] is False
        assert res_bad["mode"] == "host_webhook"
        assert "鉴权失败" in res_bad["message"]
        assert runs == []

        # 2) Valid token -> 202 accepted, runs worker, cooldown triggers 429 on second call
        monkeypatch.setenv("HOST_UPDATE_WEBHOOK_TOKEN", token)
        res_ok = updater.apply_update(restart=True)
        assert res_ok["ok"] is True
        assert res_ok["updated"] is True
        assert res_ok["mode"] == "host_webhook"
        assert token not in str(res_ok)

        deadline = time.time() + 3.0
        while time.time() < deadline and not runs:
            time.sleep(0.05)
        assert runs == ["ok"]

        res_cd = updater.apply_update(restart=True)
        assert res_cd["ok"] is False
        assert "频繁" in res_cd["message"]

        health = json.loads(urlopen(f"http://127.0.0.1:{port}/health", timeout=3).read().decode("utf-8"))
        assert health["ok"] is True
        assert health["last_status"] == "ok"
        assert health["last_exit_code"] == 0
    finally:
        srv.shutdown()
        srv.server_close()
