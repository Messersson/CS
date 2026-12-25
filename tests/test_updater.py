from __future__ import annotations

from cs_quant import updater


def test_get_local_version_info_fields() -> None:
    info = updater.get_local_version_info()
    assert info["current_version"] == "1.0.0"
    assert info["repo_url"].startswith("https://github.com/")
    assert isinstance(info["has_git"], bool)
    assert isinstance(info["dirty"], bool)


def test_check_for_updates_unreachable(monkeypatch) -> None:
    monkeypatch.setattr(updater, "_fetch_latest_release", lambda: None)
    monkeypatch.setattr(updater, "_ls_remote_refs", lambda: (False, "", [], "timeout"))
    res = updater.check_for_updates()
    assert res["status"] == "unreachable"
    assert res["has_update"] is False
    assert "无法连接 GitHub" in res["message"]


def test_check_for_updates_detects_new_release(monkeypatch) -> None:
    monkeypatch.setattr(
        updater,
        "get_local_version_info",
        lambda: {
            "current_version": "1.0.0",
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
        lambda: {"tag_name": "v1.1.0", "name": "v1.1.0", "body": "notes", "html_url": updater.DEFAULT_REPO_URL},
    )
    monkeypatch.setattr(updater, "_ls_remote_refs", lambda: (True, "a" * 40, ["v1.1.0"], ""))
    res = updater.check_for_updates()
    assert res["status"] == "update_available"
    assert res["has_update"] is True
    assert res["update_type"] == "release"
    assert res["latest_version"] == "1.1.0"


def test_apply_update_refuses_dirty_tree(monkeypatch) -> None:
    monkeypatch.setattr(
        updater,
        "get_local_version_info",
        lambda: {
            "current_version": "1.0.0",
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
