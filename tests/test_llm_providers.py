from __future__ import annotations

from pathlib import Path

import pytest

from cs_quant import gpt_forecast, llm_providers


def test_list_presets_and_empty_config(tmp_path: Path) -> None:
    cfg_file = tmp_path / "llm.json"
    cfg = llm_providers.list_llm_config(path=cfg_file)
    ids = [p["id"] for p in cfg["presets"]]
    assert ids == ["deepseek", "zhipu", "kimi", "qwen", "siliconflow", "volcengine", "minimax", "custom"]
    assert cfg["profiles"] == []
    assert cfg["active"] is None


def test_save_mask_activate_edit_delete_profile(tmp_path: Path) -> None:
    cfg_file = tmp_path / "llm.json"
    saved = llm_providers.save_llm_profile(
        provider="deepseek",
        api_key="sk-1234567890abcdef",
        model="deepseek-chat",
        label="主力 DeepSeek",
        path=cfg_file,
    )
    assert len(saved["profiles"]) == 1
    p1 = saved["profiles"][0]
    assert "api_key" not in p1
    assert p1["api_key_masked"] == "sk-1****cdef"
    assert p1["is_active"] is True

    saved2 = llm_providers.save_llm_profile(
        provider="custom",
        base_url="https://example.com/v1/chat/completions",
        api_key="sk-custom99998888",
        model="gpt-4o-mini",
        label="自定义 2",
        path=cfg_file,
    )
    assert len(saved2["profiles"]) == 2
    p2 = next(p for p in saved2["profiles"] if p["label"] == "自定义 2")
    assert p2["base_url"] == "https://example.com/v1"
    assert p2["is_active"] is True

    # Editing with empty api_key preserves original secret
    edited = llm_providers.save_llm_profile(
        profile_id=p1["id"],
        provider="deepseek",
        base_url="https://api.deepseek.com/v1",
        api_key="",
        model="deepseek-reasoner",
        label="主力 DeepSeek R1",
        activate=True,
        path=cfg_file,
    )
    rt = llm_providers.get_active_llm_runtime(path=cfg_file)
    assert rt is not None
    assert rt["api_key"] == "sk-1234567890abcdef"
    assert rt["model"] == "deepseek-reasoner"

    after_del = llm_providers.delete_llm_profile(p1["id"], path=cfg_file)
    assert len(after_del["profiles"]) == 1
    assert after_del["active_id"] == p2["id"]


def test_parse_json_object_handles_fences() -> None:
    raw = '```json\n{"summary":"ok","action":"HOLD"}\n```'
    parsed = gpt_forecast._parse_json_object(raw)
    assert parsed["summary"] == "ok"
    assert parsed["action"] == "HOLD"


def test_save_requires_base_url_for_custom(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="接口地址"):
        llm_providers.save_llm_profile(
            provider="custom",
            base_url="",
            api_key="sk-test",
            path=tmp_path / "llm.json",
        )


def test_align_ai_price_curve_bounds_and_interpolation() -> None:
    dates = [f"2026-12-{d:02d}" for d in range(1, 8)]
    # Clamps wild outliers to ±35% and resamples short list to exact horizon length
    curve = gpt_forecast._align_ai_price_curve([1000, 99999, 100], last_price=1000.0, target_dates=dates)
    assert len(curve) == 7
    assert curve[0]["date"] == "2026-12-01"
    assert curve[-1]["date"] == "2026-12-07"
    assert all(650.0 <= pt["price"] <= 1350.0 for pt in curve)

    # Empty curve smoothly interpolates from last_price to target_price
    curve2 = gpt_forecast._align_ai_price_curve(None, last_price=1000.0, target_dates=dates, fallback_target=1070.0)
    assert len(curve2) == 7
    assert curve2[-1]["price"] == 1070.0
    assert curve2[0]["price"] == 1010.0
