import json
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from cs_quant.gpt_forecast import GPTForecastError, call_openai_forecast


class FakeHTTPResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class GPTForecastTests(unittest.TestCase):
    def test_missing_api_key_returns_config_error(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(GPTForecastError) as context:
                call_openai_forecast({"item_id": "AK-47 | Redline (Field-Tested)"}, model="gpt-4.1")
        self.assertEqual(context.exception.status, 503)

    def test_parses_structured_openai_response(self):
        analysis = {
            "summary": "观望为主",
            "action": "HOLD",
            "plan_status": "WATCH",
            "risk_level": "MEDIUM",
            "confidence": 0.62,
            "expected_return": 0.01,
            "target_price": 100.0,
            "position_fraction": 0.0,
            "thesis": "模型分歧不大但收益不足。",
            "key_drivers": ["方向命中率尚可"],
            "risk_flags": ["价差偏大"],
            "invalidation_conditions": ["放量跌破止损"],
        }
        response = {
            "id": "resp_test",
            "output": [
                {
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps(analysis, ensure_ascii=False),
                        }
                    ]
                }
            ],
        }

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True):
            with patch("cs_quant.gpt_forecast.urlopen", return_value=FakeHTTPResponse(response)):
                parsed = call_openai_forecast({"item_id": "AK-47 | Redline (Field-Tested)"}, model="gpt-4.1")

        self.assertEqual(parsed["response_id"], "resp_test")
        self.assertEqual(parsed["action"], "HOLD")


if __name__ == "__main__":
    unittest.main()
