"""Tests for hosted frontier providers, the cost ledger and the spending cap.

No network: every backend response is faked. The checks are that each provider gets the request
shape its API expects, that usage is read correctly, that paid calls are written to the ledger,
that cached answers cost nothing, and that the cap stops a run before it overspends.
"""
from __future__ import annotations

import json

import pytest

from macs.llm.client import BudgetExceeded, LLMClient, ModelProfile


class _Resp:
    def __init__(self, payload, status=200):
        self._p = payload
        self.status_code = status
        self.headers = {}
        self.text = json.dumps(payload)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def json(self):
        return self._p


def _capture(client, payload):
    seen = {}

    def post(url, json, headers, timeout):
        seen.update(url=url, body=json, headers=headers)
        return _Resp(payload)

    client._session.post = post
    return seen


MSGS = [{"role": "system", "content": "You are an engineer."},
        {"role": "user", "content": "Write f."},
        {"role": "user", "content": "In Python."}]


def test_anthropic_request_and_usage(tmp_path):
    prof = ModelProfile(name="fable", base_url="https://api.anthropic.com/v1", api_key="k",
                        model="claude-fable-5-2", provider="anthropic", price_in=8, price_out=40)
    c = LLMClient(prof, cache_dir=tmp_path / "cache")
    seen = _capture(c, {"content": [{"type": "text", "text": "def f(): pass"}],
                        "usage": {"input_tokens": 1000, "output_tokens": 500}})
    out = c.chat(MSGS, seed=1)
    assert seen["url"].endswith("/v1/messages")
    assert seen["headers"]["x-api-key"] == "k" and "anthropic-version" in seen["headers"]
    assert seen["body"]["system"] == "You are an engineer."
    # consecutive user turns are merged, as the Messages API requires alternating roles
    assert seen["body"]["messages"] == [{"role": "user", "content": "Write f.\n\nIn Python."}]
    assert "seed" not in seen["body"]
    assert out.text == "def f(): pass" and out.prompt_tokens == 1000 and out.completion_tokens == 500
    assert out.cost_usd == pytest.approx(1000 * 8 / 1e6 + 500 * 40 / 1e6)


def test_openai_style_options(tmp_path):
    prof = ModelProfile(name="gpt", base_url="https://api.openai.com/v1", api_key="k", model="gpt-6.1-sol",
                        max_tokens_field="max_completion_tokens", drop_params=["seed"], price_in=2, price_out=10)
    c = LLMClient(prof, cache_dir=tmp_path / "cache")
    seen = _capture(c, {"choices": [{"message": {"content": "ok"}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 20}})
    c.chat(MSGS, max_tokens=256, seed=3)
    assert seen["url"].endswith("/chat/completions")
    assert seen["body"]["max_completion_tokens"] == 256 and "max_tokens" not in seen["body"]
    assert "seed" not in seen["body"]
    assert seen["headers"]["Authorization"] == "Bearer k"


def test_ledger_records_paid_calls_and_not_cache_hits(tmp_path):
    prof = ModelProfile(name="ds", base_url="https://api.deepseek.com/v1", api_key="k", model="deepseek-v4-pro",
                        price_in=1.32, price_out=3.96)
    ledger = tmp_path / "ledger.jsonl"
    c = LLMClient(prof, cache_dir=tmp_path / "cache", ledger=ledger)
    _capture(c, {"choices": [{"message": {"content": "x"}}],
                 "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0}})
    c.chat(MSGS, seed=1)
    c.chat(MSGS, seed=1)                      # cache hit: free, not recorded
    rows = [json.loads(x) for x in ledger.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["cost_usd"] == pytest.approx(1.32)
    assert c.spent_usd() == pytest.approx(1.32)


def test_budget_cap_stops_before_overspending(tmp_path):
    prof = ModelProfile(name="ds", base_url="https://api.deepseek.com/v1", api_key="k", model="deepseek-v4-pro",
                        price_in=1.0, price_out=1.0)
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"cost_usd": 5.0}) + "\n")
    c = LLMClient(prof, cache_dir=tmp_path / "cache", budget_usd=5.0, ledger=ledger)
    _capture(c, {"choices": [{"message": {"content": "x"}}], "usage": {}})
    with pytest.raises(BudgetExceeded):
        c.chat(MSGS, seed=9)


def test_free_local_profile_never_touches_ledger(tmp_path):
    prof = ModelProfile(name="local", base_url="http://localhost:11434/v1", api_key="ollama", model="qwen3.5:27b")
    ledger = tmp_path / "ledger.jsonl"
    c = LLMClient(prof, cache_dir=tmp_path / "cache", budget_usd=0.0, ledger=ledger)
    _capture(c, {"choices": [{"message": {"content": "x"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 5}})
    c.chat(MSGS, seed=1)                      # a zero budget does not block a free model
    assert not ledger.exists()


def test_env_budget_overrides_config(tmp_path, monkeypatch):
    monkeypatch.setenv("MACS_BUDGET_USD", "12.5")
    prof = ModelProfile(name="g", base_url="https://x/v1", api_key="k", model="m", price_in=1)
    assert LLMClient(prof, cache_dir=tmp_path, budget_usd=100).budget_usd == 12.5


def test_profile_cap_counts_only_that_profile(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"profile": "other", "cost_usd": 50.0}) + "\n"
                      + json.dumps({"profile": "g", "cost_usd": 2.0}) + "\n")
    prof = ModelProfile(name="g", base_url="https://x/v1", api_key="k", model="m", price_in=1, budget_usd=2.0)
    c = LLMClient(prof, cache_dir=tmp_path / "cache", ledger=ledger)
    _capture(c, {"choices": [{"message": {"content": "x"}}], "usage": {}})
    with pytest.raises(BudgetExceeded):
        c.chat(MSGS, seed=2)
    prof.budget_usd = 3.0                     # another profile's spend does not count against this one
    c.chat(MSGS, seed=2)


def test_dotenv_loads_without_overriding(tmp_path, monkeypatch):
    from macs.llm.client import load_dotenv
    env = tmp_path / ".env"
    env.write_text("# keys\nNEW_KEY=abc\nSET_KEY='from-file'\n")
    monkeypatch.delenv("NEW_KEY", raising=False)
    monkeypatch.setenv("SET_KEY", "from-shell")
    load_dotenv(env)
    import os
    assert os.environ["NEW_KEY"] == "abc" and os.environ["SET_KEY"] == "from-shell"
    monkeypatch.delenv("NEW_KEY")
