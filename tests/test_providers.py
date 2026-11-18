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


def test_team_routes_each_role_to_its_lab(tmp_path):
    import yaml
    from macs.llm.team import PROMPTS, TeamClient, role_of
    assert role_of([{"role": "system", "content": PROMPTS["engineer"]}]) == "engineer"
    assert role_of([{"role": "system", "content": PROMPTS["innovator_neutral"]}]) == "innovator"
    assert role_of([{"role": "system", "content": PROMPTS["critic_selection"]}]) == "critic"
    assert role_of([{"role": "system", "content": PROMPTS["learner_base"].format(persona="X")}]) == "learner"
    assert role_of([{"role": "system", "content": PROMPTS["tutor"]}]) == "default"

    cfg = tmp_path / "models.yaml"
    prof = lambda m: {"base_url": "https://x/v1", "api_key": "k", "model": m, "price_in": 1, "price_out": 1}
    cfg.write_text(yaml.safe_dump({"default_profile": "team", "cache_dir": str(tmp_path / "cache"), "profiles": {
        "a": prof("model-a"), "b": prof("model-b"), "c": prof("model-c"), "d": prof("model-d"),
        "team": {"model": "mixed-lab", "team": {"innovator": "a", "engineer": "b", "critic": "c",
                                                 "learner": "d", "default": "b"}}}}))
    t = LLMClient.from_config(cfg, "team")
    assert isinstance(t, TeamClient) and t.profile.model == "mixed-lab" and t.profile.paid
    assert t.profile.identity["team"]["innovator"]["model"] == "model-a"
    hit = []
    for role, c in t.clients.items():
        c._session.post = (lambda r: (lambda url, json, headers, timeout:
                                      (hit.append((r, json["model"])) or _Resp({"choices": [{"message": {"content": "x"}}], "usage": {}}))))(role)
    t.chat([{"role": "system", "content": PROMPTS["engineer"]}, {"role": "user", "content": "go"}], seed=1)
    t.chat([{"role": "system", "content": PROMPTS["innovator"]}, {"role": "user", "content": "go"}], seed=1)
    assert [m for _, m in hit] == ["model-b", "model-a"]


class _BatchFake:
    """Fakes Anthropic Message Batches and the OpenAI Batch API on one session object."""
    def __init__(self, kind):
        self.kind, self.batches, self.files, self.polls = kind, {}, {}, 0

    def post(self, url, json=None, headers=None, timeout=None, data=None, files=None):
        if url.endswith("/messages/batches"):
            self.batches["b1"] = json["requests"]
            return _Resp({"id": "b1"})
        if url.endswith("/files"):
            self.files["in"] = files["file"][1].read().decode()
            return _Resp({"id": "in"})
        if url.endswith("/batches"):
            return _Resp({"id": "ob1"})
        raise AssertionError(url)

    def get(self, url, headers=None, timeout=None):
        self.polls += 1
        if url.endswith("/messages/batches/b1"):
            return _Resp({"processing_status": "ended" if self.polls > 1 else "in_progress",
                          "results_url": "https://fake/results"})
        if url == "https://fake/results":
            lines = [json.dumps({"custom_id": r["custom_id"], "result": {"type": "succeeded", "message": {
                "content": [{"type": "text", "text": "```python\ndef f(): return %d\n```" % i}],
                "usage": {"input_tokens": 100, "output_tokens": 50}}}}) for i, r in enumerate(self.batches["b1"])]
            resp = _Resp({}); resp.text = "\n".join(lines); return resp
        if url.endswith("/batches/ob1"):
            return _Resp({"status": "completed", "output_file_id": "out"})
        if url.endswith("/files/out/content"):
            rows = [json.loads(l) for l in self.files["in"].splitlines()]
            lines = [json.dumps({"custom_id": r["custom_id"], "response": {"status_code": 200, "body": {
                "choices": [{"message": {"content": "x%d" % i}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50}}}}) for i, r in enumerate(rows)]
            resp = _Resp({}); resp.text = "\n".join(lines); return resp
        raise AssertionError(url)


@pytest.mark.parametrize("kind", ["anthropic", "openai"])
def test_batch_prefill_fills_the_ordinary_cache(tmp_path, kind):
    from macs.llm.batch import prefill
    prof = ModelProfile(name="b", base_url="https://api.example/v1", api_key="k", model="m",
                        provider="anthropic" if kind == "anthropic" else "openai",
                        batch=kind, price_in=10, price_out=10)
    ledger = tmp_path / "ledger.jsonl"
    c = LLMClient(prof, cache_dir=tmp_path / "cache", ledger=ledger)
    c._session = _BatchFake(kind)
    reqs = [{"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "t"}],
             "temperature": 0.7, "seed": 100_000 + i} for i in range(3)]
    out = prefill(c, reqs, poll_s=0, log=lambda *a: None)
    assert out["written"] == 3
    # an ordinary call for the same request is now a free cache hit
    hit = c.chat(reqs[1]["messages"], temperature=0.7, seed=100_001)
    assert hit.cached
    rows = [json.loads(x) for x in ledger.read_text().splitlines()]
    assert len(rows) == 3 and rows[0]["cost_usd"] == pytest.approx(150 * 10 / 1e6 * 0.5)   # half price
    assert prefill(c, reqs, poll_s=0, log=lambda *a: None)["sent"] == 0                    # nothing left to send


def test_azure_uses_deployment_name_and_api_key_header(tmp_path):
    prof = ModelProfile(name="gpt_az", provider="azure", base_url="https://res.openai.azure.com/openai/v1",
                        api_key="az-key", model="gpt-6.1-sol", api_model="my-sol-deployment",
                        max_tokens_field="max_completion_tokens", drop_params=["seed"], price_in=2, price_out=10)
    c = LLMClient(prof, cache_dir=tmp_path / "cache")
    seen = _capture(c, {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    c.chat(MSGS, seed=1)
    assert seen["url"] == "https://res.openai.azure.com/openai/v1/chat/completions"
    assert seen["headers"]["api-key"] == "az-key" and "Authorization" not in seen["headers"]
    assert seen["body"]["model"] == "my-sol-deployment"
    assert c.profile.identity["model"] == "gpt-6.1-sol"        # traces keep the model's own name


def test_bedrock_converse_request_and_usage(tmp_path):
    prof = ModelProfile(name="fable_bedrock", provider="bedrock", base_url="", region="eu-west-2", api_key="br-key",
                        model="claude-fable-5-2", api_model="eu.anthropic.claude-fable-5-2-v1:0",
                        price_in=8, price_out=40)
    c = LLMClient(prof, cache_dir=tmp_path / "cache")
    seen = _capture(c, {"output": {"message": {"role": "assistant", "content": [{"text": "def f(): pass"}]}},
                        "usage": {"inputTokens": 200, "outputTokens": 100}})
    out = c.chat(MSGS, seed=1, max_tokens=512)
    assert seen["url"] == ("https://bedrock-runtime.eu-west-2.amazonaws.com/model/"
                           "eu.anthropic.claude-fable-5-2-v1%3A0/converse")
    assert seen["headers"]["Authorization"] == "Bearer br-key"
    assert seen["body"]["system"] == [{"text": "You are an engineer."}]
    assert seen["body"]["messages"] == [{"role": "user", "content": [{"text": "Write f.\n\nIn Python."}]}]
    assert seen["body"]["inferenceConfig"] == {"maxTokens": 512, "temperature": 0.7}
    assert out.text == "def f(): pass" and (out.prompt_tokens, out.completion_tokens) == (200, 100)
    assert out.cost_usd == pytest.approx(200 * 8 / 1e6 + 100 * 40 / 1e6)


def test_same_model_on_two_platforms_is_one_model_in_results(tmp_path):
    direct = ModelProfile(name="fable52", provider="anthropic", base_url="https://api.anthropic.com/v1",
                          api_key="k", model="claude-fable-5-2", price_in=8, price_out=40)
    bedrock = ModelProfile(name="fable52_bedrock", provider="bedrock", region="eu-west-2", base_url="",
                           api_key="k", model="claude-fable-5-2", api_model="eu.anthropic.claude-fable-5-2-v1:0",
                           price_in=8, price_out=40)
    assert direct.identity["model"] == bedrock.identity["model"] == "claude-fable-5-2"
