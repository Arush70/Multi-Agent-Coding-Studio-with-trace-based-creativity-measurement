"""OpenAI-compatible chat client with content-addressed caching.

Every model call goes through this client, for two reasons:

  1. Caching. Every call is saved to disk under a hash of exactly what was asked (model,
     revision, messages, temperature, seed, max_tokens). Repeating a request returns the
     saved answer without a model call, so analyses can be re-run at no cost and runs are
     reproducible.

  2. One interface for every backend. A local Ollama server, a University GPU server, or any hosted
     API with an OpenAI-compatible endpoint all speak the same protocol; switching between them is a change to
     config/models.yaml, not to the code. Nothing above this module imports 'requests' or
     knows a URL. Hosted frontier models are supported through `provider`: "openai" (the
     default; OpenAI, DeepSeek, Google Gemini's OpenAI-compatible endpoint, Ollama, vLLM),
     "anthropic" (the Anthropic Messages API), "azure" (Azure OpenAI / Azure AI Foundry) and
     "bedrock" (Amazon Bedrock's Converse API with a Bedrock API key) and "vertex" (Google Cloud
     Vertex AI generateContent, with a Vertex API key or an access token). The same model reached
     through two platforms keeps one name (`model`), so its results stay one model; `api_model`
     holds the platform's own id or deployment name.

  3. Cost control. A profile can carry its price per million tokens. Every call that reaches a
     paid backend is appended to a cost ledger (data/costs/ledger.jsonl), and a spending cap
     (budget_usd in models.yaml, or the MACS_BUDGET_USD environment variable) stops a run
     before it can spend more than allowed. Cached answers cost nothing and are never counted.
     A provider's free daily allowance (OpenAI gives tokens each day to organisations that share
     their traffic) is tracked in the same ledger: calls inside it cost nothing, and a profile can
     either pay for calls beyond it or wait for the next day's allowance (free_tokens_per_day,
     after_free). Cheaper service tiers (OpenAI flex processing) and cached input prices are
     priced from the provider's own usage report.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests
import yaml

# Matches ${NAME} in the config so an API key can live in an environment variable instead
# of in the file: models.yaml says ${MY_API_KEY}, never the key itself.
_LEDGER_LOCK = threading.Lock()  # parallel sessions append to one ledger file

_ENV_RE = re.compile(r"\$\{(\w+)\}")


def load_dotenv(path: str | Path) -> None:
    """Read KEY=VALUE lines from a git-ignored .env file into the environment, without overriding
    variables that are already set. API keys live there, never in models.yaml or the code."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_RE.sub(lambda m: os.environ.get(m.group(1), ""), value)
    return value


@dataclass
class ModelProfile:
    name: str
    base_url: str
    api_key: str
    model: str
    revision: str = ""
    quantisation: str = ""
    temperature: float = 0.7
    max_tokens: int = 2048
    extra_body: dict[str, Any] = field(default_factory=dict)
    # Context window the server must give the model (Ollama: OLLAMA_CONTEXT_LENGTH or the app's
    # "Context length" setting). run_experiment checks it before a run; a smaller server context
    # silently cuts long prompts short.
    context_length: int = 8192
    # Hosted APIs. provider: "openai" (any OpenAI-compatible endpoint), "anthropic", "azure", "bedrock"
    # or "vertex".
    provider: str = "openai"
    # The platform's own id for the model (Bedrock model or inference-profile id, Azure deployment
    # name). Empty: `model` is sent. `model` stays the name used in traces, references and results.
    api_model: str = ""
    # Azure: api-version query parameter, if the endpoint needs one. Bedrock: AWS region.
    # Vertex: region ("global" by default) and Google Cloud project id.
    api_version: str = ""
    region: str = ""
    project: str = ""
    # Name of the length limit field: newer OpenAI models want "max_completion_tokens".
    max_tokens_field: str = "max_tokens"
    # Request fields a backend rejects (for example "seed" or "temperature"); left out of the body.
    drop_params: list[str] = field(default_factory=list)
    # US dollars per million tokens (0 = free, for example a local model).
    price_in: float = 0.0
    price_out: float = 0.0
    # Spending cap for this profile alone (US dollars); the config-wide budget_usd still applies.
    budget_usd: float | None = None
    # Batch API for independent requests (macs.llm.batch): "anthropic", "openai" or "" (none),
    # and the price factor the provider gives batched requests.
    batch: str = ""
    batch_discount: float = 0.5
    # Price of cached input tokens per million (None = same as price_in), as reported in the
    # provider's usage (OpenAI prompt_tokens_details.cached_tokens).
    price_cached_in: float | None = None
    # Service tier sent with OpenAI requests ("flex" = slower, half price) and the factor applied
    # to the price for it. Neither changes the answer, so neither is part of the cache key.
    service_tier: str = ""
    price_factor: float = 1.0
    # Free daily allowance in tokens (input + output, reset at 00:00 UTC). Profiles that share one
    # allowance name the same free_pool (default: the model). after_free: "pay" continues at the
    # normal price once the day's allowance is used; "wait" sleeps until the next UTC day.
    # How many times a rate-limited (429) or overloaded (529) call is retried, waiting up to
    # max_wait_s between tries. Shared-capacity backends (Vertex AI) can refuse for minutes at a time.
    rate_limit_retries: int = 6
    max_wait_s: float = 60.0
    free_tokens_per_day: int = 0
    free_pool: str = ""
    after_free: str = "pay"

    @property
    def paid(self) -> bool:
        return (self.price_in or 0) > 0 or (self.price_out or 0) > 0

    def cost_usd(self, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> float:
        cached = min(max(cached_tokens, 0), prompt_tokens)
        p_cached = self.price_in if self.price_cached_in is None else self.price_cached_in
        usd = ((prompt_tokens - cached) * (self.price_in or 0) + cached * (p_cached or 0)
               + completion_tokens * (self.price_out or 0)) / 1e6
        return usd * float(self.price_factor or 1.0)

    @property
    def pool(self) -> str:
        return self.free_pool or self.model

    @property
    def identity(self) -> dict[str, Any]:
        # Stamped into the header of every session trace, so each result records exactly
        # which model, pinned revision, quantisation and temperature produced it.
        ident = {
            "profile": self.name,
            "model": self.model,
            "revision": self.revision,
            "quantisation": self.quantisation,
            "temperature": self.temperature,
        }
        if self.extra_body:
            ident["extra_body"] = self.extra_body
        ident["context_length"] = self.context_length
        if self.provider != "openai":
            ident["provider"] = self.provider
        return ident


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    request_hash: str
    cached: bool          # True = served from disk, no backend call happened
    latency_s: float
    raw: dict[str, Any] = field(default_factory=dict, repr=False)
    cost_usd: float = 0.0  # what this call cost; 0 for a cached answer or a free backend


class LLMClient:
    def __init__(self, profile: ModelProfile, cache_dir: str | Path = "data/cache", seed: int = 0,
                 budget_usd: float | None = None, ledger: str | Path | None = None):
        self.profile = profile
        self.seed = seed
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._session = requests.Session()
        env_cap = os.environ.get("MACS_BUDGET_USD")
        self.budget_usd = float(env_cap) if env_cap else budget_usd
        self.ledger = Path(ledger) if ledger else self.cache_dir.parent / "costs" / "ledger.jsonl"

    @classmethod
    def from_config(cls, path: str | Path = "config/models.yaml", profile: str | None = None) -> "LLMClient":
        # Reads config/models.yaml (the git-ignored one, not the .example). Pass
        # profile="local" / "deepseek" / ... to pick a backend; omit it and the
        # file's default_profile is used. This is the only place a profile is built.
        load_dotenv(Path(path).resolve().parent.parent / ".env")
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        name = profile or cfg["default_profile"]
        if "team" in cfg["profiles"][name]:
            # a mixed-lab team: one client per role, each built from its own profile
            from macs.llm.team import TeamClient
            spec = cfg["profiles"][name]
            members = {role: cls.from_config(path, member) for role, member in spec["team"].items()}
            return TeamClient(name, spec.get("model", name), members)
        raw = {k: _expand_env(v) for k, v in cfg["profiles"][name].items()}
        prof = ModelProfile(name=name, **raw)
        return cls(prof, cache_dir=cfg.get("cache_dir", "data/cache"), seed=int(cfg.get("seed", 0)),
                   budget_usd=cfg.get("budget_usd"), ledger=cfg.get("cost_ledger"))

    def request_hash(self, messages: list[dict[str, str]], temperature: float, max_tokens: int, seed: int) -> str:
        # The cache key. The revision is part of it, so changing the model version changes
        # every hash and no stale response is reused; a cache that ignored the version would
        # silently mix results from two different models.
        payload = {
            "model": self.profile.model,
            "revision": self.profile.revision,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            # The context window is part of the key: a response made with a smaller context
            # (where a long prompt may have been cut) is never reused for a larger one.
            "context_length": self.profile.context_length,
        }
        # Backend options (for example switching off a model's thinking mode) change the
        # output, so they are part of the key. They are added only when set, so caches built
        # without them keep their hashes.
        if self.profile.extra_body:
            payload["extra_body"] = self.profile.extra_body
        if self.profile.provider != "openai":
            payload["provider"] = self.profile.provider
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        return hashlib.sha256(blob).hexdigest()

    def _cache_path(self, h: str) -> Path:
        # Files are bucketed by the first two hex chars (data/cache/ab/abcd...json)
        # so one folder never fills with 70,000 files - some tools choke on that.
        return self.cache_dir / h[:2] / f"{h}.json"

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        use_cache: bool = True,
        retries: int = 3,
    ) -> Completion:
        temperature = self.profile.temperature if temperature is None else temperature
        max_tokens = self.profile.max_tokens if max_tokens is None else max_tokens
        seed = self.seed if seed is None else seed
        h = self.request_hash(messages, temperature, max_tokens, seed)
        path = self._cache_path(h)

        # Cache hit: return immediately, cached=True, no network call. An unreadable entry
        # (e.g. left half-written by a crash) counts as a miss and is rewritten below.
        data = _read_cache(path) if use_cache else None
        if data is not None:
            return Completion(
                text=data["text"],
                prompt_tokens=data["prompt_tokens"],
                completion_tokens=data["completion_tokens"],
                request_hash=h,
                cached=True,
                latency_s=0.0,
                raw=data.get("raw", {}),
            )

        self._wait_for_free_tokens()
        self._check_budget()
        url, headers, body = self._build_request(messages, temperature, max_tokens, seed)

        # Retries with backoff (1s, 2s, 4s, ...). A local server rarely needs this, but a remote
        # server under load or a flaky network can drop the occasional call, and a long
        # reference run should not fail on one transient error. Rate limits (429) and
        # "overloaded" answers (529) wait longer, honouring the server's Retry-After header.
        if self.profile.paid:
            retries = max(retries, 6)
        retries = max(retries, int(self.profile.rate_limit_retries or 0))
        last_err: Exception | None = None
        for attempt in range(retries):
            t0 = time.time()
            try:
                r = self._session.post(url, json=body, headers=headers, timeout=600)
                # A client error (wrong API key, unknown model, bad parameter) will not fix
                # itself, so it is reported at once with the server's own message instead of
                # being retried. Rate limits (429) and server errors are retried.
                code = getattr(r, "status_code", 200)
                if isinstance(code, int) and 400 <= code < 500 and code != 429:
                    raise _ClientError(f"{code} from {url}: {r.text[:500]}")
                if code in (429, 529):
                    wait = _retry_after(r) or min(float(self.profile.max_wait_s or 60), 5 * 2 ** attempt)
                    last_err = RuntimeError(f"{code} rate limited: {str(getattr(r, 'text', ''))[:300]}")
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                raw = r.json()
                break
            except _ClientError as e:
                raise RuntimeError(f"LLM call rejected: {e}") from None
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"LLM call failed after {retries} attempts: {last_err}")

        text, prompt_tokens, completion_tokens = self._parse_response(raw)
        text = _strip_thinking(text)
        cost, free = self._price_call(prompt_tokens, completion_tokens, _cached_tokens(raw))
        comp = Completion(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            request_hash=h,
            cached=False,
            latency_s=time.time() - t0,
            raw=raw,
            cost_usd=cost,
        )
        if self.profile.paid:
            self._record_cost(h, prompt_tokens, completion_tokens, cost, free_tokens=free)
        # Write the cache entry. The full raw response and the exact request are stored,
        # not just the text, so any result can be traced to precisely what the model was
        # asked and what it returned.
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(path, json.dumps({
            "text": comp.text,
            "prompt_tokens": comp.prompt_tokens,
            "completion_tokens": comp.completion_tokens,
            "raw": raw,
            "request": body,
            "profile": self.profile.identity,
        }, ensure_ascii=False, indent=1))
        return comp


    # ------------------------------------------------------------------ provider plumbing
    def _build_request(self, messages, temperature, max_tokens, seed):
        p = self.profile
        model_id = p.api_model or p.model
        if p.provider == "bedrock":
            system = [{"text": m["content"]} for m in messages if m["role"] == "system"]
            turns: list[dict[str, Any]] = []
            for m in messages:
                if m["role"] == "system":
                    continue
                role = "assistant" if m["role"] == "assistant" else "user"
                if turns and turns[-1]["role"] == role:      # Converse needs alternating turns
                    turns[-1]["content"][0]["text"] += "\n\n" + m["content"]
                else:
                    turns.append({"role": role, "content": [{"text": m["content"]}]})
            if not turns or turns[0]["role"] != "user":
                turns.insert(0, {"role": "user", "content": [{"text": "(start)"}]})
            body: dict[str, Any] = {"messages": turns,
                                    "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature},
                                    **p.extra_body}
            if system:
                body["system"] = system
            for k in p.drop_params:
                body.get("inferenceConfig", {}).pop(k, None)
            from urllib.parse import quote
            base = (p.base_url.rstrip("/") if p.base_url else
                    f"https://bedrock-runtime.{p.region or 'eu-west-2'}.amazonaws.com")
            headers = {"Authorization": f"Bearer {p.api_key}", "Content-Type": "application/json"}
            return f"{base}/model/{quote(model_id, safe='')}/converse", headers, body
        if p.provider == "vertex":
            system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            contents: list[dict[str, Any]] = []
            for m in messages:
                if m["role"] == "system":
                    continue
                role = "model" if m["role"] == "assistant" else "user"
                if contents and contents[-1]["role"] == role:
                    contents[-1]["parts"][0]["text"] += "\n\n" + m["content"]
                else:
                    contents.append({"role": role, "parts": [{"text": m["content"]}]})
            if not contents or contents[0]["role"] != "user":
                contents.insert(0, {"role": "user", "parts": [{"text": "(start)"}]})
            gen = {"temperature": temperature, "maxOutputTokens": max_tokens, "seed": seed}
            for k in p.drop_params:
                gen.pop({"max_tokens": "maxOutputTokens"}.get(k, k), None)
            extra = dict(p.extra_body)
            gen.update(extra.pop("generationConfig", {}))   # e.g. thinkingConfig goes inside it
            body = {"contents": contents, "generationConfig": gen, **extra}
            if system:
                body["systemInstruction"] = {"parts": [{"text": system}]}
            region = p.region or "global"
            host = "aiplatform.googleapis.com" if region == "global" else f"{region}-aiplatform.googleapis.com"
            base = p.base_url.rstrip("/") if p.base_url else f"https://{host}/v1"
            model_path = model_id if model_id.startswith("publishers/") else f"publishers/google/models/{model_id}"
            url = (f"{base}/projects/{p.project}/locations/{region}/{model_path}:generateContent"
                   if p.project else f"{base}/{model_path}:generateContent")
            # an OAuth access token (gcloud auth print-access-token) or a Vertex API key
            headers = ({"Authorization": f"Bearer {p.api_key}"} if p.api_key.startswith("ya29.")
                       else {"x-goog-api-key": p.api_key})
            headers["Content-Type"] = "application/json"
            return url, headers, body
        if p.provider == "anthropic":
            system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            turns: list[dict[str, str]] = []
            for m in messages:
                if m["role"] == "system":
                    continue
                role = "assistant" if m["role"] == "assistant" else "user"
                if turns and turns[-1]["role"] == role:      # the API needs alternating turns
                    turns[-1] = {"role": role, "content": turns[-1]["content"] + "\n\n" + m["content"]}
                else:
                    turns.append({"role": role, "content": m["content"]})
            if not turns or turns[0]["role"] != "user":
                turns.insert(0, {"role": "user", "content": "(start)"})
            body = {"model": model_id, "messages": turns, "max_tokens": max_tokens,
                                    "temperature": temperature, **p.extra_body}
            if system:
                body["system"] = system
            for k in p.drop_params:
                body.pop(k, None)
            headers = {"x-api-key": p.api_key, "anthropic-version": "2023-06-01",
                       "content-type": "application/json"}
            base = p.base_url.rstrip("/") or "https://api.anthropic.com/v1"
            return base + "/messages", headers, body
        body = {"model": model_id, "messages": messages, "temperature": temperature,
                p.max_tokens_field: max_tokens, "seed": seed, **p.extra_body}
        if p.service_tier:
            body["service_tier"] = p.service_tier
        for k in p.drop_params:
            body.pop(k, None)
        url = p.base_url.rstrip("/") + "/chat/completions"
        if p.provider == "azure":
            # Azure OpenAI and Azure AI Foundry take the key in an api-key header
            headers = {"api-key": p.api_key, "Content-Type": "application/json"}
            if p.api_version:
                url += f"?api-version={p.api_version}"
            return url, headers, body
        headers = {"Authorization": f"Bearer {p.api_key}", "Content-Type": "application/json"}
        return url, headers, body

    def _parse_response(self, raw: dict[str, Any]) -> tuple[str, int, int]:
        if self.profile.provider == "bedrock":
            blocks = raw.get("output", {}).get("message", {}).get("content", [])
            text = "".join(b.get("text", "") for b in blocks if "text" in b)
            u = raw.get("usage", {})
            return text, int(u.get("inputTokens", 0)), int(u.get("outputTokens", 0))
        if self.profile.provider == "vertex":
            cands = raw.get("candidates") or [{}]
            parts = (cands[0].get("content") or {}).get("parts", [])
            text = "".join(x.get("text", "") for x in parts if not x.get("thought"))
            u = raw.get("usageMetadata", {})
            out = int(u.get("candidatesTokenCount", 0)) + int(u.get("thoughtsTokenCount", 0) or 0)
            return text, int(u.get("promptTokenCount", 0)), out
        if self.profile.provider == "anthropic":
            text = "".join(b.get("text", "") for b in raw.get("content", []) if b.get("type") == "text")
            u = raw.get("usage", {})
            prompt = int(u.get("input_tokens", 0)) + int(u.get("cache_read_input_tokens", 0) or 0) \
                + int(u.get("cache_creation_input_tokens", 0) or 0)
            return text, prompt, int(u.get("output_tokens", 0))
        msg = raw["choices"][0]["message"]
        u = raw.get("usage", {})
        return msg.get("content") or "", int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))

    # ------------------------------------------------------------------ cost ledger and cap
    def spent_usd(self, profile: str | None = None) -> float:
        """Total recorded spend in the ledger, over every profile or for one profile."""
        if not self.ledger.exists():
            return 0.0
        total = 0.0
        for line in self.ledger.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if profile is None or row.get("profile") == profile:
                total += float(row.get("cost_usd", 0) or 0)
        return total

    def _check_budget(self) -> None:
        if not self.profile.paid:
            return
        if self.budget_usd is not None and self.spent_usd() >= self.budget_usd:
            raise BudgetExceeded(f"overall spending cap of ${self.budget_usd:.2f} reached "
                                 f"(ledger {self.ledger}); raise budget_usd to continue")
        cap = self.profile.budget_usd
        if cap is not None and self.spent_usd(self.profile.name) >= cap:
            raise BudgetExceeded(f"cap of ${cap:.2f} for profile '{self.profile.name}' reached; "
                                 "raise its budget_usd to continue")

    def _record_cost(self, h: str, prompt_tokens: int, completion_tokens: int, cost: float,
                     free_tokens: int = 0) -> None:
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "profile": self.profile.name,
               "model": self.profile.model, "request_hash": h,
               "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
               "cost_usd": round(cost, 6)}
        if self.profile.free_tokens_per_day:
            row["utc_day"] = _utc_day()
            row["free_pool"] = self.profile.pool
            row["free_tokens"] = int(free_tokens)
        with _LEDGER_LOCK, self.ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    # ------------------------------------------------------------------ free daily allowance
    def free_tokens_used_today(self) -> int:
        """Tokens of this profile's free pool already used in the current UTC day (from the ledger)."""
        if not self.ledger.exists():
            return 0
        day, pool, used = _utc_day(), self.profile.pool, 0
        for line in self.ledger.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("utc_day") == day and row.get("free_pool") == pool:
                used += int(row.get("free_tokens", 0) or 0)
        return used

    def free_tokens_left_today(self) -> int:
        if not self.profile.free_tokens_per_day:
            return 0
        return max(0, self.profile.free_tokens_per_day - self.free_tokens_used_today())

    def _price_call(self, prompt_tokens: int, completion_tokens: int, cached_tokens: int) -> tuple[float, int]:
        """Cost of a call and how many of its tokens came from the free daily allowance. A call that
        crosses the end of the allowance pays only for the share beyond it."""
        full = self.profile.cost_usd(prompt_tokens, completion_tokens, cached_tokens)
        total = prompt_tokens + completion_tokens
        if not self.profile.free_tokens_per_day or total <= 0:
            return full, 0
        with _LEDGER_LOCK:
            free = min(total, self.free_tokens_left_today())
        return full * (total - free) / total, free

    def _wait_for_free_tokens(self) -> None:
        p = self.profile
        if not p.free_tokens_per_day or p.after_free != "wait":
            return
        while self.free_tokens_left_today() <= 0:
            now = time.time()
            wait = 86400 - (now % 86400) + 120          # two minutes after 00:00 UTC
            print(f"[{p.name}] today's free allowance of {p.free_tokens_per_day:,} tokens is used; "
                  f"waiting {wait / 3600:.1f} h for the next UTC day", flush=True)
            time.sleep(wait)


class BudgetExceeded(RuntimeError):
    """The spending cap in models.yaml (budget_usd) or MACS_BUDGET_USD has been reached."""


def _utc_day() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


def _cached_tokens(raw: dict[str, Any]) -> int:
    if "usageMetadata" in raw:                                   # Vertex AI
        return int(raw["usageMetadata"].get("cachedContentTokenCount", 0) or 0)
    u = raw.get("usage") or {}
    d = u.get("prompt_tokens_details") or {}
    return int(d.get("cached_tokens", 0) or 0)


def _retry_after(r) -> float | None:
    try:
        v = r.headers.get("retry-after")
        return min(120.0, float(v)) if v else None
    except Exception:  # noqa: BLE001
        return None


class _ClientError(Exception):
    """A 4xx response other than a rate limit: retrying would not help."""


def _read_cache(path: Path) -> dict[str, Any] | None:
    """Read a cache entry as UTF-8. Entries written before 2026-10-15 on Windows used the
    system code page, so that is tried next. Returns None when the entry is missing or
    unreadable."""
    if not path.exists():
        return None
    raw = path.read_bytes()
    for enc in ("utf-8", "cp1252"):
        try:
            data = json.loads(raw.decode(enc))
            if isinstance(data, dict) and "text" in data:
                return data
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return None


def _write_atomic(path: Path, text: str) -> None:
    """Write UTF-8 text to a temporary file and move it into place, so a crash never leaves a
    half-written cache entry."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


def _strip_thinking(text: str) -> str:
    """Remove a leading <think>...</think> block that some reasoning models put in the answer.

    The full response, including any reasoning, is still stored in the cache entry.
    """
    return _THINK_RE.sub("", text, count=1)


def prompt_hash(text: str) -> str:
    # Every role prompt (Innovator, Critic, ...) is hashed and the hash goes in the session
    # header, so a prompt change is visible in the traces and each session records exactly
    # which wording it used.
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def server_context_length(profile: "ModelProfile") -> int | None:
    """Context window the server actually gives this model, or None if it cannot be read.

    Works with Ollama: one tiny request loads the model, then /api/ps reports its context length.
    Other OpenAI-compatible servers return None and the caller only prints a reminder."""
    base = profile.base_url.rstrip("/")
    root = base[:-3] if base.endswith("/v1") else base
    headers = {"Authorization": f"Bearer {profile.api_key}", "Content-Type": "application/json"}
    try:
        requests.post(base + "/chat/completions", headers=headers, timeout=600, json={
            "model": profile.model, "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 1, **profile.extra_body})
        r = requests.get(root + "/api/ps", timeout=30)
        r.raise_for_status()
        for m in r.json().get("models", []):
            if m.get("name") == profile.model or m.get("model") == profile.model:
                n = m.get("context_length")
                return int(n) if n else None
    except Exception:  # noqa: BLE001 - not Ollama, or not reachable: the caller reports it
        return None
    return None
