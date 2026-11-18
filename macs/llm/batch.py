"""Half-price batch requests that fill the ordinary response cache.

Some providers answer independent requests at a discount (usually 50%) when they are sent together
as a batch and returned within 24 hours. Reference samples are independent, so they can go this way.

`prefill(client, requests)` sends every request that is not yet cached as one batch, waits for the
batch to finish, and writes each answer to the cache under exactly the hash an ordinary
`client.chat()` call would use. The usual scripts (build_reference.py) then run entirely from the
cache, with no further model calls, and the samples are identical to what they would have been.

Supported: Anthropic Message Batches (`batch: anthropic`) and the OpenAI Batch API (`batch: openai`).
A profile without `batch` is not batched. Waiting is resumable: the batch id is saved in
data/costs/batches.json, so an interrupted run picks the same batch up again instead of paying twice.
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

from macs.llm.client import _strip_thinking, _write_atomic


def _state_file(client) -> Path:
    return client.ledger.parent / "batches.json"


def _load_state(client) -> dict:
    p = _state_file(client)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _save_state(client, state: dict) -> None:
    p = _state_file(client)
    p.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(p, json.dumps(state, indent=1))


def prefill(client, requests: list[dict[str, Any]], *, poll_s: float = 60, log=print) -> dict:
    """requests: [{"messages": [...], "temperature": t, "max_tokens": m, "seed": s}, ...].
    Returns counts. Requests already in the cache are skipped (free)."""
    p = client.profile
    kind = getattr(p, "batch", "") or ""
    if kind not in ("anthropic", "openai"):
        raise ValueError(f"profile '{p.name}' has no batch support (set batch: anthropic or batch: openai)")
    todo = {}
    for r in requests:
        mt = r.get("max_tokens", p.max_tokens)
        h = client.request_hash(r["messages"], r["temperature"], mt, r["seed"])
        if not client._cache_path(h).exists():
            todo[h] = (r, mt)
    if not todo:
        log(f"[{p.name}] all {len(requests)} requests already cached")
        return {"requested": len(requests), "sent": 0, "written": 0}
    client._check_budget()

    state = _load_state(client)
    key = f"{p.name}:{sorted(todo)[0][:12]}:{len(todo)}"
    bodies = {h: client._build_request(r["messages"], r["temperature"], mt, r["seed"]) for h, (r, mt) in todo.items()}
    batch_id = state.get(key)
    if batch_id:
        log(f"[{p.name}] resuming batch {batch_id}")
    else:
        batch_id = (_submit_anthropic if kind == "anthropic" else _submit_openai)(client, bodies)
        state[key] = batch_id
        _save_state(client, state)
        log(f"[{p.name}] submitted batch {batch_id} with {len(todo)} requests")

    results = (_wait_anthropic if kind == "anthropic" else _wait_openai)(client, batch_id, poll_s, log)
    written = 0
    for h, raw in results.items():
        if h not in todo:
            continue
        text, pt, ct = client._parse_response(raw)
        cost = p.cost_usd(pt, ct) * float(getattr(p, "batch_discount", 0.5))
        path = client._cache_path(h)
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(path, json.dumps({
            "text": _strip_thinking(text), "prompt_tokens": pt, "completion_tokens": ct,
            "raw": raw, "request": bodies[h][2], "profile": {**p.identity, "batch": batch_id},
        }, ensure_ascii=False, indent=1))
        client._record_cost(h, pt, ct, cost)
        written += 1
    state.pop(key, None)
    _save_state(client, state)
    log(f"[{p.name}] batch {batch_id}: {written} answers cached, {len(todo) - written} failed or missing")
    return {"requested": len(requests), "sent": len(todo), "written": written}


# ---------------------------------------------------------------------- Anthropic Message Batches
def _submit_anthropic(client, bodies) -> str:
    url, headers, _ = next(iter(bodies.values()))
    base = url.rsplit("/messages", 1)[0]
    reqs = [{"custom_id": h, "params": body} for h, (_, _, body) in bodies.items()]
    r = client._session.post(base + "/messages/batches", json={"requests": reqs}, headers=headers, timeout=600)
    r.raise_for_status()
    return r.json()["id"]


def _wait_anthropic(client, batch_id, poll_s, log) -> dict:
    p = client.profile
    base = p.base_url.rstrip("/") or "https://api.anthropic.com/v1"
    headers = {"x-api-key": p.api_key, "anthropic-version": "2023-06-01"}
    while True:
        r = client._session.get(f"{base}/messages/batches/{batch_id}", headers=headers, timeout=120)
        r.raise_for_status()
        info = r.json()
        if info.get("processing_status") == "ended":
            break
        log(f"  batch {batch_id}: {info.get('processing_status')} {info.get('request_counts', {})}")
        time.sleep(poll_s)
    r = client._session.get(info["results_url"], headers=headers, timeout=600)
    r.raise_for_status()
    out = {}
    for line in r.text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("result", {}).get("type") == "succeeded":
            out[row["custom_id"]] = row["result"]["message"]
    return out


# ---------------------------------------------------------------------- OpenAI Batch API
def _submit_openai(client, bodies) -> str:
    p = client.profile
    base = p.base_url.rstrip("/")
    auth = {"Authorization": f"Bearer {p.api_key}"}
    lines = "".join(json.dumps({"custom_id": h, "method": "POST", "url": "/v1/chat/completions", "body": body}) + "\n"
                    for h, (_, _, body) in bodies.items())
    f = client._session.post(base + "/files", headers=auth, data={"purpose": "batch"},
                             files={"file": ("batch.jsonl", io.BytesIO(lines.encode("utf-8")))}, timeout=600)
    f.raise_for_status()
    b = client._session.post(base + "/batches", headers={**auth, "Content-Type": "application/json"},
                             json={"input_file_id": f.json()["id"], "endpoint": "/v1/chat/completions",
                                   "completion_window": "24h"}, timeout=120)
    b.raise_for_status()
    return b.json()["id"]


def _wait_openai(client, batch_id, poll_s, log) -> dict:
    p = client.profile
    base = p.base_url.rstrip("/")
    auth = {"Authorization": f"Bearer {p.api_key}"}
    while True:
        r = client._session.get(f"{base}/batches/{batch_id}", headers=auth, timeout=120)
        r.raise_for_status()
        info = r.json()
        if info.get("status") in ("completed", "failed", "expired", "cancelled"):
            break
        log(f"  batch {batch_id}: {info.get('status')} {info.get('request_counts', {})}")
        time.sleep(poll_s)
    if not info.get("output_file_id"):
        return {}
    r = client._session.get(f"{base}/files/{info['output_file_id']}/content", headers=auth, timeout=600)
    r.raise_for_status()
    out = {}
    for line in r.text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        resp = row.get("response") or {}
        if resp.get("status_code") == 200:
            out[row["custom_id"]] = resp["body"]
    return out
