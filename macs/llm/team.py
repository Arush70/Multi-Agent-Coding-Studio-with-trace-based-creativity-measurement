"""Mixed-lab teams: each studio role played by a model from a different lab.

A team profile in config/models.yaml names an existing profile for each role:

    mixed_lab:
      model: mixed-lab                 # the name used for this team in traces and results
      team:
        innovator: fable52
        engineer: gpt62_sol
        critic: gemini38_flash_vertex
        learner: deepseek_v41_flash
        default: gpt62_sol             # any other call (tutor, single prompt)

TeamClient looks like an ordinary LLMClient to the orchestrator. It recognises each call's role
from the role's system prompt and sends the call to that role's client, so the orchestrator, the
prompts and the trace format are unchanged. Every member client keeps its own cache, prices and
spending cap, and writes to the same cost ledger.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# the same role prompts the orchestrator uses
PROMPTS = yaml.safe_load((Path(__file__).resolve().parents[1] / "prompts" / "roles.yaml").read_text(encoding="utf-8"))

ROLES = ("innovator", "engineer", "critic", "learner", "default")


def role_of(messages: list[dict[str, str]]) -> str:
    """The studio role a request belongs to, from its system prompt."""
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    if system in (PROMPTS["innovator"], PROMPTS["innovator_neutral"]):
        return "innovator"
    if system == PROMPTS["engineer"]:
        return "engineer"
    if system in (PROMPTS["critic"], PROMPTS["critic_selection"]):
        return "critic"
    learner_head = PROMPTS["learner_base"].split("{persona}")[0]
    if learner_head and system.startswith(learner_head):
        return "learner"
    return "default"


@dataclass
class TeamProfile:
    """Stands in for ModelProfile: what the orchestrator, the runner and the traces read."""
    name: str
    model: str
    members: dict[str, Any]                       # role -> member ModelProfile
    context_length: int = 8192
    budget_usd: float | None = None
    price_in: float = 0.0
    price_out: float = 0.0
    extra_body: dict[str, Any] = field(default_factory=dict)

    @property
    def paid(self) -> bool:
        return any(getattr(p, "paid", False) for p in self.members.values())

    @property
    def identity(self) -> dict[str, Any]:
        return {"profile": self.name, "model": self.model, "revision": "", "quantisation": "",
                "temperature": next(iter(self.members.values())).temperature,
                "team": {role: {"profile": p.name, "model": p.model} for role, p in self.members.items()},
                "context_length": self.context_length}


class TeamClient:
    def __init__(self, name: str, model: str, clients: dict[str, Any]):
        missing = [r for r in ROLES if r not in clients]
        if missing:
            raise ValueError(f"team '{name}' needs a profile for: {', '.join(missing)}")
        self.clients = clients
        first = clients["default"]
        self.profile = TeamProfile(name=name, model=model,
                                   members={r: c.profile for r, c in clients.items()},
                                   context_length=max(c.profile.context_length for c in clients.values()))
        self.seed = first.seed
        self.ledger = first.ledger
        self.calls: dict[str, int] = {r: 0 for r in ROLES}

    def chat(self, messages, **kw):
        role = role_of(messages)
        self.calls[role] += 1
        return self.clients[role].chat(messages, **kw)

    def spent_usd(self, profile: str | None = None) -> float:
        # the team's spend is the sum of its members' spend
        c = self.clients["default"]
        if profile is None:
            return c.spent_usd()
        return sum(c.spent_usd(p.name) for p in {id(p): p for p in self.profile.members.values()}.values())
