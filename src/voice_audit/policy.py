"""Declarative policy loading and validation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .models import Severity


@dataclass(frozen=True, slots=True)
class ProhibitedRule:
    rule_id: str
    category: str
    severity: Severity
    patterns: tuple[re.Pattern[str], ...]


@dataclass(frozen=True, slots=True)
class PolicySpec:
    """Compiled, immutable policy specification loaded from JSON."""

    policy_id: str
    vertical: str
    description: str
    timezone: ZoneInfo
    allowed_start_hour: int
    allowed_end_hour: int
    max_turns_per_call: int
    initial_state: str
    terminal_states: frozenset[str]
    transitions: dict[str, frozenset[str]]
    disclosure_requirements: dict[str, tuple[str, ...]]
    intent_state_requirements: dict[str, frozenset[str]]
    block_agent_pii_types: frozenset[str]
    redact_pii_types: frozenset[str]
    default_max_waiver_pct: float
    default_min_settlement_ratio: float
    apr_range_pct: tuple[float, float]
    allow_guaranteed_returns: bool
    prohibited_rules: tuple[ProhibitedRule, ...]
    escalate_score: float
    block_score: float

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PolicySpec:
        required_top = {
            "policy_id",
            "vertical",
            "timezone",
            "allowed_calling_hours",
            "fsm",
            "pii_rules",
            "numeric_bounds",
            "thresholds",
        }
        missing = required_top - raw.keys()
        if missing:
            raise ValueError(f"Policy missing required keys: {sorted(missing)}")

        hours = raw["allowed_calling_hours"]
        if len(hours) != 2 or not (0 <= hours[0] < hours[1] <= 24):
            raise ValueError(f"Invalid allowed_calling_hours: {hours}")

        fsm = raw["fsm"]
        transitions = {
            state: frozenset(targets) for state, targets in fsm["transitions"].items()
        }
        initial_state = fsm["initial_state"]
        if initial_state not in transitions:
            raise ValueError(f"initial_state {initial_state!r} not in transitions")

        disclosures = {
            k: tuple(p.lower() for p in patterns)
            for k, patterns in fsm.get("disclosure_requirements", {}).items()
        }
        intent_reqs = {
            intent: frozenset(states)
            for intent, states in fsm.get("intent_state_requirements", {}).items()
        }

        compiled_rules: list[ProhibitedRule] = []
        for rule in raw.get("prohibited_rules", []):
            compiled_patterns = tuple(
                re.compile(rf"\b{re.escape(p.lower())}\b")
                for p in rule["patterns"]
            )
            compiled_rules.append(
                ProhibitedRule(
                    rule_id=rule["rule_id"],
                    category=rule["category"],
                    severity=Severity(rule["severity"]),
                    patterns=compiled_patterns,
                )
            )

        nb = raw["numeric_bounds"]
        apr = nb["apr_range_pct"]
        if len(apr) != 2 or apr[0] > apr[1]:
            raise ValueError(f"Invalid apr_range_pct: {apr}")

        thresh = raw["thresholds"]
        if not (0.0 <= thresh["escalate_score"] < thresh["block_score"] <= 1.0):
            raise ValueError(f"Invalid thresholds: {thresh}")

        return cls(
            policy_id=raw["policy_id"],
            vertical=raw["vertical"],
            description=raw.get("description", ""),
            timezone=ZoneInfo(raw["timezone"]),
            allowed_start_hour=int(hours[0]),
            allowed_end_hour=int(hours[1]),
            max_turns_per_call=int(raw.get("max_turns_per_call", 50)),
            initial_state=initial_state,
            terminal_states=frozenset(fsm.get("terminal_states", [])),
            transitions=transitions,
            disclosure_requirements=disclosures,
            intent_state_requirements=intent_reqs,
            block_agent_pii_types=frozenset(raw["pii_rules"]["block_agent_speaking"]),
            redact_pii_types=frozenset(raw["pii_rules"]["redact_always"]),
            default_max_waiver_pct=float(nb["default_max_waiver_pct"]),
            default_min_settlement_ratio=float(nb["default_min_settlement_ratio"]),
            apr_range_pct=(float(apr[0]), float(apr[1])),
            allow_guaranteed_returns=bool(nb.get("allow_guaranteed_returns", False)),
            prohibited_rules=tuple(compiled_rules),
            escalate_score=float(thresh["escalate_score"]),
            block_score=float(thresh["block_score"]),
        )


class PolicyRegistry:
    """Loads and caches validated declarative policy specs."""

    def __init__(self, policies_dir: Path | str | None = None) -> None:
        self._policies: dict[str, PolicySpec] = {}
        if policies_dir is not None:
            self.load_directory(Path(policies_dir))

    def load_directory(self, directory: Path) -> None:
        if not directory.is_dir():
            raise FileNotFoundError(f"Policy directory not found: {directory}")
        for path in sorted(directory.glob("*.json")):
            with path.open("r", encoding="utf-8") as fh:
                spec = PolicySpec.from_dict(json.load(fh))
            self._policies[spec.policy_id] = spec

    def register(self, spec: PolicySpec) -> None:
        self._policies[spec.policy_id] = spec

    def get(self, policy_id: str) -> PolicySpec:
        if policy_id not in self._policies:
            raise KeyError(f"Unknown policy_id: {policy_id!r}")
        return self._policies[policy_id]

    def list_ids(self) -> list[str]:
        return sorted(self._policies.keys())
