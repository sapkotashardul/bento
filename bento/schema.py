"""Deterministic feature-vocabulary validator for structured enum cascades."""
from __future__ import annotations

import json
from pathlib import Path

ACTIONS = frozenset({"PREFER", "AVOID", "RANK_LAST"})


class FeatureSchema:
    """Validates that structured cascade entries match a frozen domain vocabulary."""

    def __init__(self, path: str | Path):
        self.data = json.loads(Path(path).read_text())
        self.features = self.data["views"]

    def validate(self, view: str, entries: list[dict]) -> list[dict[str, str]]:
        if view not in self.features or type(entries) is not list:
            raise ValueError("enum_view")

        seen: set[str] = set()
        validated = []
        allowed = self.features[view]
        for entry in entries:
            if (
                type(entry) is not dict
                or set(entry) != {"feature", "action"}
                or type(entry["feature"]) is not str
                or entry["feature"] not in allowed
                or type(entry["action"]) is not str
                or entry["action"] not in ACTIONS
            ):
                raise ValueError("invalid_enum")
            if entry["feature"] in seen:
                raise ValueError("duplicate_enum_feature")
            seen.add(entry["feature"])
            validated.append({"feature": entry["feature"], "action": entry["action"]})
        return sorted(validated, key=lambda item: item["feature"])
