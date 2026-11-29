"""Versioned, evidence-linked memory. Semantic extraction remains model-dependent."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math

from bento.retrieval import search


@dataclass(frozen=True)
class Proposition:
    id: str
    version: int
    text: str
    subject: str
    domains: tuple[str, ...]
    kind: str
    evidence_ids: tuple[str, ...]
    last_supported_at: int
    valid_until: int | None = None
    status: str = "active"

    def active(self, as_of):
        return (
            self.status == "active"
            and self.last_supported_at <= as_of
            and (self.valid_until is None or as_of < self.valid_until)
        )

    def recency(self, as_of, half_life_days=None):
        if half_life_days is None:
            return 1.0
        if not math.isfinite(half_life_days) or half_life_days <= 0:
            raise ValueError("half_life")
        return 2 ** (
            -max(0, as_of - self.last_supported_at) / (86400000 * half_life_days)
        )


class Memory:
    def __init__(self):
        self.observations = {}
        self.propositions = {}
        self.versions = []
        self.last_observed_at = -1
        self.next_id = 0
        self.last_update_counts = {}

    def active(self, as_of):
        return [p for p in self.propositions.values() if p.active(as_of)]

    def snapshot(self):
        return {
            "observations": self.observations,
            "propositions": [asdict(p) for p in self.propositions.values()],
            "versions": self.versions,
            "last_observed_at": self.last_observed_at,
            "next_id": self.next_id,
        }

    @classmethod
    def restore(cls, data):
        memory = cls()
        memory.observations = deepcopy(data["observations"])
        memory.propositions = {
            p["id"]: Proposition(
                **{
                    **p,
                    "domains": tuple(p["domains"]),
                    "evidence_ids": tuple(p["evidence_ids"]),
                }
            )
            for p in data["propositions"]
        }
        memory.versions = deepcopy(data["versions"])
        memory.last_observed_at = data["last_observed_at"]
        memory.next_id = data["next_id"]
        return memory

    def _proposition(
        self, raw, observations, ident, version, allowed_evidence, old=None
    ):
        fields = {"text", "subject", "domains", "kind", "evidence_ids", "valid_until"}
        if type(raw) is not dict or set(raw) != fields:
            raise ValueError("proposition_fields")
        if type(raw["text"]) is not str or not 0 < len(raw["text"]) <= 4096:
            raise ValueError("proposition_text")
        if type(raw["subject"]) is not str or not 0 < len(raw["subject"]) <= 80:
            raise ValueError("proposition_subject")
        if (
            type(raw["domains"]) is not list
            or not raw["domains"]
            or any(type(d) is not str or not d or len(d) > 80 for d in raw["domains"])
        ):
            raise ValueError("proposition_domains")
        if raw["kind"] not in ("fact", "inference"):
            raise ValueError("proposition_kind")
        evidence = raw["evidence_ids"]
        if (
            type(evidence) is not list
            or not evidence
            or any(type(e) is not str or e not in allowed_evidence for e in evidence)
        ):
            raise ValueError("proposition_evidence")
        last = max(observations[e]["timestamp"] for e in evidence)
        until = raw["valid_until"]
        if until is not None and (type(until) is not int or until < 0):
            raise ValueError("proposition_expiry")
        if old:
            evidence = sorted(set(old.evidence_ids) | set(evidence))
            last = max(observations[e]["timestamp"] for e in evidence)
        return Proposition(
            ident,
            version,
            raw["text"],
            raw["subject"],
            tuple(sorted(set(raw["domains"]))),
            raw["kind"],
            tuple(sorted(set(evidence))),
            last,
            until,
        )

    def update(self, batch, model, *, retrieval_limit=8):
        """At most one proposal and one revision call per batch; commit atomically."""
        if not batch:
            return []
        # Retry is idempotent, but reusing an ID for different contents is rejected.
        new = []
        for obs in batch:
            if obs["id"] in self.observations:
                if obs != self.observations[obs["id"]]:
                    raise ValueError("observation_id_conflict")
            else:
                new.append(obs)
        if not new:
            return []
        ids = [o["id"] for o in new]
        dates = [o["timestamp"] for o in new]
        if (
            len(set(ids)) != len(ids)
            or dates != sorted(dates)
            or dates[0] < self.last_observed_at
        ):
            raise ValueError("observation_timeline")
        staged = Memory.restore(self.snapshot())
        staged.observations.update({o["id"]: deepcopy(o) for o in new})
        response = model.complete(
            "propose",
            {
                "observations": new,
                "as_of": dates[-1],
                "as_of_utc": datetime.fromtimestamp(
                    dates[-1] / 1000, timezone.utc
                ).isoformat(),
            },
        )
        if (
            type(response) is not dict
            or set(response) != {"propositions"}
            or type(response["propositions"]) is not list
            or len(response["propositions"]) > 64
        ):
            raise ValueError("proposal_response")
        drafts = response["propositions"]
        for draft in drafts:
            staged._proposition(draft, staged.observations, "draft", 1, set(ids))
        # Retrieve old facts without recency suppression. Include a bounded subject/domain
        # fallback; its recall is measured empirically, not claimed complete.
        retrieved = {}
        for draft in drafts:
            for p in search(self.propositions.values(), draft["text"], retrieval_limit):
                retrieved[p.id] = p
            fallback = [
                p
                for p in self.propositions.values()
                if p.subject == draft["subject"]
                and set(p.domains) & set(draft["domains"])
            ]
            for p in sorted(fallback, key=lambda p: (-p.last_supported_at, p.id))[
                :retrieval_limit
            ]:
                retrieved[p.id] = p
        if drafts and retrieved:
            evidence_ids = set(ids) | {
                e for p in retrieved.values() for e in p.evidence_ids
            }
            revised = model.complete(
                "revise",
                {
                    "observations": [
                        staged.observations[e] for e in sorted(evidence_ids)
                    ],
                    "proposals": drafts,
                    "existing": [asdict(p) for p in retrieved.values()],
                    "as_of": dates[-1],
                    "as_of_utc": datetime.fromtimestamp(
                        dates[-1] / 1000, timezone.utc
                    ).isoformat(),
                },
            )
            if (
                type(revised) is not dict
                or set(revised) != {"operations"}
                or type(revised["operations"]) is not list
            ):
                raise ValueError("revision_response")
            operations = revised["operations"]
        else:
            evidence_ids = set(ids)
            operations = [
                {"action": "add", "id": None, "proposition": d} for d in drafts
            ]
        changed, touched = [], set()
        for op in operations:
            if (
                type(op) is not dict
                or set(op) != {"action", "id", "proposition"}
                or op["action"] not in ("add", "revise", "confirm", "supersede")
            ):
                raise ValueError("revision_operation")
            action, ident, old = op["action"], op["id"], None
            if action == "add":
                if ident is not None:
                    raise ValueError("add_identity")
                ident = f"p{staged.next_id:06d}"
                staged.next_id += 1
            else:
                if type(ident) is not str or ident not in retrieved or ident in touched:
                    raise ValueError("revision_identity")
                old = staged.propositions[ident]
                touched.add(ident)
            if action == "supersede":
                if op["proposition"] is not None:
                    raise ValueError("supersede_payload")
                prop = Proposition(
                    **{
                        **asdict(old),
                        "version": old.version + 1,
                        "status": "superseded",
                    }
                )
            else:
                prop = staged._proposition(
                    op["proposition"],
                    staged.observations,
                    ident,
                    old.version + 1 if old else 1,
                    evidence_ids,
                    old,
                )
                if not set(op["proposition"]["evidence_ids"]) & set(ids):
                    raise ValueError("update_without_new_evidence")
                if action == "confirm" and (
                    prop.text,
                    prop.subject,
                    prop.domains,
                    prop.kind,
                    prop.valid_until,
                ) != (old.text, old.subject, old.domains, old.kind, old.valid_until):
                    raise ValueError("confirmation_changes_fact")
            if old:
                staged.versions.append(asdict(old))
            staged.propositions[ident] = prop
            changed.append(ident)
        staged.last_observed_at = dates[-1]
        staged.last_update_counts = {
            "proposed": len(drafts),
            "retrieved_existing": len(retrieved),
            **{action: sum(op["action"] == action for op in operations)
               for action in ("add", "revise", "confirm", "supersede")},
            "active_after": len(staged.active(dates[-1])),
        }
        self.__dict__.update(staged.__dict__)
        return changed
