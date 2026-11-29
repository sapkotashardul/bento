"""Stateful Builder boundary. Cloud confidentiality requires a real attested runtime."""

import threading

from bento.cascades import CONDITIONS, construct_views
from bento.gum import Memory
from bento.protocol import ProtocolError


class Builder:
    def __init__(
        self,
        store,
        authority,
        model,
        schema,
        *,
        target="Food",
        condition="enum_cascade",
        clock=None,
        half_life_days=None,
    ):
        if condition not in CONDITIONS or condition == "full_gum":
            raise ValueError("public_service_condition")
        self.store, self.authority, self.model, self.schema = (
            store,
            authority,
            model,
            schema,
        )
        self.target, self.condition = target, condition
        self.clock = clock
        self.half_life_days = half_life_days
        self.memory = {}
        self.dirty = set()
        self.next_expiry = {}
        self.lock = threading.RLock()
        self.writer_locks = {}

    def _load(self, user):
        if user not in self.memory:
            data = self.store.read(user, "__memory__")
            self.memory[user] = Memory.restore(data) if data else Memory()
            lineage = self.store.read(user, "__lineage__")
            if lineage:
                self.next_expiry[user] = lineage.get("next_expiry")
                if lineage.get("dirty"):
                    self.dirty.add(user)
        return self.memory[user]

    def ingest(self, user, batch, *, refresh=True, as_of=None):
        with self.lock:
            writer = self.writer_locks.setdefault(user, threading.Lock())
        # Serialize updates for one user, while readers continue to see the last
        # committed view during model inference. All ORAM operations remain serialized.
        with writer:
            with self.lock:
                memory = Memory.restore(self._load(user).snapshot())
            changed = memory.update(batch, self.model)
            at = as_of if as_of is not None else memory.last_observed_at
            if at < memory.last_observed_at:
                raise ValueError("builder_as_of")
            updates = {(user, "__memory__"): memory.snapshot()}
            expiry = None
            if refresh:
                views, lineage = construct_views(
                    memory,
                    at,
                    self.model,
                    self.schema,
                    self.target,
                    half_life_days=self.half_life_days,
                )
                expiry = min(
                    (
                        p.valid_until
                        for p in memory.active(at)
                        if p.valid_until is not None
                    ),
                    default=None,
                )
                lineage.update(next_expiry=expiry, dirty=False)
                updates.update(
                    {
                        (user, f"{self.target}:{condition}"): value
                        for condition, value in views.items()
                    }
                )
                updates[(user, "__lineage__")] = lineage
            else:
                updates[(user, "__lineage__")] = {
                    "dirty": True,
                    "as_of": at,
                    "next_expiry": None,
                }
            with self.lock:
                self.store.write_many(updates)
                self.memory[user] = memory
                self.next_expiry[user] = expiry
                if refresh:
                    self.dirty.discard(user)
                else:
                    self.dirty.add(user)
            return {"changed": changed, "view_refreshed": refresh,
                    "update_counts": dict(memory.last_update_counts),
                    "view_decisions": lineage["decisions"] if refresh else []}

    def refresh(self, user, as_of):
        return self.ingest(user, [], refresh=True, as_of=as_of)

    def fetch(self, *, user, app, grant):
        with self.lock:
            self.authority.verify(grant, app=app, user=user, view=self.target)
            self._load(user)
            expiry = self.next_expiry.get(user)
            if user in self.dirty or (
                expiry is not None and (self.clock is None or self.clock() >= expiry)
            ):
                raise ProtocolError("view_requires_refresh")
            result = self.store.read(user, f"{self.target}:{self.condition}")
            if result is None:
                raise ProtocolError("view_unavailable")
            return result

    def experiment_view(self, user, condition):
        """Offline harness only: never expose this method as an application endpoint."""
        with self.lock:
            if condition not in CONDITIONS or user in self.dirty:
                raise ValueError("experiment_view")
            return self.store.read(user, f"{self.target}:{condition}")
