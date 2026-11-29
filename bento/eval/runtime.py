"""Shared multiuser storage for sequential, label-blind experiment replay.

This is an offline harness, not the production TEE bootstrap. The experiment
controller may inspect private state; that inspection must not become host logs.
"""

from contextlib import nullcontext
import threading

from bento.builder import Builder
from bento.cascades import CONDITIONS
from bento.protocol import GrantAuthority
from bento.scheduling import ScheduledViewStore
from bento.storage import PathORAMStore
from bento.views import PrivateViewStore


def experiment_layout(users):
    layout = {}
    for user in users:
        layout[(user, "__memory__")] = 64
        layout[(user, "__lineage__")] = 16
        layout.update({(user, f"Food:{c}"): 16 for c in CONDITIONS})
    return layout


class SharedRuntime:
    def __init__(self, users, *, path, model, schema, storage_interval=None):
        users = list(users)
        if (
            not users
            or any(type(u) is not str or not u for u in users)
            or len(set(users)) != len(users)
        ):
            raise ValueError("runtime_users")
        self.users = frozenset(users)
        self.model, self.schema = model, schema
        self.storage_interval = storage_interval
        self.case_lock = threading.Lock()
        self.started_cases = set()
        self.closed = False
        layout = experiment_layout(users)
        self.oram = PathORAMStore(path, capacity=sum(layout.values()))
        self.private_store = PrivateViewStore(self.oram, layout)
        self.scheduler = (
            ScheduledViewStore(self.private_store)
            if storage_interval is not None
            else None
        )
        self.store = self.scheduler or self.private_store
        # Each experiment supplies its own historical cutoff explicitly. A single
        # user's historical cutoff must never become the clock for all users.
        self.builder = Builder(self.store, GrantAuthority(), model, schema)
        try:
            if self.scheduler:
                self.scheduler.start(interval_seconds=storage_interval)
        except Exception:
            self.oram.close()
            raise

    def snapshot(self):
        # The scheduler may perform dummy work while models are busy. Capture
        # complete slots so that byte/access deltas never include half a slot.
        lock = self.scheduler._tick_lock if self.scheduler else self.builder.lock
        with lock:
            return {
                "schedule_failed": self.scheduler.failed if self.scheduler else False,
                "logical_accesses": self.oram.accesses,
                **self.private_store.measurements,
                "physical_io_bytes": sum(row[2] for row in self.oram.disk.trace),
                "disk_bytes": self.oram.disk.path.stat().st_size,
                "write_budget": self.store.write_budget,
                "read_budget": self.store.read_budget,
                "max_stash": self.oram.max_stash,
                "dummy_slots": sum(t["dummy_slot"] for t in self.scheduler.trace)
                if self.scheduler
                else 0,
                "dummy_slot_io_bytes": sum(
                    t["disk_io_bytes"] for t in self.scheduler.trace if t["dummy_slot"]
                )
                if self.scheduler
                else 0,
                "scheduled_slots": self.scheduler.completed_slots
                if self.scheduler
                else 0,
            }

    def report(self):
        return {
            **self.snapshot(),
            "users": len(self.users),
            "oram_files": 1,
            "storage_interval_seconds": self.storage_interval,
            "schedule": list(self.scheduler.trace) if self.scheduler else [],
            "scope": "One shared tree containing all users and four research conditions; allocation is counted once. Initialization and final cleanup are outside the active schedule. Per-slot timings are measured, not claimed constant-time.",
        }

    def close(self):
        if not self.closed:
            if self.scheduler:
                self.scheduler.close()
            self.oram.close()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
