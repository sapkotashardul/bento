"""Clock-driven storage queues and fixed-size message exchange.

The clock, queues and plaintext belong inside the trusted boundary. This
prototype controls operation release/counts; it does not prove constant-time
ORAM internals, hide GPU activity, or implement an anonymous network.
"""

from __future__ import annotations

from concurrent.futures import Future
from copy import deepcopy
import json
import math
from queue import Empty, Full, Queue
import threading
import time

from bento.batching import wire_json
from bento.protocol import ProtocolError


class ScheduleError(RuntimeError):
    pass


class ScheduledViewStore:
    """One scheduled read slot, then one write slot, alternating indefinitely.

    Callers block on futures; a dedicated storage worker owns all ORAM accesses.
    Empty slots still execute the same operation budget. Cold memory/lineage
    loads use the same queues as normal view reads. Checkpoint/restore are
    maintenance outside the protected active session, not hidden by this class.
    """

    def __init__(self, store, *, queue_capacity=128):
        if type(queue_capacity) is not int or queue_capacity < 1:
            raise ValueError("queue_capacity")
        self._store = store
        self._reads, self._writes = Queue(queue_capacity), Queue(queue_capacity)
        self._lock = threading.RLock()
        self._tick_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._failed = None
        self._closed = False
        self.trace = []
        self.completed_slots = 0
        self.read_budget, self.write_budget = store.read_budget, store.write_budget
        # Trusted metadata used by Builder's transport-capacity check.
        self.records, self.chunk_bytes = store.records, store.chunk_bytes

    def _submit(self, queue, payload):
        with self._lock:
            if self._failed or self._closed:
                raise ScheduleError("schedule_unavailable") from self._failed
            future = Future()
            try:
                queue.put_nowait((deepcopy(payload), future))
            except Full as exc:
                raise ScheduleError("schedule_queue_full") from exc
            return future

    def read(self, user, view):
        return self._submit(self._reads, (user, view)).result()

    def write_many(self, updates):
        return self._submit(self._writes, updates).result()

    def _fail(self, exc):
        with self._lock:
            self._failed = exc
            self._stop.set()
            for queue in (self._reads, self._writes):
                while True:
                    try:
                        _, future = queue.get_nowait()
                    except Empty:
                        break
                    future.set_exception(ScheduleError("schedule_stopped"))

    def tick(self, *, scheduled_at=None):
        """Execute a public slot. Explicit calls support deterministic trace tests."""
        with self._tick_lock:
            if self._failed or self._closed:
                raise ScheduleError("schedule_unavailable")
            kind = "read" if self.completed_slots % 2 == 0 else "write"
            queue = self._reads if kind == "read" else self._writes
            budget = self.read_budget if kind == "read" else self.write_budget
            try:
                payload, future = queue.get_nowait()
            except Empty:
                payload, future = None, None
            oram = self._store.oram
            before, before_io = oram.accesses, len(oram.disk.trace)
            started = time.monotonic()
            result, error = None, None
            try:
                if future is None:
                    oram.batch([], budget=budget)
                elif kind == "read":
                    result = self._store.read(*payload)
                else:
                    result = self._store.write_many(payload)
            except Exception as exc:
                error = exc
                used = oram.accesses - before
                if used == 0 and not oram.failed and not self._store.failed:
                    # E.g. rejected capacity/unknown key: still pay the slot budget.
                    try:
                        oram.batch([], budget=budget)
                    except Exception as padding_error:
                        if future is not None:
                            future.set_exception(padding_error)
                        self._fail(padding_error)
                        raise
                elif used != budget or oram.failed or self._store.failed:
                    if future is not None:
                        future.set_exception(exc)
                    self._fail(exc)
                    raise
            used = oram.accesses - before
            if used != budget:
                exc = ScheduleError("schedule_access_budget_mismatch")
                if future is not None:
                    future.set_exception(exc)
                self._fail(exc)
                raise exc
            self.trace.append(
                {
                    "slot": self.completed_slots,
                    "kind": kind,
                    "dummy_slot": future is None,
                    "request_failed": error is not None,
                    "scheduled_at": scheduled_at,
                    "started_at": started,
                    "duration_seconds": time.monotonic() - started,
                    "logical_accesses": used,
                    "disk_io_bytes": sum(row[2] for row in oram.disk.trace[before_io:]),
                }
            )
            self.completed_slots += 1
            if future is not None:
                if error is not None:
                    future.set_exception(error)
                else:
                    future.set_result(result)

    def start(self, *, interval_seconds=1.0, max_start_lateness=0.25):
        if any(
            type(x) not in (int, float) or not math.isfinite(x) or x <= 0
            for x in (interval_seconds, max_start_lateness)
        ):
            raise ValueError("schedule_interval")
        with self._lock:
            if self._thread is not None or self._closed or self._failed:
                raise ScheduleError("schedule_already_started_or_closed")

            def work():
                deadline = time.monotonic() + interval_seconds
                try:
                    while not self._stop.wait(max(0, deadline - time.monotonic())):
                        if time.monotonic() - deadline > max_start_lateness:
                            raise ScheduleError("schedule_start_deadline_missed")
                        self.tick(scheduled_at=deadline)
                        deadline += interval_seconds
                        if time.monotonic() > deadline:
                            raise ScheduleError("schedule_slot_overrun")
                except Exception as exc:
                    self._fail(exc)

            self._thread = threading.Thread(
                target=work, name="bento-storage-clock", daemon=True
            )
            self._thread.start()

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30)
            if self._thread.is_alive():
                raise ScheduleError("schedule_worker_did_not_stop")
        self._fail(ScheduleError("schedule_closed"))
        self._closed = True

    @property
    def failed(self):
        return self._failed is not None


class PaddedMailbox:
    """One fixed-size message per externally scheduled exchange.

    Use independent send/receive keys bound to one authenticated session. The
    session's user identity is established outside the message, inside the TEE.
    enqueue() never sends. receive() never performs inference or storage I/O.
    Model workers drain take() and enqueue replies; the next clock slot sends
    a reply or a dummy. The HTTP adapter and session lifecycle are separate.
    """

    def __init__(self, sender, receiver, *, queue_capacity=128):
        if type(queue_capacity) is not int or queue_capacity < 1:
            raise ValueError("queue_capacity")
        self.sender, self.receiver = sender, receiver
        self.outgoing, self.incoming = Queue(queue_capacity), Queue(queue_capacity)
        self.last_send_slot = self.last_receive_slot = -1

    @staticmethod
    def encode_message(message_id, body):
        if (
            type(message_id) is not str
            or not 0 < len(message_id) <= 80
            or type(body) is not dict
        ):
            raise ValueError("mailbox_message")
        return wire_json({"type": "message", "id": message_id, "body": body}).encode()

    def enqueue(self, message_id, body):
        message = self.encode_message(message_id, body)
        if len(message) > self.sender.payload_capacity:
            raise ValueError("mailbox_message_capacity")
        try:
            self.outgoing.put_nowait(message)
        except Full as exc:
            raise ScheduleError("mailbox_queue_full") from exc

    @staticmethod
    def decode_message(raw):
        value = json.loads(raw)
        if (
            type(value) is not dict
            or set(value) != {"type", "id", "body"}
            or value["type"] != "message"
            or type(value["id"]) is not str
            or not 0 < len(value["id"]) <= 80
            or type(value["body"]) is not dict
        ):
            raise ProtocolError("mailbox_envelope")
        return value["id"], value["body"]

    def send_slot(self, slot):
        if type(slot) is not int or slot != self.last_send_slot + 1:
            raise ScheduleError("mailbox_send_slot")
        try:
            message = self.outgoing.get_nowait()
        except Empty:
            message = wire_json({"type": "dummy"}).encode()
        output = self.sender.seal(message)
        self.last_send_slot = slot
        return output

    def receive_slot(self, slot, ciphertext):
        if type(slot) is not int or slot != self.last_receive_slot + 1:
            raise ScheduleError("mailbox_receive_slot")
        value = json.loads(self.receiver.open(ciphertext))
        self.last_receive_slot = slot
        if value == {"type": "dummy"}:
            return
        if (
            type(value) is not dict
            or set(value) != {"type", "id", "body"}
            or value["type"] != "message"
            or type(value["id"]) is not str
            or not 0 < len(value["id"]) <= 80
            or type(value["body"]) is not dict
        ):
            raise ProtocolError("mailbox_envelope")
        try:
            self.incoming.put_nowait((value["id"], value["body"]))
        except Full as exc:
            raise ScheduleError("mailbox_inbox_full") from exc

    def take(self):
        try:
            return self.incoming.get_nowait()
        except Empty:
            return None
