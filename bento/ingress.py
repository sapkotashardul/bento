"""Padded device uploads with inference separated from the HTTP exchange.

Sessions and keys must be installed by an authenticated bootstrap. This module
does not implement attestation, anonymity, or constant-time request handling.
"""

from dataclasses import dataclass, field
import json
import math
import threading
import time
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field

from bento.scheduling import PaddedMailbox, ScheduleError


class UploadBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    observations: list[dict] = Field(max_length=40)
    as_of: int

    def checked(self):
        fields = {"id", "timestamp", "rating", "review_title", "text", "product_title"}
        if any(
            set(o) != fields
            or type(o["timestamp"]) is not int
            or o["timestamp"] >= self.as_of
            for o in self.observations
        ):
            raise ValueError("upload_observations")
        return self


@dataclass
class UploadSession:
    user: str
    mailbox: PaddedMailbox
    lock: threading.Lock = field(default_factory=threading.Lock)
    seen: set = field(default_factory=set)
    failed: bool = False


class UploadWorker:
    """One bounded, shared worker for pre-established user sessions.

    The HTTP route only queues messages. This worker performs model/storage
    work later and queues a small acknowledgement for a future exchange slot.
    """

    def __init__(self, builder, sessions, *, max_messages=4096):
        if type(max_messages) is not int or max_messages < 1:
            raise ValueError("upload_message_limit")
        if not sessions or any(not u or u != s.user for u, s in sessions.items()):
            raise ValueError("upload_session_identity")
        self.builder, self.sessions = builder, dict(sessions)
        self.max_messages = max_messages
        self.stop = threading.Event()
        self.thread = None
        self.failed = None

    def process_one(self, session):
        message = session.mailbox.take()
        if message is None:
            return False
        ident, body = message
        status = "rejected"
        try:
            if ident in session.seen or len(session.seen) >= self.max_messages:
                raise ValueError("duplicate_or_exhausted_upload_session")
            session.seen.add(ident)
            request = UploadBody.model_validate(body).checked()
            # Identity comes from the established session, never an uploaded field.
            self.builder.ingest(session.user, request.observations, as_of=request.as_of)
            status = "committed"
        except Exception:
            # No raw exception text, observations, or model output in replies/logs.
            # Failed writes/integrity checks are not retried by the transport.
            pass
        try:
            session.mailbox.enqueue(ident, {"status": status})
        except ScheduleError:
            # A client that stops draining its reply queue must not exhaust or
            # terminate every other user's session on the shared worker.
            session.failed = True
        return True

    def start(self):
        if self.thread is not None:
            raise ScheduleError("upload_worker_already_started")

        def work():
            try:
                while not self.stop.is_set():
                    for session in self.sessions.values():
                        if self.stop.is_set():
                            return
                        if not session.failed:
                            self.process_one(session)
                    self.stop.wait(0.01)
            except Exception as exc:
                self.failed = type(exc).__name__
                self.stop.set()
                for session in self.sessions.values():
                    session.failed = True

        self.thread = threading.Thread(
            target=work, name="bento-upload-worker", daemon=True
        )
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=30)
            if self.thread.is_alive():
                raise ScheduleError("upload_worker_did_not_stop")


class PacedUploadClient:
    """Fixed-duration upload/ack exchanges; no early exit on real-work completion.

    A missed deadline or network error terminates the session. There is no
    automatic retry, skipped slot, size expansion, or catch-up burst.
    """

    def __init__(self, url, token, mailbox, *, client=None):
        import httpx

        parsed = urlparse(url)
        if parsed.scheme != "https" and not (
            parsed.scheme == "http"
            and parsed.hostname in {"localhost", "127.0.0.1", "testserver"}
        ):
            raise ValueError("upload_transport")
        self.url, self.token, self.mailbox = url.rstrip("/"), token, mailbox
        self.client = client or httpx.Client(timeout=5)
        self.trace = []
        self.failed = False
        self.started = False
        self._pending = {}
        self._rejected = set()
        self._pending_lock = threading.Lock()

    def enqueue(self, message_id, body):
        """Retain the source until its complete update receives a committed ACK.

        This outbox is in memory. The controller must also keep its original
        source data for crash recovery; no durable delivery claim is made here.
        """
        raw = PaddedMailbox.encode_message(message_id, body)
        with self._pending_lock:
            if message_id in self._pending:
                raise ValueError("upload_id_already_pending")
            if len(self._pending) >= self.mailbox.outgoing.maxsize:
                raise ScheduleError("upload_pending_queue_full")
            self.mailbox.enqueue(message_id, body)
            self._pending[message_id] = raw

    def collect_acknowledgements(self):
        results = []
        with self._pending_lock:
            while (message := self.mailbox.take()) is not None:
                ident, body = message
                if (
                    ident not in self._pending
                    or set(body) != {"status"}
                    or body["status"] not in {"committed", "rejected"}
                ):
                    self.failed = True
                    raise ScheduleError("unexpected_upload_acknowledgement")
                if body["status"] == "committed":
                    del self._pending[ident]
                    self._rejected.discard(ident)
                else:
                    self._rejected.add(ident)
                results.append({"id": ident, **body})
        return results

    def pending_uploads(self):
        """Copy retained sources, including failed or partially transmitted jobs."""
        with self._pending_lock:
            return [
                {
                    "id": ident,
                    "body": json.loads(raw)["body"],
                    "status": "rejected" if ident in self._rejected else "awaiting_ack",
                }
                for ident, raw in self._pending.items()
            ]

    def exchange(self, slot):
        if self.failed:
            raise ScheduleError("upload_session_failed")
        try:
            upload = self.mailbox.send_slot(slot)
            response = self.client.post(
                f"{self.url}/exchange/{slot}",
                content=upload,
                headers={
                    "Authorization": f"Bearer {self.token}",
                    "Content-Type": "application/octet-stream",
                },
            )
            response.raise_for_status()
            self.mailbox.receive_slot(slot, response.content)
            self.trace.append(
                {
                    "slot": slot,
                    "upload_bytes": len(upload),
                    "reply_bytes": len(response.content),
                }
            )
        except Exception:
            self.failed = True
            raise

    def run(self, *, slots, interval_seconds, max_start_lateness=0.25):
        if type(slots) is not int or not 1 <= slots <= 10000:
            raise ValueError("upload_slot_count")
        if any(
            type(x) not in (int, float) or not math.isfinite(x) or x <= 0
            for x in (interval_seconds, max_start_lateness)
        ):
            raise ValueError("upload_interval")
        if self.started or self.failed or self.mailbox.last_send_slot != -1:
            raise ScheduleError("fresh_upload_session_required")
        self.started = True
        deadline = time.monotonic() + interval_seconds
        try:
            for slot in range(slots):
                time.sleep(max(0, deadline - time.monotonic()))
                started = time.monotonic()
                if started - deadline > max_start_lateness:
                    raise ScheduleError("upload_start_deadline_missed")
                self.exchange(slot)
                self.trace[-1].update(
                    scheduled_at=deadline,
                    started_at=started,
                    duration_seconds=time.monotonic() - started,
                )
                deadline += interval_seconds
                if time.monotonic() > deadline:
                    raise ScheduleError("upload_slot_overrun")
        except Exception:
            self.failed = True
            raise

    def close(self):
        self.client.close()
