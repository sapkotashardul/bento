"""Bounded, lossless multipart messages inside fixed-size encrypted slots.

Fragment offsets, total length and message digest are encrypted. Only complete,
authenticated messages enter the Builder's inbox. Sessions do not interleave
different messages or resume partial messages under new keys.
"""

import hashlib
from queue import Empty, Full, Queue
import secrets
import struct
import threading

from bento.protocol import ProtocolError
from bento.scheduling import PaddedMailbox, ScheduleError


class ChunkedMailbox:
    # version, kind, transfer ID, total bytes, offset, part bytes, whole-message hash
    header = struct.Struct(">BB16sIII32s")
    encode_message = staticmethod(PaddedMailbox.encode_message)

    def __init__(self, sender, receiver, *, max_message_bytes, queue_capacity=16):
        if (
            type(max_message_bytes) is not int
            or not 1 <= max_message_bytes <= 16 * 1024**2
        ):
            raise ValueError("multipart_message_limit")
        if type(queue_capacity) is not int or queue_capacity < 1:
            raise ValueError("multipart_queue_limit")
        if min(sender.payload_capacity, receiver.payload_capacity) <= self.header.size:
            raise ValueError("multipart_slot_capacity")
        self.sender, self.receiver = sender, receiver
        self.max_message_bytes = max_message_bytes
        self.outgoing, self.incoming = Queue(queue_capacity), Queue(queue_capacity)
        self.last_send_slot = self.last_receive_slot = -1
        self._sending = self._receiving = None
        self._send_lock, self._receive_lock = threading.Lock(), threading.Lock()
        self.failed = False

    @property
    def fragment_bytes(self):
        return self.sender.payload_capacity - self.header.size

    def enqueue(self, message_id, body):
        raw = self.encode_message(message_id, body)
        if len(raw) > self.max_message_bytes:
            raise ValueError("multipart_message_capacity")
        if self.failed:
            raise ProtocolError("multipart_session_failed")
        try:
            # Queue the entire message atomically; no partial enqueue on overflow.
            self.outgoing.put_nowait(raw)
        except Full as exc:
            raise ScheduleError("mailbox_queue_full") from exc

    def send_slot(self, slot):
        with self._send_lock:
            if self.failed or type(slot) is not int or slot != self.last_send_slot + 1:
                raise ProtocolError("multipart_send_slot")
            if self._sending is None:
                try:
                    raw = self.outgoing.get_nowait()
                    self._sending = [
                        raw,
                        secrets.token_bytes(16),
                        hashlib.sha256(raw).digest(),
                        0,
                    ]
                except Empty:
                    pass
            if self._sending is None:
                payload = self.header.pack(2, 0, bytes(16), 0, 0, 0, bytes(32))
            else:
                raw, ident, digest, offset = self._sending
                part = raw[offset : offset + self.fragment_bytes]
                payload = (
                    self.header.pack(2, 1, ident, len(raw), offset, len(part), digest)
                    + part
                )
            output = self.sender.seal(payload)
            self.last_send_slot = slot
            if self._sending is not None:
                self._sending[3] += len(part)
                if self._sending[3] == len(raw):
                    self._sending = None
            return output

    def receive_slot(self, slot, ciphertext):
        with self._receive_lock:
            if self.failed:
                raise ProtocolError("multipart_session_failed")
            try:
                if type(slot) is not int or slot != self.last_receive_slot + 1:
                    raise ProtocolError("multipart_receive_slot")
                raw = self.receiver.open(ciphertext)
                if len(raw) < self.header.size:
                    raise ProtocolError("multipart_header")
                version, kind, ident, total, offset, size, digest = (
                    self.header.unpack_from(raw)
                )
                part = raw[self.header.size :]
                if version != 2 or kind not in (0, 1) or len(part) != size:
                    raise ProtocolError("multipart_format")
                if kind == 0:
                    if (
                        ident != bytes(16)
                        or any((total, offset, size))
                        or digest != bytes(32)
                    ):
                        raise ProtocolError("multipart_dummy")
                else:
                    if not (
                        1 <= total <= self.max_message_bytes
                        and 0 < size <= total
                        and offset + size <= total
                    ):
                        raise ProtocolError("multipart_bounds")
                    if self._receiving is None:
                        if offset != 0:
                            raise ProtocolError("multipart_missing_start")
                        self._receiving = (ident, total, digest, bytearray())
                    old_id, old_total, old_digest, buffer = self._receiving
                    if (ident, total, digest, offset) != (
                        old_id,
                        old_total,
                        old_digest,
                        len(buffer),
                    ):
                        raise ProtocolError("multipart_sequence")
                    buffer.extend(part)
                    if len(buffer) == total:
                        if hashlib.sha256(buffer).digest() != digest:
                            raise ProtocolError("multipart_digest")
                        message = PaddedMailbox.decode_message(bytes(buffer))
                        try:
                            self.incoming.put_nowait(message)
                        except Full as exc:
                            raise ScheduleError("mailbox_inbox_full") from exc
                        self._receiving = None
                self.last_receive_slot = slot
            except Exception:
                self.failed = True
                self._receiving = None
                raise

    def take(self):
        try:
            return self.incoming.get_nowait()
        except Empty:
            return None
