"""Authenticated fixed-size framing and HMAC capability grants."""

from __future__ import annotations

import base64
import hmac
import json
import secrets
import struct
import threading
import time

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


class ProtocolError(Exception):
    """Raised on malformed, replayed, or unauthorized protocol messages."""


class FrameCodec:
    """Seals and opens fixed-size AES-GCM frames with monotonic sequence numbers.

    Use separate keys per direction and fresh keys/counters for each session.
    """

    header = struct.Struct(">BQ")  # (version, sequence_number)
    content = struct.Struct(">BI")  # (is_dummy, payload_length)

    def __init__(self, key: bytes, context: bytes, frame_bytes: int = 4096):
        self.aead = AESGCM(key)
        self.context = context
        self.frame_bytes = frame_bytes
        self.max_payload = frame_bytes - self.header.size - 12 - 16 - self.content.size
        if self.max_payload < 1:
            raise ValueError("frame_size")
        self.sent = 0
        self.received = -1
        self.lock = threading.Lock()

    def seal(self, payload: bytes = b"", dummy: bool = False) -> bytes:
        if (
            type(payload) is not bytes
            or len(payload) > self.max_payload
            or (dummy and payload)
        ):
            raise ProtocolError("payload_size")
        with self.lock:
            hdr = self.header.pack(1, self.sent)
            self.sent += 1
            nonce = secrets.token_bytes(12)
            plain = self.content.pack(int(dummy), len(payload)) + payload.ljust(
                self.max_payload, b"\0"
            )
            return hdr + nonce + self.aead.encrypt(nonce, plain, self.context + hdr)

    def open(self, frame: bytes) -> bytes | None:
        if len(frame) != self.frame_bytes:
            raise ProtocolError("frame_size")
        with self.lock:
            hdr = frame[: self.header.size]
            version, sequence = self.header.unpack(hdr)
            if version != 1 or sequence <= self.received:
                raise ProtocolError("frame_sequence")
            nonce = frame[self.header.size : self.header.size + 12]
            ciphertext = frame[self.header.size + 12 :]
            try:
                plain = self.aead.decrypt(nonce, ciphertext, self.context + hdr)
            except InvalidTag as exc:
                raise ProtocolError("frame_authentication") from exc
            dummy, size = self.content.unpack_from(plain)
            if dummy not in (0, 1) or size > self.max_payload or (dummy and size):
                raise ProtocolError("frame_format")
            self.received = sequence
            return (
                None if dummy else plain[self.content.size : self.content.size + size]
            )


def _b64_encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode().rstrip("=")


def _b64_decode(value: str) -> bytes:
    padding = "=" * ((-len(value)) % 4)
    return base64.urlsafe_b64decode(value + padding)


class GrantAuthority:
    """Issues and verifies HMAC-SHA256 capability grants bound to (user, app, view)."""

    def __init__(self, key: bytes | None = None, clock=time.time):
        self.key = key or secrets.token_bytes(32)
        self.clock = clock
        self.revoked: set[str] = set()

    def issue(self, user: str, app: str, view: str, ttl: int = 3600) -> str:
        if (
            not all(type(x) is str and x for x in (user, app, view))
            or not 0 < ttl <= 86400
        ):
            raise ValueError("grant_fields")
        claim = {
            "v": 1,
            "user": user,
            "app": app,
            "view": view,
            "operation": "rank",
            "expires": int(self.clock()) + ttl,
            "grant_id": secrets.token_hex(16),
        }
        body = json.dumps(claim, sort_keys=True, separators=(",", ":")).encode()
        tag = hmac.digest(self.key, body, "sha256")
        return f"{_b64_encode(body)}.{_b64_encode(tag)}"

    def verify(
        self,
        token: str,
        *,
        app: str,
        user: str | None = None,
        view: str | None = None,
    ) -> dict:
        try:
            if type(token) is not str or len(token) > 4096:
                raise ValueError()
            raw, tag = map(_b64_decode, token.split("."))
            expected = hmac.digest(self.key, raw, "sha256")
            if not hmac.compare_digest(tag, expected):
                raise ValueError()
            claim = json.loads(raw)
            if (
                claim["v"] != 1
                or claim["operation"] != "rank"
                or claim["expires"] <= self.clock()
                or claim["app"] != app
                or claim["grant_id"] in self.revoked
                or (user is not None and claim["user"] != user)
                or (view is not None and claim["view"] != view)
            ):
                raise ValueError()
            return claim
        except (ValueError, KeyError, TypeError) as exc:
            raise ProtocolError("unauthorized") from exc


class MessageFrames:
    """Fixed frame-count messages; session key establishment is external."""

    def __init__(self, codec: FrameCodec, *, frames):
        if type(frames) is not int or frames < 1:
            raise ValueError("message_frames")
        self.codec, self.frames = codec, frames
        self.lock = threading.Lock()

    @property
    def payload_capacity(self):
        return self.frames * self.codec.max_payload - 8

    @property
    def ciphertext_bytes(self):
        return self.frames * self.codec.frame_bytes

    def seal(self, payload: bytes):
        capacity = self.frames * self.codec.max_payload
        if type(payload) is not bytes or len(payload) > self.payload_capacity:
            raise ProtocolError("message_capacity")
        value = (struct.pack(">Q", len(payload)) + payload).ljust(capacity, b"\0")
        with self.lock:
            return b"".join(
                self.codec.seal(value[i : i + self.codec.max_payload])
                for i in range(0, capacity, self.codec.max_payload)
            )

    def open(self, value: bytes):
        if len(value) != self.ciphertext_bytes:
            raise ProtocolError("message_frame_count")
        with self.lock:
            parts = [
                self.codec.open(value[i : i + self.codec.frame_bytes])
                for i in range(0, len(value), self.codec.frame_bytes)
            ]
            if any(p is None for p in parts):
                raise ProtocolError("message_dummy")
            plain = b"".join(parts)
            size = struct.unpack_from(">Q", plain)[0]
            if size > len(plain) - 8:
                raise ProtocolError("message_length")
            return plain[8 : 8 + size]
