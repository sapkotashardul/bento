"""Explicit channel capacities, fixed for a session before observing its traffic."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

from bento.batching import wire_json
from bento.protocol import FrameCodec, MessageFrames
from bento.scheduling import PaddedMailbox
from bento.multipart import ChunkedMailbox


DEFAULT_PROFILE = Path(__file__).resolve().parents[1] / "config/transport-v2.json"


@dataclass(frozen=True)
class TransportProfile:
    version: int
    frame_bytes: int
    upload_frames: int
    ack_frames: int
    view_frames: int
    max_message_bytes: int | None = None

    def __post_init__(self):
        if any(
            type(v) is not int
            for k, v in asdict(self).items()
            if k != "max_message_bytes" or v is not None
        ):
            raise ValueError("transport_integer_parameters")
        if self.version not in (1, 2) or not 64 <= self.frame_bytes <= 65536:
            raise ValueError("transport_version_or_frame_size")
        if any(
            not 1 <= getattr(self, f"{role}_frames") <= 256
            for role in ("upload", "ack", "view")
        ):
            raise ValueError("transport_frame_count")
        if (self.version == 1 and self.max_message_bytes is not None) or (
            self.version == 2
            and (
                self.max_message_bytes is None
                or not 1 <= self.max_message_bytes <= 16 * 1024**2
            )
        ):
            raise ValueError("transport_reassembly_limit")

    @classmethod
    def load(cls, path=DEFAULT_PROFILE):
        value = json.loads(Path(path).read_text())
        expected = set(cls.__dataclass_fields__)
        if type(value) is dict and value.get("version") == 1:
            expected.remove("max_message_bytes")
        if type(value) is not dict or set(value) != expected:
            raise ValueError("transport_profile_fields")
        return cls(**value)

    @property
    def digest(self):
        return hashlib.sha256(
            wire_json({k: v for k, v in asdict(self).items() if v is not None}).encode()
        ).hexdigest()

    def channel(self, role, key, session_id):
        if role not in {"upload", "ack", "view"}:
            raise ValueError("transport_role")
        if type(key) is not bytes or len(key) != 32:
            raise ValueError("transport_key")
        if type(session_id) is not str or not 1 <= len(session_id) <= 128:
            raise ValueError("transport_session")
        # Attestation/session establishment must bind these same public settings.
        # This context prevents cross-role/session/profile ciphertext substitution.
        context = wire_json(
            ["bento-channel-v1", self.digest, role, session_id]
        ).encode()
        return MessageFrames(
            FrameCodec(key, context, self.frame_bytes),
            frames=getattr(self, f"{role}_frames"),
        )

    def capacity(self, role):
        channel = self.channel(role, b"\0" * 32, "capacity-calculation-only")
        return {
            "frames": channel.frames,
            "ciphertext_bytes": channel.ciphertext_bytes,
            "payload_bytes": channel.payload_capacity,
        }

    def device_mailboxes(self, upload_key, ack_key, session_id):
        if upload_key == ack_key:
            raise ValueError("independent_direction_keys_required")
        mailbox = ChunkedMailbox if self.version == 2 else PaddedMailbox
        kwargs = (
            {"max_message_bytes": self.max_message_bytes} if self.version == 2 else {}
        )
        return (
            mailbox(
                self.channel("upload", upload_key, session_id),
                self.channel("ack", ack_key, session_id),
                **kwargs,
            ),
            mailbox(
                self.channel("ack", ack_key, session_id),
                self.channel("upload", upload_key, session_id),
                **kwargs,
            ),
        )
