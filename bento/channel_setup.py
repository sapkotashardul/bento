"""Connect fresh, verified workload evidence to the device's transport channel.

This verifies Builder identity before returning a device mailbox. HTTP session
registration, user authentication and authorization must still occur separately
before the workload accepts updates. No fixtures or verification bypass exist
in this module; tests replace dependencies outside the production interface.
"""

import secrets

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from bento.attestation import (
    WorkloadHandshake,
    channel_binding,
    session_keys,
    verify_live,
)


def _public(key):
    return key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )


def _unhex32(value):
    if type(value) is not str or len(value) != 64:
        raise ValueError("channel_public_field")
    raw = bytes.fromhex(value)
    if len(raw) != 32:
        raise ValueError("channel_public_field")
    return raw


class DeviceChannelSetup:
    def __init__(self, profile):
        self.profile = profile
        self._private = X25519PrivateKey.generate()
        self.client_public = _public(self._private)
        self.challenge = secrets.token_bytes(32)
        self.used = False

    def hello(self):
        # No long-lived device credential, user identity, or observation is sent.
        return {
            "challenge": self.challenge.hex(),
            "client_public": self.client_public.hex(),
            "profile_sha256": self.profile.digest,
        }

    def accept(self, reply, policy):
        if self.used:
            raise ValueError("channel_setup_already_used")
        self.used = True
        try:
            if (
                type(reply) is not dict
                or set(reply) != {"server_public", "profile_sha256", "token"}
                or reply["profile_sha256"] != self.profile.digest
                or type(reply["token"]) is not str
                or not 1 <= len(reply["token"]) <= 65536
            ):
                raise ValueError("channel_reply")
            public = _unhex32(reply["server_public"])
            verify_live(
                reply["token"],
                policy,
                challenge=self.challenge,
                client_public=self.client_public,
                server_public=public,
                role="builder",
                profile_digest=self.profile.digest,
            )
            # Never expose a usable mailbox before signature/policy verification.
            keys = session_keys(
                self._private,
                public,
                self.challenge,
                self.client_public,
                public,
                "builder",
                profile_digest=self.profile.digest,
            )
            session = channel_binding(
                self.challenge,
                self.client_public,
                public,
                "builder",
                profile_digest=self.profile.digest,
            )
            client, _ = self.profile.device_mailboxes(
                keys["client_to_server"], keys["server_to_client"], session
            )
            return session, client
        finally:
            self._private = None


class BuilderChannelOffer:
    def __init__(self, hello, profile):
        if (
            type(hello) is not dict
            or set(hello) != {"challenge", "client_public", "profile_sha256"}
            or hello["profile_sha256"] != profile.digest
        ):
            raise ValueError("channel_hello")
        self.profile = profile
        self.handshake = WorkloadHandshake(
            _unhex32(hello["challenge"]),
            _unhex32(hello["client_public"]),
            "builder",
            profile_digest=profile.digest,
        )
        self._mailbox_created = False

    def reply(self, audience):
        # This call only works inside the real workload token service.
        return {
            "server_public": self.handshake.server_public.hex(),
            "profile_sha256": self.profile.digest,
            "token": self.handshake.token(audience),
        }

    def server_mailbox(self):
        if self._mailbox_created:
            raise ValueError("channel_mailbox_already_created")
        self._mailbox_created = True
        keys = self.handshake.keys()
        _, server = self.profile.device_mailboxes(
            keys["client_to_server"], keys["server_to_client"], self.handshake.binding
        )
        return self.handshake.binding, server
