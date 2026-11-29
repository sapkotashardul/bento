"""Confidential Space OIDC verification and key-bound handshake primitives.

Hardware integration and deployment remain separate from these local tests.
Only Google-signed tokens are accepted by verify_live; no debug or fixture switch.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

ISSUER = "https://confidentialcomputing.googleapis.com"
JWKS = "https://www.googleapis.com/service_accounts/v1/metadata/jwk/signer@confidentialspace-sign.iam.gserviceaccount.com"


@dataclass(frozen=True)
class AttestationPolicy:
    audience: str
    project: str
    service_account: str
    image_digest: str
    instance_name: str
    zone: str
    driver_versions: tuple[str, ...]
    vbios_versions: tuple[str, ...]
    max_age_seconds: int = 300


def channel_binding(
    challenge, client_public, server_public, role, *, profile_digest=None
):
    if any(
        type(x) is not bytes or len(x) != 32
        for x in (challenge, client_public, server_public)
    ) or role not in {"builder", "ranker"}:
        raise ValueError("attestation_binding_fields")
    if profile_digest is not None and (
        type(profile_digest) is not str
        or len(profile_digest) != 64
        or any(c not in "0123456789abcdef" for c in profile_digest)
    ):
        raise ValueError("attestation_profile_digest")
    return hashlib.sha256(
        b"bento-channel-v1\0"
        + role.encode()
        + b"\0"
        + challenge
        + client_public
        + server_public
        + (
            b"\0profile\0" + bytes.fromhex(profile_digest)
            if profile_digest is not None
            else b""
        )
    ).hexdigest()


def session_keys(
    private_key,
    peer_public,
    challenge,
    client_public,
    server_public,
    role,
    *,
    profile_digest=None,
):
    binding = channel_binding(
        challenge, client_public, server_public, role, profile_digest=profile_digest
    )
    own = private_key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    if (
        own not in {client_public, server_public}
        or peer_public not in {client_public, server_public}
        or own == peer_public
    ):
        raise ValueError("handshake_key_identity")
    secret = private_key.exchange(X25519PublicKey.from_public_bytes(peer_public))
    keys = HKDF(
        algorithm=hashes.SHA256(), length=64, salt=challenge, info=binding.encode()
    ).derive(secret)
    return {"client_to_server": keys[:32], "server_to_client": keys[32:]}


def _verify_with_trusted_key(token, trusted_key, policy, expected_binding):
    import jwt

    claims = jwt.decode(
        token,
        trusted_key,
        algorithms=["RS256"],
        audience=policy.audience,
        issuer=ISSUER,
        leeway=30,  # Bound small issuer/verifier clock differences; expiry stays strict below.
        options={"require": ["exp", "iat", "nbf", "iss", "aud", "sub", "eat_nonce"]},
    )
    if type(claims["exp"]) is not int or claims["exp"] <= time.time():
        raise jwt.ExpiredSignatureError("Signature has expired")
    if (
        type(claims["iat"]) is not int
        or time.time() - claims["iat"] > policy.max_age_seconds
    ):
        raise ValueError("attestation_stale")
    nonces = claims["eat_nonce"]
    if nonces not in (expected_binding, [expected_binding]):
        raise ValueError("attestation_channel_binding")
    if (
        claims.get("hwmodel") != "GCP_INTEL_TDX"
        or claims.get("swname") != "CONFIDENTIAL_SPACE"
        or claims.get("dbgstat") != "disabled-since-boot"
        or claims.get("secboot") is not True
        or set(claims.get("google_service_accounts", [])) != {policy.service_account}
    ):
        raise ValueError("attestation_platform")
    submods = claims.get("submods", {})
    gce = submods.get("gce", {})
    if (gce.get("project_id"), gce.get("instance_name"), gce.get("zone")) != (
        policy.project,
        policy.instance_name,
        policy.zone,
    ):
        raise ValueError("attestation_instance")
    container = submods.get("container", {})
    if (
        container.get("image_digest") != policy.image_digest
        or container.get("cmd_override") not in (None, [])
        or container.get("env_override") not in (None, {})
        or container.get("restart_policy") != "Never"
    ):
        raise ValueError("attestation_workload")
    space = submods.get("confidential_space", {})
    if (
        "USABLE" not in space.get("support_attributes", [])
        or space.get("monitoring_enabled", {}).get("memory") is not False
    ):
        raise ValueError("attestation_runtime")
    gpu = submods.get("nvidia_gpu", {})
    devices = gpu.get("gpus", [])
    if (
        gpu.get("cc_mode") != "ON"
        or gpu.get("cc_feature") != "SPT"
        or len(devices) != 1
    ):
        raise ValueError("attestation_gpu_mode")
    device = devices[0]
    if (
        device.get("hwmodel") != "GCP_NVIDIA_H100"
        or not device.get("ueid")
        or not device.get("l4_serial_number")
        or device.get("driver_version") not in policy.driver_versions
        or device.get("vbios_version") not in policy.vbios_versions
    ):
        raise ValueError("attestation_gpu_identity")
    # Google currently emits a single object; its token-claims reference also
    # documents an array. Accept either shape, requiring every component to
    # report the same approved status. Malformed/empty evidence fails closed.
    tdx = claims.get("tdx")
    components = [tdx] if type(tdx) is dict else tdx
    if (
        type(components) is not list
        or not components
        or any(
            type(component) is not dict
            or component.get("gcp_attester_tcb_status") != "UpToDate"
            for component in components
        )
    ):
        raise ValueError("attestation_tdx_tcb")
    return claims


def verify_live(
    token, policy, *, challenge, client_public, server_public, role, profile_digest=None
):
    import jwt

    if not policy.driver_versions or not policy.vbios_versions:
        raise ValueError("attestation_gpu_policy_unpinned")
    key = jwt.PyJWKClient(JWKS, timeout=20).get_signing_key_from_jwt(token).key
    return _verify_with_trusted_key(
        token,
        key,
        policy,
        channel_binding(
            challenge, client_public, server_public, role, profile_digest=profile_digest
        ),
    )


def request_workload_token(audience, binding):
    """Call inside an approved workload; binding must use its own ephemeral key."""
    import httpx

    with httpx.Client(
        transport=httpx.HTTPTransport(uds="/run/container_launcher/teeserver.sock"),
        timeout=60,
    ) as client:
        response = client.post(
            "http://localhost/v1/token",
            json={"audience": audience, "nonces": [binding], "token_type": "OIDC"},
        )
        response.raise_for_status()
        return response.text.strip()


class WorkloadHandshake:
    """One handshake inside the approved workload; never attest caller-supplied keys as ours.

    The client must verify the returned token before using the derived channel.
    This primitive still needs integration with session lifecycle and HTTP transport.
    """

    def __init__(self, challenge, client_public, role, *, profile_digest=None):
        self._private = X25519PrivateKey.generate()
        self.server_public = self._private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        self.challenge, self.client_public, self.role = challenge, client_public, role
        self.profile_digest = profile_digest
        self.binding = channel_binding(
            challenge,
            client_public,
            self.server_public,
            role,
            profile_digest=profile_digest,
        )

    def token(self, audience):
        return request_workload_token(audience, self.binding)

    def keys(self):
        return session_keys(
            self._private,
            self.client_public,
            self.challenge,
            self.client_public,
            self.server_public,
            self.role,
            profile_digest=self.profile_digest,
        )
