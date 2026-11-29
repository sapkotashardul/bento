from copy import deepcopy
import secrets
import time

import pytest

jwt = pytest.importorskip("jwt")
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives import serialization
from bento.attestation import (
    AttestationPolicy,
    ISSUER,
    _verify_with_trusted_key,
    channel_binding,
    session_keys,
)


def attestation_material(binding="a" * 64):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = int(time.time())
    policy = AttestationPolicy(
        "test-audience",
        "test-project",
        "service",
        "sha256:approved",
        "builder",
        "zone",
        ("driver",),
        ("vbios",),
    )
    claims = {
        "iss": ISSUER,
        "aud": policy.audience,
        "sub": "instance",
        "iat": now,
        "nbf": now,
        "exp": now + 300,
        "eat_nonce": [binding],
        "hwmodel": "GCP_INTEL_TDX",
        "swname": "CONFIDENTIAL_SPACE",
        "dbgstat": "disabled-since-boot",
        "secboot": True,
        "google_service_accounts": ["service"],
        "tdx": {
            "gcp_attester_tcb_status": "UpToDate",
            "gcp_attester_tcb_date": "2025-05-14T00:00:00Z",
            "tcb_evaluation_data_number": 19,
        },
        "submods": {
            "gce": {
                "project_id": "test-project",
                "instance_name": "builder",
                "zone": "zone",
            },
            "container": {"image_digest": "sha256:approved", "restart_policy": "Never"},
            "confidential_space": {
                "support_attributes": ["USABLE"],
                "monitoring_enabled": {"memory": False},
            },
            "nvidia_gpu": {
                "cc_mode": "ON",
                "cc_feature": "SPT",
                "gpus": [
                    {
                        "hwmodel": "GCP_NVIDIA_H100",
                        "driver_version": "driver",
                        "vbios_version": "vbios",
                        "ueid": "device",
                        "l4_serial_number": "serial",
                    }
                ],
            },
        },
    }

    return key, policy, claims


def test_signed_attestation_rejects_wrong_channel_image_and_gpu_mode():
    key, policy, claims = attestation_material()
    binding = "a" * 64
    now = int(time.time())

    def verify(value, nonce=binding):
        return _verify_with_trusted_key(
            jwt.encode(value, key, algorithm="RS256"), key.public_key(), policy, nonce
        )

    assert verify(claims)["sub"] == "instance"
    with pytest.raises(ValueError):
        verify(claims, "b" * 64)
    for mode in ("OFF", "DEVTOOLS"):
        altered = deepcopy(claims)
        altered["submods"]["nvidia_gpu"]["cc_mode"] = mode
        with pytest.raises(ValueError):
            verify(altered)
    altered = deepcopy(claims)
    altered["submods"]["container"]["image_digest"] = "sha256:unapproved"
    with pytest.raises(ValueError):
        verify(altered)
    altered = deepcopy(claims)
    altered["exp"] = now - 1
    with pytest.raises(jwt.ExpiredSignatureError):
        verify(altered)
    with pytest.raises(jwt.InvalidSignatureError):
        wrong = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        _verify_with_trusted_key(
            jwt.encode(claims, wrong, algorithm="RS256"),
            key.public_key(),
            policy,
            binding,
        )


def test_tdx_live_object_and_documented_array_require_every_status_up_to_date():
    key, policy, claims = attestation_material()

    def verify(tdx):
        value = deepcopy(claims)
        value["tdx"] = tdx
        return _verify_with_trusted_key(
            jwt.encode(value, key, algorithm="RS256"),
            key.public_key(),
            policy,
            "a" * 64,
        )

    good = claims["tdx"]
    for tdx in (good, [good], [good, good]):
        assert verify(tdx)["tdx"] == tdx
    for tdx in (
        None,
        {},
        [],
        "UpToDate",
        ["UpToDate"],
        True,
        {"gcp_attester_tcb_status": "OutOfDate"},
        {"gcp_attester_tcb_status": "Revoked"},
        [good, {"gcp_attester_tcb_status": "OutOfDate"}],
        [good, {}],
        [good, None],
    ):
        with pytest.raises(ValueError, match="attestation_tdx_tcb"):
            verify(tdx)


def test_channel_keys_agree_separate_directions_and_bind_role():
    client, server = X25519PrivateKey.generate(), X25519PrivateKey.generate()
    raw = lambda k: k.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    cp, sp, challenge = raw(client), raw(server), secrets.token_bytes(32)
    a = session_keys(client, sp, challenge, cp, sp, "builder")
    b = session_keys(server, cp, challenge, cp, sp, "builder")
    assert a == b and a["client_to_server"] != a["server_to_client"]
    assert channel_binding(challenge, cp, sp, "builder") != channel_binding(
        challenge, cp, sp, "ranker"
    )


def test_bounded_clock_skew_does_not_relax_expiration_or_freshness():
    key, policy, claims = attestation_material()
    def verify(value):
        return _verify_with_trusted_key(jwt.encode(value, key, algorithm="RS256"),
                                       key.public_key(), policy, "a" * 64)
    now = int(time.time())
    near = {**claims, "iat": now + 15, "nbf": now + 15}
    assert verify(near)["iat"] == now + 15
    for field in ("iat", "nbf"):
        with pytest.raises(jwt.ImmatureSignatureError):
            verify({**claims, field: now + 60})
    with pytest.raises(jwt.ExpiredSignatureError):
        verify({**near, "exp": now - 1})
    with pytest.raises(ValueError, match="attestation_stale"):
        verify({**claims, "iat": now - 301, "nbf": now - 301})
