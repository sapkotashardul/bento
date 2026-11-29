from copy import deepcopy
import math

import pytest

jwt = pytest.importorskip("jwt")

from bento.attestation import _verify_with_trusted_key, channel_binding
from bento.channel_setup import BuilderChannelOffer, DeviceChannelSetup
from bento.transport import TransportProfile
from test_attestation import attestation_material


def signed_reply(
    monkeypatch, device, profile, *, invalid_image=False, omit_profile_binding=False
):
    offer = BuilderChannelOffer(device.hello(), profile)
    key, policy, claims = attestation_material(offer.handshake.binding)
    if invalid_image:
        claims["submods"]["container"]["image_digest"] = "sha256:wrong"
    if omit_profile_binding:
        claims["eat_nonce"] = [
            channel_binding(
                device.challenge,
                device.client_public,
                offer.handshake.server_public,
                "builder",
            )
        ]
    token = jwt.encode(claims, key, algorithm="RS256")
    monkeypatch.setattr(offer.handshake, "token", lambda audience: token)

    def verify(token, received_policy, **fields):
        assert received_policy == policy
        return _verify_with_trusted_key(
            token, key.public_key(), policy, channel_binding(**fields)
        )

    monkeypatch.setattr("bento.channel_setup.verify_live", verify)
    return offer, offer.reply(policy.audience), policy


def test_verified_profile_bound_handshake_opens_compatible_multipart_channel(
    monkeypatch,
):
    profile = TransportProfile.load()
    device = DeviceChannelSetup(profile)
    offer, reply, policy = signed_reply(monkeypatch, device, profile)
    session, client = device.accept(reply, policy)
    other_session, server = offer.server_mailbox()
    assert session == other_session and device._private is None
    body = {"text": "authenticated long observation" * 2000}
    client.enqueue("input", body)
    count = math.ceil(len(client.encode_message("input", body)) / client.fragment_bytes)
    for slot in range(count):
        server.receive_slot(slot, client.send_slot(slot))
    assert server.take() == ("input", body)
    with pytest.raises(ValueError, match="already_used"):
        device.accept(reply, policy)
    with pytest.raises(ValueError, match="already_created"):
        offer.server_mailbox()


@pytest.mark.parametrize(
    "invalid_image,omit_profile_binding", [(True, False), (False, True)]
)
def test_failed_attestation_releases_no_usable_channel(
    monkeypatch, invalid_image, omit_profile_binding
):
    profile = TransportProfile.load()
    device = DeviceChannelSetup(profile)
    _, reply, policy = signed_reply(
        monkeypatch,
        device,
        profile,
        invalid_image=invalid_image,
        omit_profile_binding=omit_profile_binding,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("derived keys before successful verification")

    monkeypatch.setattr("bento.channel_setup.session_keys", forbidden)
    with pytest.raises(ValueError):
        device.accept(reply, policy)
    assert device.used and device._private is None


def test_hello_and_reply_reject_profile_substitution(monkeypatch):
    profile = TransportProfile.load()
    device = DeviceChannelSetup(profile)
    bad = deepcopy(device.hello())
    bad["profile_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        BuilderChannelOffer(bad, profile)
    _, reply, policy = signed_reply(monkeypatch, device, profile)
    reply["profile_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        device.accept(reply, policy)
