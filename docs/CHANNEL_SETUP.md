# Attestation-to-channel preparation

`bento/channel_setup.py` connects the existing live attestation verifier to transport mailbox creation. It makes no cloud calls at import time and launches no services. This is a locally tested preparation component; production HTTP registration, device authentication, Builder–Ranker mutual authentication, model/image packaging and hardware verification remain pending.

## Device to Builder sequence

1. The device creates `DeviceChannelSetup(profile)`, generating a fresh X25519 key pair and 32-byte challenge. Its `hello()` contains only the challenge, public key and expected transport-profile digest. It contains no user data or long-lived device credential.
2. The workload constructs `BuilderChannelOffer(hello, its_approved_profile)`. A mismatched profile fails immediately. The workload generates its own ephemeral key and hashes the challenge, both public keys, Builder role and profile digest into the attestation nonce.
3. Inside Confidential Space, `offer.reply(audience)` asks the workload token service for a token bound to that nonce. The response contains the server public key, profile digest and token. This path has no fixture switch.
4. `device.accept(reply, pinned_policy)` calls the existing Google-signature/platform/workload/GPU verifier before deriving channel keys or returning a mailbox. Invalid evidence consumes the handshake and clears the ephemeral private key; retries require a fresh setup.
5. Both parties derive separate upload and acknowledgement keys with the same transcript. `offer.server_mailbox()` and the verified device mailbox share a session ID derived from that transcript. Multipart offsets/lengths and upload contents are then encrypted under the resulting channel.
6. A separate authenticated registration step must bind the workload mailbox to the authorized user before installing an `UploadSession`. Attesting the server does not authenticate the device. That registration endpoint is not implemented, and a caller-supplied user ID is not sufficient authorization.

The protocol binds the transport profile as well as the ephemeral keys; a valid token for an older transcript without this profile binding is rejected. Fresh instances and keys are required after failure or reconnect. Each side creates at most one mailbox for a handshake, avoiding counter resets under the same channel keys.

## Local evidence and limits

Tests use signed fixture tokens and replace the network verifier dependency only in test code. They check successful multipart transfer after verification, rejection of an unapproved image, rejection of missing/substituted profile bindings, failure before key derivation, and single-use setup. Existing signed-claim tests also reject wrong GPU modes, expired tokens and invalid signatures. These tests are not a successful hardware attestation.

Before a cloud pilot, freeze approved images, model revisions, transport profile, service identities and CPU/GPU policy values. Integrate authenticated session registration, bounded lifetimes and cleanup, and preserve the offline evaluation's batching/refresh semantics when connecting it to the services. Review the concrete commands and updated costs before enabling APIs, provisioning resources or running paid inference.
