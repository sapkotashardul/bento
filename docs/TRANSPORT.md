# Fixed channel capacities and local paced uploads

`config/transport-v1.json` is the explicit, versioned session profile. Its semantic SHA-256, channel role and session ID are bound into authenticated encryption context. Separate upload and acknowledgement keys are required. Production attestation must approve this profile together with software identity before releasing keys; that bootstrap remains pending.

| Channel | Frames of 4,096 bytes | Fixed ciphertext bytes | Usable message bytes |
| --- | ---: | ---: | ---: |
| Device → Builder upload | 4 | 16,384 | 16,208 |
| Builder → device acknowledgement | 1 | 4,096 | 4,046 |
| Builder → Ranker view | 17 | 69,632 | 68,910 |

These are encrypted application-body sizes, not TCP packets or complete HTTP/TLS wire sizes. Each frame reserves 42 bytes for metadata, nonce and authentication; each message reserves a further eight-byte length. `MessageFrames` requires an explicit frame count. Service setup uses `TransportProfile` rather than an implicit 80 KiB default. Lower-level tests may supply other fixed sizes.

## Basis for the sizes

The audit used all ten frozen development users and their 25 chronological batches (up to eight reviews / 4,096 tokens). It serialized the exact upload envelope, including `observations`, `as_of`, and an 80-character message ID. Median/p95/maximum envelope sizes were 3,364 / 5,768 / 11,173 bytes. Four frames leave at least 5,035 bytes of headroom on this sample. Two frames would not fit all ten users. Three would fit the observed maximum, but four retain additional headroom. This is a development-based choice, not a bound on future observations.

The largest acknowledgement envelope is 136 bytes. Replies contain a correlation ID and `committed` or `rejected`; no observations, model output or exception text.

The current 16-block view allocation admits 65,080 JSON bytes after inner encryption overhead and the record-length field. Seventeen network frames admit 68,910 bytes; sixteen admit only 64,856. Builder checks this capacity relationship at startup. This uses the view allocation, not a generated-text sample.

ORAM block size, bucket size, stash limit and record allocations have not changed. Real model outputs are still needed to tune those allocations. The experiment runner now records master-memory serialized size alongside view sizes, tagged with fixture/live mode; fixture sizes are not realistic capacity evidence.

Reproduce the development audit without model calls:

```sh
python -m bento.eval.audit_transport \
  --inputs data/hh-depth10-v1/amazon_model_inputs.json \
  --tokenizer data/tokenizers/qwen3-vl-30b \
  --out results/transport-v1/development-capacity.json
```

The output path must be new. Reports retain input/tokenizer/profile hashes, byte distributions, overflow counts and headroom; no raw review text or evaluation labels. Held-out users are excluded from parameter selection by this command.

## Upload flow

1. An authenticated bootstrap establishes a user-bound session and independent directional keys. Local tests substitute temporary keys; they do not perform attestation.
2. The device checks the serialized envelope against the upload capacity and queues it. Oversize messages fail before transmission. The transport neither truncates nor adds frames automatically.
3. `PacedUploadClient` sends a real or dummy message at each configured slot for a predetermined number of slots. It continues after useful work finishes. There are no automatic retries, skipped slots or catch-up bursts.
4. `/exchange/{slot}` authenticates the device, caps the incoming ciphertext size, decrypts/enqueues the message, and returns a fixed-size queued acknowledgement or dummy. It does not invoke the model or wait for a view update. The session supplies identity; an uploaded `user` field is rejected. With this route enabled, legacy `/ingest` is absent.
5. A shared background worker validates the review-batch body and invokes Builder. It processes one message per active session per pass. IDs cannot be reused within a session, and remembered IDs are capped. A full reply queue closes its affected session. This prototype uses a serial worker; it does not establish production inference throughput.
6. Builder uses the separately clocked `ScheduledViewStore` in the integrated smoke test. Idle slots still execute dummy ORAM accesses. A committed update queues an acknowledgement for a subsequent device exchange.
7. Ranker fetches the authorized view in a fixed 17-frame response and returns candidate IDs. View fetches and ranking requests remain request-driven, not cover-traffic scheduled.

Use fresh keys/context after failure or reconnect; there is no resumption protocol. Missing, replayed or malformed authenticated messages fail the session. Timeouts/deadlines, queue overflow and session start/stop are observable failure/lifecycle events. The service factory does not automatically create a storage clock: deployment must explicitly supply the scheduled store, as the integrated test does.

## Verification and scope

```sh
python -m bento.eval.service_smoke \
  --out results/transport-v1/local-padded-service-smoke.json
```

This runs separate Builder and Ranker processes on loopback with scripted models and terminates both afterward. The device sends 20 exchanges spaced 0.5 seconds apart, including dummies after its one update completes. Every successful exchange sends 16 KiB and receives 4 KiB. Builder has an independently running 0.5-second alternating storage clock. The test then verifies authorized view retrieval and an ID-only ranking. These cadences are local test settings.

Tests cover exact boundaries, Unicode byte overflow, profile/session authentication mismatch, startup rejection of undersized view transfers, replay/deduplication, wrong-user injection, replies while inference is blocked, per-user queue failure isolation, and no catch-up after deadline failure.

The mechanisms exercised are fixed successful-message body sizes, intended client release times, storage access budgets and authorization checks. Server reply timing is not padded to a fixed offset. HTTP/TLS behavior, network delays, CPU/GPU activity, IP/session identity and inference from rankings remain outside these tests. This is not a proof of resistance to website fingerprinting or an attested deployment. Approval is still required before cloud provisioning or paid inference.
