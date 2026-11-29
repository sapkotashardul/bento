# Fixed slots and lossless multipart uploads

`config/transport-v2.json` is the current session profile; v1 remains for reproducing earlier runs. The profile digest, direction and session ID are authenticated. Separate upload and acknowledgement keys are required. [CHANNEL_SETUP.md](CHANNEL_SETUP.md) describes attestation-to-channel preparation; authenticated HTTP registration and real hardware verification remain pending.

| Channel | Frames of 4,096 bytes | Ciphertext bytes per slot | Content bytes per slot |
| --- | ---: | ---: | ---: |
| Device → Builder upload | 4 | 16,384 | 16,146 |
| Builder → device acknowledgement | 1 | 4,096 | 3,984 |
| Builder → Ranker view | 17 | 69,632 | 68,910 |

These are encrypted application bodies, not TCP packets or complete HTTP/TLS sizes. Each frame reserves 42 bytes for metadata, nonce and authentication; each framed message reserves an eight-byte length. Device traffic adds a 62-byte encrypted multipart header: transfer ID, total length, offset, part length and whole-message hash. View responses retain their direct fixed-size channel.

## Capacity evidence and limits

The audit inspected all ten development users and 25 chronological batches (up to eight reviews / 4,096 tokens), serializing the exact envelope with `observations`, `as_of`, and the maximum 80-character message ID. Median/p95/maximum sizes were 3,364 / 5,768 / 11,173 bytes. All 25 fit one v2 slot, with at least 4,973 bytes remaining. **No batches were discarded or truncated.** Four frames allow normal development batches to finish in one slot; larger messages use additional scheduled slots.

The profile permits at most **1 MiB per reassembled envelope**. This resource ceiling is independent of the 16 KiB slot size. Above that ceiling, enqueue raises an explicit error; the audit still counts the batch. Bounded queues also apply explicit backpressure. The model's context window, 40-observation upload schema and private-store allocations are separate limits. Transport chunking neither removes those limits nor changes an observation into separate semantic facts.

The largest acknowledgement envelope is 136 bytes. It carries a correlation ID and `committed` or `rejected`, without raw observations, model output or exception text. The existing 16-block view permits 65,080 JSON bytes, within the view channel's 68,910-byte capacity; Builder checks this at startup. ORAM block/bucket/stash settings and record allocations have not changed. Real model outputs remain necessary to tune them.

```sh
python -m bento.eval.audit_transport \
  --inputs data/hh-depth10-v1/amazon_model_inputs.json \
  --tokenizer data/tokenizers/qwen3-vl-30b \
  --out results/transport-v2/development-capacity.json
```

The output path must be new. Reports retain hashes, byte distributions, required slot counts and resource-overflow counts, without raw text or labels. Held-out users are excluded from parameter selection. Slot counts are controller-side accounting, not instructions for choosing a private-message-dependent session duration.

## Upload flow

1. Provision a user-bound session with independent directional keys. Local process tests use temporary fixture keys; they do not demonstrate attestation.
2. `PacedUploadClient.enqueue()` retains the complete serialized source. The mailbox splits bytes across fixed-size uploads; UTF-8 decoding happens only after exact reassembly, preserving observation boundaries and content.
3. The client sends a real or dummy slot on a fixed clock for a predetermined number of slots. It continues after useful work finishes, without automatic retries, skipped slots or catch-up bursts.
4. `/exchange/{slot}` authenticates the device, checks ciphertext size, decrypts/reassembles chunks, and returns an acknowledgement or dummy. Only complete messages with consistent ID, length, offsets and hash reach the inbox. Missing/inconsistent parts never reach the model. Session identity controls the user; uploaded identity fields are rejected. Legacy `/ingest` is absent in this mode.
5. A shared worker validates the batch, runs Builder and queues an acknowledgement. It refreshes views per accepted upload. The offline evaluation instead refreshes once after the full history; reconcile this before applying its call-count estimate to a remote run.
6. Builder uses the independent `ScheduledViewStore` clock in the integration test. Idle storage slots still perform dummy ORAM accesses. Ranker fetches the authorized fixed-size view and returns IDs; ranking/view requests remain request-driven.

`collect_acknowledgements()` removes a retained source only after `committed`. `pending_uploads()` returns incomplete, disconnected or rejected inputs for explicit recovery. The outbox is **in memory**: keep the durable original on the controller, as the benchmark does in its frozen input file. Crash persistence and cross-session exactly-once commits are not implemented. Fresh keys/context and explicit full-message retry are required after disconnect; partial-message resumption is not supported. A session ending with pending work does not count as a committed upload.

Choose session duration independently of private message completion. Ending a session or extending it only to finish a large message can reveal size/activity. Queue overflow, missed deadlines and session lifecycle are observable events. The service factory does not start a storage clock automatically; deployment must supply the scheduled store.

## Local verification and remaining scope

```sh
python -m bento.eval.service_smoke \
  --out results/transport-v2/local-multipart-service-smoke.json
```

This runs separate Builder and Ranker processes on loopback with scripted models and terminates both afterward. A **54,400-byte** fictional observation spans four upload slots. The client sends 20 exchanges at 0.5-second intervals, including dummies, with 16 KiB uploads and 4 KiB replies. Builder runs an independent 0.5-second storage clock. The test verifies commit acknowledgement, authorized view retrieval and ID-only ranking. Those cadences are local test settings.

Tests also cover lossless Unicode transfer, no partial delivery, invalid authenticated fragments, disconnect recovery from retained source, retained rejected inputs, replay, identity binding, asynchronous replies, queue isolation, and no catch-up bursts. Signed fixture tests check attestation/profile binding before channel creation; they do not validate real hardware.

Server reply timing is not padded to a fixed offset. HTTP/TLS behavior, network delays, CPU/GPU activity, IP/session identity and inference from rankings remain outside these tests. This is not a proof against website fingerprinting or an attested cloud deployment. Explicit approval remains required before cloud provisioning or paid inference.
