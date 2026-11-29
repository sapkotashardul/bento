# Measuring Bento's overheads

The cloud controller writes `report.json`, `overheads.json`, and `OVERHEADS.md`,
including when startup or a case fails. Metrics are returned only over the
attested controller channel; they must not be sent to application clients or
host logs. Timings, counts, and record lengths can themselves be sensitive.
No plaintext observations, view contents, prompts, keys, or attestation tokens
are included in the metrics endpoint.

## What is measured

- **Startup:** controller attestation, configure-to-ready delay, model download
  and hash verification, model-process startup, public warmup, and service/store
  initialization. Concurrent service startup times are not additive.
- **Updates:** each chronological batch, total memory construction, view refresh,
  and model requests by stage (proposal, revision, direct preferences, enum
  cascade, NL cascade, audit). Attempts and unsuccessful attempts are retained.
- **Serving:** candidate feature extraction once per case; retrieval and ranking
  separately for each condition. Ranking excludes the subsequent attacker call.
  Shared feature extraction is a separate cost, not charged four times.
- **Model work:** request duration, submitted input-token count, reported output
  tokens, and usage coverage. Failed/truncated outputs retain usage when the
  server supplies it. Missing token counts are not evidence of zero token cost.
  `attacker` is evaluation-only. Workload totals include warmup; per-case totals
  exclude it. HTTP request time is not GPU kernel execution time.
- **Storage:** shared tree allocation counted once; case I/O/access deltas;
  empty scheduled slots and their disk I/O; view-block accesses versus extra
  padding accesses in successful requests; serialized versus reserved view
  bytes. Cumulative written bytes include repeated revisions, not only final
  contents. Metrics reset on restore. Failed partial operations remain in total
  ORAM I/O even if they cannot be assigned to a successful view operation.
  I/O bytes count store read/write operations, not physical SSD transfers; the
  operating system may buffer or cache them.
- **Communication:** handshake, control, and research HTTP body bytes, counted
  at each outbound client once. Includes encrypted envelopes and responses;
  excludes HTTP headers, TCP/TLS, retransmissions, attestation-provider calls,
  and model downloads. A failed send records submitted bytes, not guaranteed
  delivery. Fixed-size view-frame bytes and useful wrapper bytes are reported
  separately; these are nested inside RPC bytes and must not be added again.

Service metrics are sampled before shutdown. Their snapshot excludes the
metrics response itself and any later work. Controller-side counters include
metrics/shutdown traffic. A failed channel may prevent remote telemetry export;
that is reported as unavailable rather than zero.

## Local reproduction

Run the tests without a model or cloud resource:

```sh
python -m pytest -q
```

The full signed-fixture connection test in `tests/test_cloud_rpc.py` exercises
Builder → Ranker → Builder retrieval and the controller-only metrics endpoint.
It writes an example report into pytest's temporary directory. This is real
local protocol execution with fake attestation and scripted model output,
**not hardware attestation or evidence of recommendation quality**.

The existing two-process replay also writes the overhead reports:

```sh
python -m bento.eval.service_replay \
  --inputs data/hh-depth10-v1/amazon_model_inputs.json \
  --tokenizer data/tokenizers/qwen3-vl-30b \
  --out results/measurements-local --users 5 --storage-interval 1
```

That replay uses local research HTTP, not the cloud RPC wrapper; cloud startup
and RPC counters are therefore absent, not synthesized. Storage scaling remains
an independent benchmark of identical workloads over direct encrypted storage,
full scan, and Path ORAM:

```sh
python -m bento.eval.storage_bench --output results/storage-local.json
```

## Dollar accounting after actual VM deletion

A local lifecycle file can be passed to the summarizer:

```json
{
  "vms": [
    {"name": "builder", "created_at_unix": 100, "deleted_at_unix": 3700,
     "usd_per_hour": 8, "rate_source": "illustrative only"},
    {"name": "ranker", "created_at_unix": 100, "deleted_at_unix": 3700,
     "usd_per_hour": 8, "rate_source": "illustrative only"}
  ],
  "other_cost_usd": 2
}
```

Replace illustrative values with recorded creation/deletion timestamps, the
applicable rate, and disk/network/registry costs. Keep actual project/account
and billing details in ignored local files. Include every billable VM attempt,
even startup failures; do not substitute workload shutdown for VM deletion.

```sh
python -m bento.eval.overheads --report results/run/report.json \
  --lifecycle results/run/lifecycle.json --out results/run
```

The calculation is a lifetime-based estimate, not a billing invoice. It includes
startup and idle time. The report divides the whole pilot cost by completed
users/rankings only as an **all-in pilot amortization**; this includes audit,
attacker, and failure costs and is not a steady-state recommendation price.
Without lifecycle data cost is explicitly `not_measured`. Actual cloud billing
must be reconciled later. No telemetry code launches VMs or queries cloud APIs.

## Claims and deployment boundaries

A five-user pilot checks instrumentation, not production throughput or p95.
Sample counts accompany quantiles (nearest-rank p95). Report startup separately
from warm serving, use longer repeated runs for tail/scaling claims, and keep
hardware/model/workloads matched for overhead ratios. The four recommendation
conditions do not isolate TEE hardware overhead. That requires a separately
approved matched non-confidential run.

The cloud research RPC remains encrypted, variable-sized, and unpaced. View
frames are padded; scheduled store operations are measured separately. Device
cover-traffic smoke tests do not establish end-to-end cloud traffic privacy.
No GPU utilization or packet-level network capture is implemented. Inference
success and an unsuccessful attacker do not prove semantic non-inference.

These source changes require new container images and updated attestation pins.
Previously staged images remain historical artifacts; do not launch them as if
they contain this instrumentation. Rebuild/review before launch. No cloud launch
or paid inference is authorized by local measurement testing.
