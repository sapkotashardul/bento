# Execution record — 2026-11-28

> Historical pre-launch milestone log (November 28, 2026). See [README.md](../README.md) for the subsequent completed live `v12` cloud runs and Gemini linkage results.

This branch continues from commit `99474ac`. No live recommendation model, paid API, or GPU instance has run in this execution. All reported model-pipeline results use scripted fixtures.

## Completed data preparation

Both runs reused the complete read-only Health and Household/Grocery DuckDB audit, excluded the 32 previously inspected users, and scanned candidate pools without an early pool limit.

| Stage | At least 8 substantive source reviews | At least 10 |
| --- | ---: | ---: |
| Eligible complete histories after exclusions | 40,764 | 24,694 |
| Usable exact target category | 40,178 | 24,358 |
| Positive has pre-cutoff rating statistics | 39,307 | 23,813 |
| At least 19 matched alternatives | 20,015 | 12,200 |
| Frozen development/evaluation users | 10 / 80 | 10 / 80 |

The main benchmark is `data/hh-depth10-v1/`; depth eight remains a feasibility comparison. Each retained user's complete ordered, nonempty, verified pre-cutoff history is included, including short reviews. The maximum of 40 source reviews is a user-eligibility rule, not truncation. All-target-review exclusions include future review existence solely in offline candidate selection. No future review content or target labels enter model inputs.

Frozen input SHA-256:

- Depth 8: `6919b8a9732424e934eff28e93f5727d1decfc5b583a1f30ed1570ec7a081011`.
- Depth 10: `59438525d43801bd23940919cb2dd069a0a3d40b3ff78ed70db3d56d339dfff1`.

Results and private labels are ignored by Git. Validation reports are under `results/hh-depth{8,10}-v1/`. Selection occurred before any recommendation output. The data supports testing a hypothesis about cascades; richer history alone does not establish a higher cascade-opportunity rate.

## Token and batching decision

Tokenizer: `Qwen/Qwen3-VL-30B-A3B-Instruct`, revision `9c4b90e1e4ba969fd3b5378b57d966d725f1b86c`. Downloaded only tokenizer/config/template files, with SHA-256 checks, to `data/tokenizers/qwen3-vl-30b/`.

| Main benchmark | Development, 10 users | Evaluation, 80 users |
| --- | ---: | ---: |
| Median / maximum review count | 14 / 28 | 18 / 38 |
| Median / maximum distinct source products | 14 / 28 | 18 / 38 |
| Median / maximum history tokens | 2,040 / 3,708 | 2,662 / 12,093 |
| Median / maximum candidate tokens | 3,867 / 5,961 | 3,913 / 6,258 |
| One-review batch count | 156 | 1,587 |
| Up-to-four-review batch count | 44 | 427 |
| Up-to-eight-review batch count | 25 | 233 |

These are serialized-input tokens, not the full dynamic prompt. Use up to eight chronological reviews and 4,096 observation tokens per batch for the pilot. Oversized single observations fail explicitly; they are never silently dropped. The live client checks the complete rendered prompt plus output allowance against its context limit. Batching can affect extraction semantics, so inspect corrections and supporting evidence on development users before freezing it.

The lexical candidate audit finds differing explicit pack-count strings in 9/10 development sets, texture strings in 6/10, and dietary labels in 10/10; it finds differing sugar-gram values in 0/10. This is textual coverage, not evidence that source facts predict the held-out item. Missing attributes remain unknown.

## Implemented pipeline

1. A chronological micro-batch enters shared memory. The proposer extracts facts/inferences with a subject, evidence IDs and optional expiry. BM25 plus bounded same-subject/domain lookup retrieves old propositions for revision.
2. The reviser adds, confirms, replaces or supersedes propositions. Code validates evidence and versions; an LLM still determines semantic truth and relevance. Recency is based on supporting observations, never refreshed by reads. Optional exponential weights default off pending development validation; expiry and explicit correction operate separately.
3. At a view refresh, the Builder extracts direct Food preferences once and shares that exact list across the three partitioned conditions. Cross-domain propositions either contribute nothing, finite `(feature, action)` entries, or NL clauses with a bounded auditor/repair loop. Private lineage links every derived entry to source versions. Refresh rebuilds affected output views from active memory, removing stale descendants; it is not yet an optimized incremental dependency engine.
4. The Builder serializes fixed-capacity canonical memory, lineage and views; encrypts each view under its own key; and writes fixed-count blocks through Path ORAM. Updates fail on overflow. All I/O is counted. Reads and writes have separately fixed operation budgets. This does not conceal scheduling, cold-cache metadata reads, or inference duration.
5. The Ranker fetches only an authorized view. It receives no source evidence or view-encryption key. It ranks supplied candidates and returns IDs. `RANK_LAST` deterministically demotes matches according to a shared candidate-feature map; feature recognition itself is empirical.

For offline replay, memory is updated batch by batch and views are built once at the prediction cutoff. Dirty or expired views cannot be served. Live ingestion defaults to refreshing after each batch. A scheduled expiry worker is still needed for continuous serving. The current service condition is pinned at construction; alternate conditions and Full GUM are available only to the offline experiment harness.

The earlier five-user fixture run is `results/dry-run-depth10-v2/report.json`; v1 is retained. Its 69 observations formed 11 batches and completed all four conditions. No fixture ranking is eligible for quality scoring.

`python -m bento.eval.service_smoke` also passed with separate Builder and Ranker OS processes communicating over localhost HTTP. Temporary test keys were supplied by the test controller, with no attestation claim. The Ranker process received no grant-signing key. This test uses fictional input and terminates both processes on success or failure.

## Shared storage and clock-driven local replay

`bento.eval.runtime.SharedRuntime` now provisions one shared ORAM tree for the selected users. Each `(user, view)` still has an independent encryption key; memory, lineage and all four experimental views have fixed allocations. The experiment runner remains sequential so per-user model-call and I/O accounting is meaningful. Ordinary Builder code supports multiple users; a TEE per user is not required by this layout.

`ScheduledViewStore` alternates read and write slots on a monotonic clock. Readers and writers enqueue work instead of directly touching the disk. Empty slots perform the same ORAM access budget. Capacity/key errors detected before I/O also consume a dummy budget before completing. An overrun or integrity failure stops the schedule and pending work; it does not issue a catch-up burst. Initialization, checkpoint/restore, final teardown, and explicit failure events are outside the active-session trace claim.

The new five-user fixture run is `results/dry-run-shared-scheduled-v1/report.json`: 69 observations, 11 chronological batches, and all 20 condition results succeeded. It used one-second slots and one 40.23 MiB tree. Across 81 slots it issued 8,384 logical accesses and 3.54 GiB of read/write bytes, including dummy work. Each read slot issued 64 accesses (27.67 MiB); each write slot issued 144 (62.26 MiB). Those byte counts measure requested I/O, not physical-media throughput or cloud cost. Maximum measured slot durations were 0.392 seconds for reads and 0.082 for writes. The cadence is a local test setting, not a frozen production choice.

The current suite passes 43 tests, including shared-user isolation, independent keys, equal real/idle access counts, padded validation failures, scheduler shutdown/overrun behavior, and equal-size real/dummy/reply mailboxes. Static checks pass. Comparing trace sizes and declared slot schedules does not prove indistinguishable internal disk timing or GPU execution.

At the initial shared-store milestone, `PaddedMailbox` had only component tests. The preliminary five-user capacity audit (`results/pilot-v1/transport-capacity.json`) used an 80 KiB default in both directions and omitted the final upload body's `as_of` field. The integrated development audit below supersedes that sizing decision.

All result files and per-case directories above are controller-side experiment artifacts, not a proposed untrusted-host logging format. The external store has a single shared file; source observations, mapping tables, keys, and private evaluation labels must not be written into cloud host logs. IP/session identity, CPU/GPU activity, intra-slot timing and inference from returned rankings remain outside these tests' guarantees.

## Explicit channel sizing and local HTTP integration

The first explicit profile was `config/transport-v1.json`: 4 KiB frames; four upload frames (16 KiB), one acknowledgement frame (4 KiB), and seventeen view frames (68 KiB). Its semantic SHA-256 is `4da8c19cfbe7ed46e7c5d7b209fedd38444f23e7d2f7b93607d73b4deafe34b9`. Session encryption binds that digest, direction and session ID. These are fixed application bodies, not complete on-wire packet sizes.

`results/transport-v1/development-capacity.json` audits all ten development users and 25 batches using the exact envelope and maximum message-ID length. Median/p95/maximum upload bytes are 3,364/5,768/11,173; all fit with at least 5,035 bytes remaining. The current view allocation allows 65,080 JSON bytes, within the 68,910-byte view-channel capacity. No held-out users, labels, model outputs or paid calls were used to select these limits. Storage allocations and model batching remain unchanged.

The HTTP `/exchange/{slot}` adapter queues uploads and emits padded acknowledgements/dummies independently of model completion. It binds identity to a pre-established session, rejects uploaded identity fields and duplicate message IDs, and disables legacy `/ingest` when enabled. The shared worker refreshes views for each accepted upload. The dedicated research replay described below preserves offline evaluation's final-refresh policy. Its 97-call bound still does not apply to the per-upload-refresh streaming service.

`results/transport-v1/local-padded-service-smoke.json` records a successful two-process localhost test: 20 exchanges at 0.5-second intervals, each 16 KiB up / 4 KiB down, with an independent 0.5-second Builder storage clock, then authorized encrypted view retrieval and ID-only ranking. Models and keys were fixtures, with no attestation. At that milestone, verification passed 50 tests, covering overflow, session/profile authentication, asynchronous replies, identity binding, duplicate messages, queue failure isolation and clock overruns. See [TRANSPORT.md](TRANSPORT.md) for reproducible commands and limitations.

The adapter does not pad server reply timing to a fixed offset. Ranker/view request timing remains visible, and reconnect/resumption plus attested session provisioning are pending. This is local transport verification, not a claim of end-to-end anonymity or a cloud deployment.

## Multipart support and attested channel preparation

`config/transport-v2.json` is now the default, with semantic SHA-256 `56ef6c8d9210d0f4142345fcd653e98fcffd505c1a19b5d544659548ade58bdf`. Upload/ack/view slot sizes remain 16/4/68 KiB. A 62-byte encrypted multipart header leaves 16,146 content bytes per upload slot. Messages up to a declared 1 MiB reassembly ceiling span multiple slots; no observation is rewritten or truncated by transport. Partial, reordered or inconsistent messages never reach the model. Accepted client sources remain pending until a committed acknowledgement; the in-memory outbox is not a durable crash-recovery mechanism.

The repeated development audit, `results/transport-v2/development-capacity.json`, still counts all ten users and 25 batches: zero discarded batches, zero resource overflow, and all fit in one slot. Larger messages are counted with their required slot count rather than excluded. The separate-process test at `results/transport-v2/local-multipart-service-smoke.json` commits a 54,400-byte fictional observation over four upload slots, then completes authorized view retrieval and ranking. It still emits 20 fixed exchanges, including dummies, without paid inference or cloud resources.

`bento/channel_setup.py` connects the attestation verifier to device mailbox creation. The nonce and key derivation bind challenge, both ephemeral keys, Builder role and transport profile. The client derives usable channel keys only after successful verification. Tests with signed fixture evidence reject invalid images, omitted/substituted profile bindings and repeated handshakes. This is not real hardware verification; authenticated user/session registration and the production launch path remain pending. See [CHANNEL_SETUP.md](CHANNEL_SETUP.md).

The full local suite now passes 63 tests. Model context limits, private-store capacity, session duration and restart recovery remain explicit limits; multipart transfer does not solve them. Sources rejected downstream remain available in the client pending queue. Original frozen benchmark inputs and labels remain on the controller.

## Four-condition replay across separate services

The dedicated research factories in `bento/eval/research_services.py` reuse the
same construction and ranking functions as local evaluation. Builder ingests all
chronological batches with `refresh=False`, performs one final refresh, and only
then requests ranking. Ranker extracts features once, fetches each of the four
contexts directly over the existing 68 KiB encrypted channel, and returns
permutations and measurements. Source observations are never part of the Ranker
request. Evaluator labels are not accepted by either service. Builder does not
persist plaintext experiment reports; the controller saves them.

Full GUM is restricted to these explicitly enabled research services with
separate controller/peer credentials and a selected-case registry. Public app
factories have no research routes. Fetches are restricted to the active refreshed
case and one per condition; repeated cases are rejected without another model
run. The bulk replay control traffic is ordinary local HTTP, **not** the paced
device upload protocol. The latter retains its per-update refresh behavior.
Neither local test demonstrates attestation or complete traffic-analysis privacy.

`results/service-replay-v2/report.json` records a successful five-user replay:
69 observations, 11 batches, all 20 condition results, and both process exit codes
zero. One shared ORAM tree serves all users. The 82 scripted model calls were
within the 97-call plan; features ran five times, rankings twenty times. The first
attempt (`service-replay-v1`) completed rankings but failed to collect final
reports when shutdown used termination signals. The harness now requests graceful
shutdown before terminating a stuck process; the second run verified final
accounting and cleanup. This is fixture evidence, not recommendation quality.

The suite passes 66 tests, including local/remote result equivalence, single-final-
refresh counts, role authentication, label rejection, user/view binding, no
public research endpoints, and repeat-request rejection. See [PILOT_REVIEW.md](PILOT_REVIEW.md)
for the data flow, role call budgets, reproduction command and deployment gates.
The updated `results/pilot-review-v2/execution-plan.json` retains the 97 logical /
194 attempt bound. Launch readiness remains false.

## Evaluation definition

The primary conditions remain Full GUM, No Cascade, Compositional Enum Cascade, and Audited NL Cascade. Shared memory, direct preferences, candidates, feature extraction, ranking model, decoding and output shape are held constant. Full GUM is a reference condition, not a guaranteed upper bound.

- Amazon: binary held-out-positive NDCG@5, Hit@5 and MRR. Unreviewed alternatives are unobserved, not verified dislikes. Failures remain in the denominator. Paired confidence intervals resample users.
- Controlled suite: 20 pairs, comprising four useful enum-expressible, four useful conditional, six irrelevant and six temporal correction/extension cases. Pair members have identical candidates and task; one source observation changes. Labels are authored scenario assumptions and need human review before evaluation. The enum vocabulary was not pruned to force an NL advantage.
- Controlled scoring additionally reports useful/irrelevant/temporal groups, whether both sides follow the appropriate change, and ranking stability for irrelevant changes. Confidence intervals resample pairs, not individual pair members.
- Privacy: output attackers see public candidates and returned IDs; compare with a candidate-only attacker. Store guesses for separate semantic scoring against evaluator-only source facts. Do not count an auditor's failed guess as a privacy proof. An independent attacker/model configuration and scoring rubric must be frozen before the held-out run.

The runner records per-stage inference attempts/tokens/latency when supplied live clients, each serialized view's size, and aggregate ORAM I/O. Its disk contains all four research conditions simultaneously. Report that aggregate as harness overhead; compare per-view occupancy separately. Equal fixed view capacities intentionally have equal allocated storage, even when enum payloads are smaller.

The generator is `bento.eval.counterfactuals`; output is `data/counterfactual-v1/`. Test fixtures are separate from these held-out examples. No quality result exists yet.

## Screenshot-to-recommendation end-to-end evaluation (planned)

Add a small end-to-end demonstration and performance evaluation alongside the Amazon and controlled counterfactual evaluations. Its purpose is to demonstrate the deployed computer-activity pipeline and measure its practical cost. It is not a separate evaluation of image-reading accuracy; no manually transcribed observation baseline is required.

Pipeline: computer captures a screenshot → encrypted upload after Builder attestation → Builder TEE extracts observations from the image → constructs or revises natural-language GUM propositions → updates direct views and cascades → commits encrypted views through Path ORAM → Ranker TEE retrieves the authorized view and ranks app-provided candidates → app receives recommendation IDs.

Use a small, fixed set of reviewable screen-activity sequences, including a later screenshot that changes earlier information. Record the sequence and capture policy so the demonstration is reproducible. Show selected examples of the extracted propositions, resulting view updates/cascades and final recommendations. These examples illustrate behavior; they are not held-out recommendation-quality results.

Measure:

- **Update latency:** screenshot capture to committed view update, with capture/encoding, upload, queueing, visual processing, GUM update/cascade and storage stages separated where measurable. Use the laptop's capture-to-acknowledgment clock for the end-to-end measurement rather than subtracting unsynchronized laptop/cloud timestamps.
- **Recommendation latency:** app request to returned ranking, including retrieval and ranking. Issue the request after the relevant update is acknowledged as committed.
- **Cost and overhead:** original screenshot bytes, transmitted bytes including framing/padding where implemented, image/input/output token usage where reported by the backend, model processing time, ORAM I/O and dummy work. Report startup/model loading separately from steady-state requests; estimate dollars from measured resource lifetimes rather than equating tokens with GPU cost.
- **Completion and failures:** report all attempted sequences, failed uploads/updates/rankings and any size-limit rejection. Do not silently omit large screenshots or failed sequences.

Implementation remains pending: the current deployment disables image inputs, and the five-development-user pilot takes review text. Enable bounded multimodal input, connect screenshot upload and visual observation extraction to the existing Builder update path, and add the relevant measurements before running this evaluation. Encryption of uploads alone does not establish traffic-analysis resistance; describe the transport actually used.

This adds an end-to-end deployment evaluation, not a new primary recommendation condition. Amazon and counterfactuals remain the controlled comparisons for recommendation quality and cascade/privacy behavior. Choose the screenshot sequence count and additional runtime allocation after the text pilot supplies throughput and cost measurements; include them in the full-evaluation budget review.

## Concrete five-user pilot workload

`bento.eval.execution_plan` produces `results/pilot-v1/execution-plan.json`. Batch counts are 2, 2, 3, 2, 2. The bound includes proposals, possible revisions, direct construction, both cascade modes, one NL repair/re-audit, common candidate features, four rankings and five attacker calls per user:

- At most 97 logical model calls; at most 194 HTTP attempts with two attempts per call.
- At most 397,312 generated tokens with a 2,048-token attempt limit. This is a pessimistic cap, not a prediction.
- Known proposal prompts range from 388 to 1,940 tokens; candidate-feature prompts range from 3,299 to 6,660. Other prompt sizes depend on generated memory and are checked at runtime.

Cloud price quotes, account/project identifiers, budget allocation and absolute deadlines belong in ignored `pilot.json` and `LOCAL_RUNBOOK.md`. Model loading, attestation, idle GPU time, retries, disks and cleanup all count toward spending.

## Attested cloud preparation

The cloud wrapper now connects the local controller and isolated research
services using attestation-bound encrypted sessions. Both services must pass
verification before configuration. The controller authenticates with an
image-pinned public key; peer workloads mutually attest before research calls.
Signed-fixture tests exercise the complete chain, including authorization,
replays and refusing input after a failed service verification.

The deployment package pins the public vLLM base image and all Qwen model files.
Model loading verifies hashes into trusted-memory scratch space with swap
disabled. Separate Python environments preserve the base inference dependencies.
The workload refuses configuration outside a two-hour deadline or more than five
selected cases. Two public warm-up calls increase the deployment ceiling to 99
logical calls / 198 attempts; the experiment itself remains bounded by 97 calls.

Read-only cloud checks and a separately downloaded, checksum-verified CLI support
preparing exact TDX/runtime commands without changing cloud resources. Details
and deployment limits are in [DEPLOYMENT.md](DEPLOYMENT.md). Container build and
inspection evidence belongs in ignored `results/pilot-review-v3/`; none of these
checks constitutes real GPU attestation or a recommendation-quality result.
Both role images built locally and passed architecture, entrypoint and launch-
policy inspection. All 79 host tests pass, and the 13 cloud tests pass inside the
Builder image with networking disabled. No image was uploaded to a registry.

## Remaining execution gates

1. Complete final image inspection, resolve immutable registry manifest digests after approved upload, and bind them to the attestation policies. The dedicated research wrapper supports attested connections with final-refresh semantics. Keep evaluator labels on the controller.
2. Integrate the locally tested attestation-to-channel setup into authenticated HTTP user/session registration and key release. `bento/channel_setup.py` binds the transport profile and ephemeral keys; signed-fixture tests are not successful hardware attestation.
3. Login and read-only quota/region checks passed; quota does not reserve capacity. Review the generated dedicated identity/network plan, absolute deletion deadline and cleanup commands. Actual cloud cleanup remains untested. The required Confidential Computing API is not enabled and has been left unchanged.
4. Produce the final dated two-GPU cost envelope, image digest and exact commands for review, including continuous dummy I/O and queueing delay. Do not enable APIs, provision resources, or call paid inference before explicit approval of that review.
5. Run five development users, inspect memory/cascades without held-out labels, record actual throughput and complete-system overhead, then revise the full-evaluation estimate. Freeze prompts/schema/batching/attacker settings before the held-out runs.

Deployments should follow Google's [Confidential Space workload documentation](https://docs.cloud.google.com/confidential-computing/confidential-space/docs/deploy-workloads) and [external-resource attestation guidance](https://docs.cloud.google.com/confidential-computing/confidential-space/docs/connect-external-resources). The verifier's strict GPU policy requires approved driver/vBIOS values from a verified deployment. No secrets should be released simply because a VM was created with a confidential-compute flag.

## Provenance and scope

The propose/retrieve/revise workflow is adapted conceptually from public [GeneralUserModels/gum](https://github.com/GeneralUserModels/gum/tree/3317d94b330276068355982ff982a25857d369d2). Bento's prompts are independently authored for timestamped review observations and controlled view release. No claim is made that this exactly reproduces the original GUM system or its email backend.

ORAM and AEAD protect specified storage/channel contents under their assumptions. Partition grants enforce access boundaries. Enums constrain payload syntax. None of these proves semantic non-inference from preferences or recommendation outputs. Whole-state rollback, internal TEE side channels, adaptive malicious-app probing and end-to-end traffic analysis remain outside the implemented guarantees.
