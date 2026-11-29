# Bento implementation and runbook

This is a research prototype, not an audited security product. The chosen project
is configured in the local, untracked `pilot.json`. The user authorized
a **$50 total initial pilot ceiling**, with experiments verified before running.
Local preparation is underway; no cloud resources or paid model calls have been
created. Nothing in `../sources/` is modified.

## Quick start

The primary local checkout is `~/Documents/github/bento`. A clean clone can run
all unit tests without Amazon data, cloud credentials, a GPU, or paid APIs:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pytest -q
```

See [the data walkthrough](docs/DATA.md) for how the 90 cases were constructed.
Raw reviews, model-input cases, evaluator labels, results, and `pilot.json` stay
local and are excluded from Git. `pilot.example.json` is the configuration template.
The GitHub test workflow only installs dependencies and runs local tests. It does
not download the Amazon corpus, call models, or create cloud resources.

## Current status, 2026-11-28

- Complete raw review scans: 494,121 Health_and_Personal_Care rows and 14,318,520
  Grocery rows. 234 users pass history filters; 113 also have 19 comparable,
  popularity-matched alternatives. Hash-selected 10 dev + 80 evaluation users.
- Frozen model inputs are 1.91 MB. Labels and original joining IDs are separate.
  Structural validation passes: unique users/candidates, strict time cutoffs,
  consistent matching buckets, no previously observed source products among
  candidates, and no missing source product titles. This does not establish
  semantic relevance or that every user offers a useful cascade.
- 14 local tests pass: storage correctness, fixed access-count shapes, tampering,
  checkpoint restore, fail-stop after I/O failure, framing/replay, grant boundaries,
  enum validation, chronological filtering and ranking metrics.
- Local storage benchmark completed on fully populated 16/128/512-block stores.
  These are buffered Mac measurements, not cloud or TEE measurements.
- Service integration, model prompts, the full feature vocabulary, counterfactual
  cases, remote attestation and deployment scripts are still to be implemented.

## Pilot cost and launch boundary

`pilot.json` records the spending ceiling, exact project, data hash, five dev cases,
call limits and unresolved launch prerequisites. The command below computes a
plan only: it cannot create cloud resources or invoke a model.

```sh
.venv/bin/python -m bento.eval.validate_data
.venv/bin/python -m bento.eval.pilot_plan
```

The unsaved GCP console quote for one H100 (`a3-highgpu-1g`, Spot, Iowa, TDX,
confidential Ubuntu image) showed $4,858.30/month, or about $6.66/hour, with
Confidential Computing listed separately as “Cost varies.” The published
confidentiality surcharge is $0.4391592/hour. This suggests about $7.10/hour before
adjusting boot storage and other charges; **$8/hour** is the GPU planning allowance.
Recheck the exact image, machine and price immediately before creating a VM.

| First-run allocation | Assumption | Amount |
| --- | --- | ---: |
| Two confidential H100 VMs | At most 2 hours each, including setup/loading, at $8/hour each | $32.00 |
| Persistent disks | 400 GiB balanced; allowance covers 24 hours until cleanup | $1.32 |
| Networking, logging, other buffer | Planning allowance, not a measured charge | $5.00 |
| Total planning envelope | No automatic restarts or replacement VMs | **$38.32** |

Allocate **$40 of the $50 ceiling** to this first run, leaving $10 unallocated.
This is not a full-evaluation cost prediction. Measure the pilot's actual startup,
token counts, throughput and retry rate before estimating the held-out run.
Cloud billing alerts are not hard caps. Launch scripts must set a two-hour VM
runtime limit, stop on completion, export checkpoints, and verify deletion of
temporary disks and other billable resources. A restarted VM gets a fresh duration
limit, so unattended restarts/replacements are forbidden in this pilot.

The five-user plan reserves at most 80 logical model calls, or 160 attempts with
one retry per call: shared extraction and direct routing; enum and NL proposals;
NL audit plus one possible repair/re-audit; four rankings; four output attacks and
one candidate-only attack per user. These are caps, not promised throughput.
The independent attacker's model/configuration still needs to be fixed; using the
same weights with a different prompt is not an independent-model privacy test.

Before launching: pass data + unit + mock end-to-end tests; pin model revision and
inference image digest; finish dev vocabulary/prompts; implement/test attestation
verification and channel binding; verify Stanford CLI login; prepare dedicated
service identities, network rules, runtime limits and cleanup. After boot, verify
fresh CPU/GPU evidence before releasing store keys. No held-out model calls occur
until the development pilot is reviewed and experiment settings are frozen.

Required interactive login (the existing CLI default is an unrelated project):

```sh
gcloud auth login YOUR_STANFORD_EMAIL
```

All subsequent cloud commands will carry explicit `--account=YOUR_STANFORD_EMAIL`
and `--project=YOUR_GCP_PROJECT_ID` flags. Do not change the global project.

## Code structure to review

| File/module | Responsibility | Status |
| --- | --- | --- |
| `bento/storage.py` | Encrypted disk, Path ORAM, direct and full-scan baselines, checkpoint recovery | Implemented; local tests |
| `bento/protocol.py` | 4096-byte authenticated frames and app/user/view grants | Implemented; attested key establishment pending |
| `bento/schema.py`, `schema.dev.json` | Deterministic enum validator and tiny smoke vocabulary | Validator implemented; experiment vocabulary pending |
| `bento/eval/audit_amazon.py`, `prepare_candidates.py`, `validate_data.py` | Complete audit, sampled reranking cases, frozen-data checks | Implemented; executed |
| `bento/eval/metrics.py`, `storage_bench.py` | Ranking metrics/bootstrap and local storage overhead | Implemented; storage benchmark executed |
| `pilot.json`, `bento/eval/pilot_plan.py` | Cost/call limits and prelaunch status | Implemented; planning only |
| `bento/views.py` | Versioned per-user views, lineage, common direct preferences and condition-specific cascades | Next implementation |
| `bento/llm.py`, `builder_service.py`, `ranker_service.py` | Mock/vLLM adapters, update/fetch API, authorized ranking | Planned |
| `bento/eval/run_eval.py`, `counterfactuals.py`, `analyze.py` | Resumable experiments, paired cases, analysis | Planned |
| `deploy/` | Pinned images, attestation, service identity, launch/cleanup manifests | Planned |

An observation enters the Builder, which extracts and routes facts once. Every
partitioned condition uses the same direct target preferences. The enum arm adds
only validated `(feature, action)` pairs; the NL arm adds proposed text only after
its auditor accepts it. Provenance stays private. A versioned commit writes the
result to the encrypted ORAM. A ranking request supplies candidates and an app
grant; the Builder checks the grant and sends only the authorized view to the
ranking service. The evaluator reads labels only after receiving the ranking.

## Research question

How much recommendation quality can a task-specific view retain when cross-domain
updates are restricted to a finite feature vocabulary versus audited natural language,
and what do encrypted, oblivious reads and writes cost?

Four main conditions share extracted propositions and direct target preferences:
Full GUM, No Cascade, Enum Cascade, Audited NL Cascade. Full GUM is a reference,
not an oracle. Unaudited NL is an auditor ablation. Shuffled source facts are a
personalization control, not a proof against pretraining contamination.

## Deployment contract

The intended deployment has two independently attested confidential GPU VMs:

1. Builder TEE: CPU logic owns ingestion, routing, deterministic validation,
   grants, provenance, update ordering, encryption keys and ORAM state. Its own
   Qwen GPU performs extraction, cascading and auditing on source observations.
2. Ranker TEE: its separate GPU receives candidates and only the authorized view
   for each request. It does not perform Builder inference or receive source
   observations, store keys or private lineage.

The previous one-GPU cost sketch shared an inference service between these roles.
That is superseded: it would expose source observations to the same hardware
protection boundary used for ranking and create resource contention. The updated
pilot plan budgets two GPU VMs and no additional CPU-only controller VM. This is
still a deployment plan; neither confidential VM has been created.

Client -> attested Builder -> encrypted ORAM on external disk.
App candidates + grant -> ranking endpoint -> Builder authorization -> authorized
view -> confidential inference -> validated candidate permutation -> app.

The Builder-to-Ranker channel must bind to the approved Ranker deployment. No source prompts, lineage, or store keys are returned
to apps. Gemini, if ever added for public development fixtures, is a separate
non-confidential backend and cannot be reported as a TEE run.

## Security and storage contract

- Logical records are `(user_id, view_id, condition, block_index)`. This logical
  naming is internal, never a set of externally named Health/Food files.
- Fixed-size AEAD-encrypted blocks; fresh random nonces; overflow is rejected,
  never silently truncated. ORAM position map and stash are trusted state.
- One owner serializes each ORAM access. Per-user updates use versioned commits;
  inference does not hold the storage lock. Readers receive committed snapshots.
- Fetch authorization binds user, app, view, operation, expiration, and grant ID.
  The Builder checks it independently. The ranker has no partition-encryption key.
- A 4096-byte frame is an application frame INCLUDING nonce/tag/header. TLS and
  network overhead are measured separately. Large views need a public fixed
  number of frames; a one-frame assumption cannot silently remove NL content.
- Fixed ORAM access budgets hide access count within a declared operation class.
  Dummy accesses read and rewrite ordinary paths. Basic ORAM does not hide timing,
  session boundaries, user identity, operation arrival, or inference-call counts.
- The initial prototype makes NO full network-traffic privacy claim. Fixed-rate
  device/GPU/disk scheduling is a separately measured extension, not implied by padding.
- Remote attestation must validate CPU/GPU evidence, approved deployment identity,
  and a channel-binding key before provisioning secrets. Local `dmesg` checks are
  diagnostics, not remote attestation. All local tests are explicitly non-TEE.
- Authenticated encryption detects altered blocks. Malicious replay/rollback
  requires freshness anchoring beyond disk snapshots; absent that mechanism the
  prototype explicitly excludes rollback. Internal TEE side channels and DoS are
  excluded. Output inference remains an empirical risk, including for enums.
- Recovery must snapshot tree, position map, stash, keys and versions consistently.
  A research runner checkpoint is NOT a substitute for storage recovery.

## Phase 1: local construction and data audit

1. Reuse the existing audit and candidate/NDCG interface. Do not rerun paid models.
2. Audit complete `Health_and_Personal_Care` reviews, then Grocery reviews. Cache
   compressed files with byte counts and hashes. Reuse available Grocery metadata.
3. Produce an exact filter funnel before freezing 10 development + 80 test users.
   If that cohort is too small, report it; do not silently relax filters or switch
   to the previously audited larger `Health_and_Household` population.
4. Build AEAD framing, grant validation, direct/full-scan baselines, and Path ORAM.
   Test correctness against a plaintext dictionary, dummy budgets, tampering,
   overflow, replay checks, restart, and concurrent update behavior. Tests do not
   prove cryptographic security; describe the relation to the Path ORAM algorithm.
5. Connect services and an explicitly labeled mock backend for local wire tests.
   A mock smoke result is not recommendation evidence.
6. Create development-only feature vocabulary and prompts. Create counterfactual
   source observations and independently specified relevance labels; keep pairs
   together in dev/eval splits.

## Amazon protocol

- Use review timestamps, not purchase dates. The held-out event is a later
  verified five-star Grocery review with usable public product metadata.
- All model observations precede T. Source counts and caps are computed before T.
  Initially require 3..40 prior verified source reviews, with at least 3 substantive
  texts (>=120 characters); give the model the latest up to 8 substantive reviews.
- This is simulated app cold-start: Grocery observations are withheld from model
  inputs. It does NOT claim the person has never shopped for groceries.
- Food statements already in source reviews are direct Food facts in EVERY
  partitioned arm. Source category and proposition domain are not interchangeable.
- Choose users by a frozen hash seed independently of model results. Report
  verified-purchase filtering as a heuristic, not a bot/Vine authenticity guarantee.
- Extract 0..6 supported facts with evidence and subject. Inferred preferences
  are separately marked cascades. No diagnosis is inferred just from a product.
- Keep evaluator labels and original joining IDs out of model input files.
- Choose 19 unobserved alternatives of comparable product type; exclude the
  same parent product and near-duplicate variants. Use pre-T rating statistics
  for matching where available and record fallback/missingness explicitly.
- Later catalog metadata is not historical truth. Check first-observed dates,
  document snapshot limitations, and avoid future stats in ranking inputs.
- Freeze candidate IDs/order across arms. Never show held-out review text/rating
  to a Builder, auditor, or Ranker. The shared router cannot see candidates.
- Candidate construction is sampled reranking, not whole-catalog recommendation.
  Unobserved alternatives scored zero are not established dislikes.

## Phase 2: five-user confidential pilot

Prerequisites: intended GCP project, billing, quota/capacity and spending cap;
supported machine/image/zone; actual remote-attestation verification and key release.
Create only the scoped resources required for the pilot and record their IDs.
Use a process watchdog, durable checkpoints, and explicit cleanup commands.

Run five DEVELOPMENT users through extraction, all view conditions, actual ORAM,
authorized fetch, ranking and an independent attacker. Measure load time, input/
output tokens, retries, p50/p95 latency, disk bytes, model calls, and cloud cost.
Fix failures and freeze configuration hashes before any held-out model run.

## Phase 3: evaluation

- Four main arms on all frozen test users; optional paired unaudited NL and three
  donor shuffles. Preserve direct Food preferences when shuffling source facts.
- NDCG@5 primary; Hit@5 and MRR secondary. Bootstrap users with paired arms.
- Report all users plus one shared predeclared opportunity slice and remaining
  users. Do not exclude failed runs silently; log failures and frozen retry policy.
- Auditor consumes source/view data only. An independently configured attacker
  sees app-visible candidate lists and rankings; it does not see true source labels.
  Compare inference with a candidate-only baseline. Use clearly supported Amazon
  facts and known counterfactual facts. View inspection is a separate diagnostic.
- Counterfactuals: 4 development pairs and 16 evaluation pairs, bootstrap by pair.
- 5..10 screenshot cases are pipeline demonstrations, not general OCR accuracy.
- Same workload and memory/capacity assumptions for Direct/FullScan/PathORAM;
  report N as logical blocks, bytes, realistic small cases, and larger scaling.
- Stop GPU instances after durable results are secured; include startup/idle time
  and confidential-computing surcharges in cost, not just inference seconds.

## Phase 4: analysis

Local paired confidence intervals, privacy/utility plots, latency/storage plots,
funnel and failure tables, configuration manifests and LaTeX tables. Distinguish
measured results from estimates, mock behavior, simulation and security assumptions.

## Initial commands

```sh
uv venv .venv
uv pip install --python .venv/bin/python -e '.[test]'
.venv/bin/python -m pytest -q
.venv/bin/python -m bento.eval.audit_amazon
.venv/bin/python -m bento.eval.prepare_candidates
.venv/bin/python -m bento.eval.validate_data
```

Cloud setup is scripted after the launch prerequisites pass; do not run copied `gcloud`
creation commands against a default project belonging to another application.

## References

- Path ORAM: https://eprint.iacr.org/2013/280
- Opal system, attestation and freshness: https://arxiv.org/html/2604.02522v1
- GCP supported configurations: https://docs.cloud.google.com/confidential-computing/confidential-vm/docs/supported-configurations
- GCP GPU setup: https://docs.cloud.google.com/confidential-computing/confidential-vm/docs/create-a-confidential-vm-instance-with-gpu
- GCP attestation: https://docs.cloud.google.com/confidential-computing/confidential-vm/docs/attestation
- Amazon format: https://amazon-reviews-2023.github.io/
- Confidential VM prices: https://cloud.google.com/confidential-computing/confidential-vm/pricing
- CPU prices: https://cloud.google.com/products/compute/pricing/general-purpose?hl=en
- Disk prices: https://cloud.google.com/compute/disks-image-pricing
- VM runtime limits: https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime
