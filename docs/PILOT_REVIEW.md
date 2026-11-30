# Two-service pilot review

> Historical pre-launch checklist for the five-user pilot. See [README.md](../README.md) and [DEPLOYMENT.md](DEPLOYMENT.md) for the completed live `v12` runs.

This is the local preparation checkpoint, not authorization to launch. No cloud
resources, API enabling, model-weight downloads, or paid inference are triggered
by these instructions. Personal project/account/budget settings stay in ignored
`pilot.json` and `LOCAL_RUNBOOK.md`.

## What the experiment executes

1. The controller reads only the frozen model-input file and selects the first
   five development users. Labels stay on the controller for subsequent scoring.
2. It submits each case to a dedicated **research Builder**. Builder ingests every
   observation in chronological micro-batches (up to eight reviews / 4,096 input
   tokens), persists memory with `refresh=False`, and refreshes all four views
   **once** at the historical cutoff. Candidate data never enters its construction
   model prompts. The service holds a registry of selected case IDs.
3. Builder calls the separate **research Ranker**, passing the case ID, public
   candidates, task and `top_k`. Ranker extracts candidate features once. For each
   condition it retrieves the already-built view directly from Builder over the
   68 KiB encrypted channel, ranks the identical candidates, and validates the
   complete permutation. View responses bind the case ID and condition.
4. Optional output attacks see only candidates and returned IDs, plus one
   candidate-only control. They do not receive source facts or the private view.
5. The controller receives permutations, attacker outputs, timing, attempt
   counts and storage measurements. It saves these experiment artifacts locally;
   Builder does not write plaintext experiment reports to its external disk.
   Secret keys, raw source snapshots and private lineage remain Builder-owned.
6. Scoring joins controller-held labels afterward. Failed cases stay in the
   denominator. Fixture runs are rejected as quality evidence.

The research services deliberately permit the **Full GUM reference condition**.
They are separate factories with explicit opt-in and separate controller/peer
credentials, not routes mounted on the public application services. View fetches
are limited to the active, refreshed case and one read per condition. Repeated
case submissions do not trigger another run. The ordinary app service continues
to return top IDs from its single authorized view.

The fixture replay uses ordinary HTTP on localhost. The cloud wrapper adds
attested, authenticated, replay-protected encrypted RPC to these research
services; its signed-fixture integration test is described in
[DEPLOYMENT.md](DEPLOYMENT.md). This bulk replay does **not** exercise the device's paced multipart-upload path; that path
has a separate smoke test and refreshes each committed update. Only the research
path preserves the once-per-history refresh policy and its corresponding call
bound. Do not describe their two independent tests as a single attested or
traffic-private end-to-end deployment.

## Reproduce the local service replay

```bash
python -m bento.eval.service_replay \
  --inputs data/hh-depth10-v1/amazon_model_inputs.json \
  --tokenizer data/tokenizers/qwen3-vl-30b \
  --out results/service-replay-v2 \
  --users 5 --storage-interval 1
```

This command has no live-model option. It starts two temporary loopback processes
with scripted inference, uses one shared multiuser ORAM tree, and terminates both
processes. It writes a report including per-stage call counts and scheduled I/O.
Use a fresh output directory for each run. Port binding requires local socket
permission; it is not a cloud operation.

The current planned workload has 11 chronological batches across five users.
Its conservative logical-call caps are Builder **47**, ranking **25** (five
feature passes plus twenty rankings), and attacker **25**: **97** total. Two
attempts per call give 194 maximum attempts and 397,312 maximum generated tokens
at 2,048 per attempt. The attacker may share Ranker's process/model; its 25 calls
still count separately, so that process needs a combined 50-logical-call budget.
These are ceilings, not runtime or dollar predictions. Real model responses can
hit context, storage or generation limits; such failures must be recorded.

The cloud deployment adds one public warm-up per service: **99 logical calls,
198 attempts, and 405,504 generated tokens** including startup checks. This
changes the deployment allowance, not the four experimental conditions.

## Deployment review still required

| Item | Local evidence / remaining work |
| --- | --- |
| Code and data | Freeze a source commit; record input, schema, prompt, tokenizer and transport hashes. Keep labels and private settings out of image/source bundles. |
| Service separation | Two local processes and disjoint model-stage responsibilities are testable now. This is not two TEEs. |
| Container/model identity | Both role images are built and locally inspected; model-file hashes/revision are pinned. Registry manifest digests and actual H100 model loading remain pending. Include download/startup time in the estimate. |
| Attested connections | Research controller authentication and mutual Builder–Ranker attestation are integrated and tested with signed fixtures. Real hardware verification and production device registration remain pending. |
| Research access | Use an isolated deployment identity/network and approved research image/config. Never give app credentials the experiment Full GUM capability. |
| Resource lifetime | Freeze an absolute shutdown deadline, externally enforce it, and test cleanup plus inventory checks. Budget alerts alone do not stop spending. |
| Costs | Obtain a dated quote for both machines, disk retention, download/startup, idle time, retries and traffic. Measure scheduled dummy I/O rather than treating requested byte counts as billed egress. |
| Approval | Present the exact image, commands, maximum runtime and cost envelope for user approval before enabling APIs, provisioning, or paid inference. |

A source review archive is not a runnable confidential-computing image. The launch
readiness report must remain false until the required implementation and review
gates are satisfied. An approved pilot should first check attestation and stop
without releasing sources if either service fails verification. Real quality
results follow only after that development run succeeds.
