# Bento

Bento lets an app rank items using the part of a user's profile it has permission to use. The **Builder** turns observations into a general user model (GUM) and prepares a smaller view for each supported task. The **Ranker** reads the authorized view and returns an ordered list of item IDs. The experiments in this repository use a Food view.

## Follow one observation through the system

One of the benchmark cases describes a person whose hand injury makes tight caps painful. An example of a Food preference the Builder could derive is “prefer easy-open packaging.” Follow that example through the system.

| Step | What happens | Start here |
| --- | --- | --- |
| 1. Build the GUM | The Builder ingests a user's observations in time order. The model proposes facts, retrieves related earlier facts with BM25, and revises the user's memory. Each proposition keeps its supporting observation IDs. | [Builder.ingest](bento/builder.py) → [Memory.update](bento/gum.py) |
| 2. Construct the Food view | Direct Food preferences are shared across the three partitioned conditions. An off-domain fact can contribute nothing, a validated pair such as `package.easy_open` and `PREFER`, or a rewritten sentence that passes the auditor. | [construct_views](bento/cascades.py) · [allowed Food features](schemas/food-v1.json) |
| 3. Write the view | The Builder pads and encrypts the records with a key for each user and view. Path ORAM writes the encrypted blocks to an external store. | [PrivateViewStore](bento/views.py) → [PathORAMStore](bento/storage.py) |
| 4. Answer the app | The app sends candidates. The Builder checks the grant and returns the authorized view to the Ranker. The Ranker orders the candidates and the public API returns the top item IDs. | [HTTP endpoints](bento/services.py) → [Builder.fetch](bento/builder.py) → [Ranker.rank_context](bento/ranker.py) |

The intended deployment puts the Builder and Ranker in separate confidential services. The deployment guide shows which service holds the store keys, which data crosses between them, and where attestation happens. [Deployment architecture](docs/DEPLOYMENT.md)

## Find an experiment

| If you want to… | Read or run |
| --- | --- |
| See the instructions given to the models | [Prompt guide](prompts/README.md), grouped by GUM construction, view construction, ranking, and evaluation. |
| Rebuild the Amazon benchmark | [Data protocol](docs/DATA.md) → [audit Health and Household histories](bento/eval/audit_category.py) → [prepare matched Grocery candidates](bento/eval/prepare_candidates.py) → [validate inputs and labels](bento/eval/validate_data.py). |
| Understand the counterfactuals | [counterfactuals.py](bento/eval/counterfactuals.py). `specifications()` contains the authored pairs. `build()` gives both sides the same task and the same 20 candidates in the same order, changing one observation. |
| Compare recommendation quality | [runner.py](bento/eval/runner.py) runs Full GUM, No Cascade, Enum Cascade, and Audited NL Cascade. `score()` joins rankings with held-out labels. [metrics.py](bento/eval/metrics.py) computes NDCG@5, Hit@5, and MRR. Full GUM is an experiment-only reference. |
| Follow a deployed run or measure storage costs | [Cloud controller](bento/cloud/controller.py) · [research services](bento/eval/research_services.py) · [storage benchmark](bento/eval/storage_bench.py) · [measurement guide](docs/MEASUREMENTS.md). |

**Try the counterfactuals first.** From the repository root, run this with Python 3.12. Choose a fresh output directory. This step uses only the standard library and runs without a GPU, credentials, or dataset download.

```bash
python3.12 -m bento.eval.counterfactuals --out data/counterfactual-demo
```

Open `data/counterfactual-demo/model_inputs.json` and compare `cf03a` with `cf03b`, the hand-injury pair. Then look up those IDs in `private/labels.json` under the same output directory to see which items the evaluator favors. The generator writes 20 pairs (40 cases) and a `manifest.json` listing the pairs and input hash. Eight pairs test useful transfer, six change an irrelevant fact, and six change how a situation evolves over time. [Pair consistency tests](tests/test_counterfactuals.py)

**Where the paper runs live.** Git tracks the preparation, ranking, and scoring code. The local workspace keeps generated inputs under `data/` and run outputs under `results/`. The Amazon and counterfactual runs are in `results/main-amazon-eval-v12/` and `results/main-counterfactual-v12/`. The [Gemini linkage study](bento/eval/linkage/README.md) explains how to prepare matched histories, score saved responses, and compare Enum with Full GUM and Audited NL. Its private run files live under the ignored `results/linkage-gemini-v1/` directory.

<details>
<summary>Full module index</summary>

| Path | Description |
| :--- | :--- |
| `bento/storage.py` | Disk-backed `PathORAMStore` (fixed-budget batches, per-bucket AEAD with generation counters, encrypted checkpoints) plus `DirectPaddedStore` and `FullScanStore` baselines. |
| `bento/protocol.py` | Fixed `4096`-byte `AES-GCM` framing (`FrameCodec`) with sequence-number replay protection, and HMAC capability grants (`GrantAuthority`). |
| `bento/scheduling.py` | Clock-driven real/dummy storage slots and fixed-size encrypted mailboxes. |
| `bento/transport.py`, `config/transport-v2.json`, `bento/ingress.py`, `bento/multipart.py` | Fixed slots, lossless multipart uploads, retained pending sources and asynchronous acknowledgements. |
| `bento/schema.py` | Deterministic allowlist validator (`FeatureSchema`) for structured enum cascades. |
| `bento/gum.py`, `bento/retrieval.py` | Evidence-linked propose/retrieve/revise memory, BM25 revision lookup, temporal validity and optional recency weights. |
| `bento/batching.py`, `prompts/` | Pinned tokenizer, chronological micro-batches, and bounded model prompts. |
| `bento/cascades.py`, `schemas/food-v1.json` | Shared direct NL preferences and alternative enum/audited-NL cascades. |
| `bento/views.py` | Fixed-capacity, independently encrypted views above the ORAM tree. |
| `bento/builder.py`, `bento/ranker.py`, `bento/services.py` | Separate service interfaces, authorized view fetch, and validated ID-only ranking responses. |
| `bento/attestation.py`, `bento/channel_setup.py` | Attestation verifier and profile-bound channel creation; production registration and hardware verification remain pending. |
| `bento/cloud/`, `deploy/`, `docs/DEPLOYMENT.md` | Attested research RPC, hash-pinned model loading, separate workload images, local controller and review-only cloud command generation. |
| `schema.dev.json` | Initial development feature vocabulary fixture. |
| `bento/eval/audit_amazon.py` | Streaming review audit and chronological cutoff selection for Amazon Reviews 2023. |
| `bento/eval/audit_category.py` | DuckDB-backed full-category overlap and history-depth audit (used for `Health_and_Household`). |
| `bento/eval/prepare_candidates.py` | Samples 19 comparable unobserved alternatives per user using exact leaf categories and pre-cutoff rating/popularity buckets. |
| `bento/eval/validate_data.py` | Structural integrity checks on frozen benchmark inputs and label separation. |
| `bento/eval/metrics.py` | Permutation validation, `NDCG@5`, `Hit@5`, `MRR`, and user-paired bootstrap confidence intervals. |
| `bento/eval/storage_bench.py` | Local microbenchmark comparing `DirectPaddedStore`, `FullScanStore`, and `PathORAMStore`. |
| `bento/eval/pilot_plan.py` | Validates local pilot configuration (`pilot.json`) and computes call/budget bounds. |
| `docs/DATA.md` | Amazon Reviews 2023 dataset construction protocol and audit statistics. |
| `docs/IMPLEMENTATION.md` | Ordered implementation and deployment plan. |
| `docs/EXECUTION.md` | Completed runs, frozen inputs, current limitations and next execution gates. |
| `docs/TRANSPORT.md`, `bento/eval/audit_transport.py` | Padding rationale, development-only capacity audit and local transport scope. |
| `bento/eval/runner.py`, `bento/eval/counterfactuals.py` | Label-separated four-condition execution, scoring and 20 authored profile pairs. |
| `bento/eval/research_services.py`, `bento/eval/service_replay.py` | Isolated four-condition research services and a two-process fixture replay; no public Full GUM route. |
| `docs/PILOT_REVIEW.md` | Research data flow, per-service call budgets and remaining launch gates. |
| `bento/eval/runtime.py` | One shared multiuser ORAM tree for sequential experiment replay, retaining independent per-user/per-view keys. |
| `tests/` | Unit tests for storage, framing, grants, enum validation, cutoffs, and metrics. |

</details>

## Quick Start

All unit tests run locally without external data, GPUs, or cloud credentials:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pip install -e ".[audit,tokens,attestation,linkage,test]"
.venv/bin/python -m pytest -q
```

## Benchmarks & Data Preparation

See [docs/DATA.md](docs/DATA.md) for the Amazon Reviews 2023 preparation methodology and funnel counts. All preparation commands support `--source`, `--data-dir`, and `--results-dir` so new categories write to separate directories without overwriting existing frozen splits.

```bash
# Local storage scaling benchmark (Direct vs. Full Scan vs. Path ORAM)
.venv/bin/python -m bento.eval.storage_bench

# Full-category DuckDB audit (Health_and_Household -> Grocery_and_Gourmet_Food)
.venv/bin/python -m bento.eval.audit_category \
  --cache data/cache \
  --out results/health-household-audit

# Prepare and validate 20-item comparable candidates from an audit DuckDB
.venv/bin/python -m bento.eval.prepare_candidates \
  --source Health_and_Household \
  --duckdb results/health-household-audit/audit.duckdb \
  --exclude-users results/health-household-audit/development_exclusions.json \
  --data-dir data/health_household \
  --results-dir results/health_household
.venv/bin/python -m bento.eval.validate_data \
  --data-dir data/health_household \
  --results-dir results/health_household
```

## Current Implementation Boundaries

Implemented and locally tested: encrypted view storage above Path ORAM, framing and grants, batched GUM updating, both cascade mechanisms, Builder/Ranker HTTP interfaces, data preparation, label-separated evaluation and bounded inference clients. A five-user scripted run exercised complete histories and all four conditions. It is a pipeline check, not a recommendation result.

The local replay now uses one shared ORAM tree across its users. Optional clock-driven storage alternates fixed-budget read and write slots, including dummy accesses when idle. The local HTTP integration supports paced 16 KiB upload slots, queued 4 KiB acknowledgements, and 68 KiB view responses. Large uploads span several slots and reach Builder only after complete verified reassembly. The client retains accepted sources until a commit acknowledgement. Model work happens in a separate worker, with no synchronous `/ingest` bypass in padded-upload mode. See [TRANSPORT.md](docs/TRANSPORT.md) for capacity evidence and limitations.

The four-condition runner also supports a dedicated research Builder and Ranker. It preserves chronological batching and one final view refresh, extracts candidate features once, and returns results to the controller without writing plaintext experiment reports on Builder disk. Research routes require separate credentials and are absent from the public app factories. See [PILOT_REVIEW.md](docs/PILOT_REVIEW.md) for a local fixture replay and the distinction from paced device uploads.

The cloud research wrapper now verifies both service attestations before configuration, authenticates the controller using an image-pinned public key, and mutually attests Builder/Ranker peer channels. Replay-protected encrypted RPC wraps the isolated research factories. Model files are hash-checked in trusted-memory scratch space before loading. Signed-fixture tests cover the complete connection and research flow; they do not demonstrate a TEE. See [DEPLOYMENT.md](docs/DEPLOYMENT.md) for image preparation and launch boundaries.

The tracked [execution record](docs/EXECUTION.md) documents the November 28 fixture runs and their launch gates. The subsequent Amazon and counterfactual run reports are stored locally under the paths above. The public interface still needs production device registration and reconnect handling. Research control traffic and view and ranking requests are request-driven.

Deployment requires two separate confidential services, fresh CPU/GPU attestation bound to channel keys before secret release, approved software/model identities, bounded resource lifetimes, and verified cleanup. Local tests do not demonstrate these deployment properties. The storage clock controls slot release times and access counts; it does not make individual disk operations constant-time or hide CPU/GPU activity, IP addresses, or session boundaries. Deadline/queue failures are explicit observable failure events. Confidential-computing side channels and inference from returned rankings need separate scope statements.

Keep personal accounts, cloud projects, budget approvals, and dated price quotes in ignored `pilot.json` and `LOCAL_RUNBOOK.md`. A budget estimate or alert is not an enforced spending limit.

- `PathORAMStore` encrypts buckets under one store-wide key; `PrivateViewStore` adds independent per-user/per-view AEAD keys and binds chunk identity and version. Keys and ORAM client state must reside within Builder's trusted boundary in deployment.
- `PathORAMStore.checkpoint()` authenticates snapshot integrity, but preventing whole-checkpoint rollback requires an external freshness anchor.
- The enum validator restricts the cross-domain payload vocabulary. It does not prove that combinations, direct NL preferences, or ranking outputs reveal nothing about health. The NL auditor is empirical.
- Both public services are generic interfaces, but the frozen evaluation currently uses a Food target. This is not a comprehensive validated catalog of every application domain.

## Configuration

Raw datasets, frozen model inputs, evaluator labels, benchmark outputs, and local run configs (`pilot.json`) are excluded from Git via `.gitignore`. Copy `pilot.example.json` to `pilot.json` and run `.venv/bin/python -m bento.eval.pilot_plan` to check local pilot limits before deploying cloud resources.

## References

- Stefanov et al., *Path ORAM: An Extremely Simple Oblivious RAM Protocol*, ACM CCS 2013 ([ePrint 2013/280](https://eprint.iacr.org/2013/280)).
- Shaikh et al., *Creating General User Models from Computer Use*, ACM UIST 2025 ([arXiv:2505.10831](https://arxiv.org/abs/2505.10831)).
- Kaviani et al., *Opal: Private Memory for Personal AI*, 2026 ([arXiv:2604.02522](https://arxiv.org/abs/2604.02522)).
- Hou et al., *Amazon Reviews 2023* ([dataset site](https://amazon-reviews-2023.github.io/)).

## Overhead reporting

See [MEASUREMENTS.md](docs/MEASUREMENTS.md) for startup, inference, storage, communication, and cost accounting; local reproduction; and measurement limits. The cloud controller and local service replay emit `overheads.json` and `OVERHEADS.md`. New instrumentation requires rebuilding images before deployment.
