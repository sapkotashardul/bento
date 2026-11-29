# Bento

**Bento** is a privacy-preserving personalization system for general user models (GUMs). It organizes user preferences into isolated, fixed-size domain partitions stored in Path ORAM and connects partitions through controlled cascading updates so third-party applications can rank candidates without reading unrelated parts of a user's profile or leaking disk access patterns to a cloud host.

## Architecture

Bento's intended deployment splits user-model construction from third-party serving across two separate confidential compute services:

1. **Builder Service (stateful):** Ingests observations from the user's device, extracts natural-language propositions, routes direct within-domain preferences to their target partition, propagates cross-domain updates via a cascade policy, tracks private source-to-view lineage, and persists fixed-size encrypted blocks to external disk via Path ORAM with fixed per-update access budgets.
2. **Ranking Service (stateless):** Accepts candidate lists and capability grants from third-party applications, fetches only the single authorized partition from the Builder over an authenticated fixed-size channel, ranks the candidates within that isolated context, validates a complete candidate permutation, and returns the top-$k$ IDs.

The Builder implements two cross-domain cascade mechanisms:
- **Structured enum cascades:** Restricts cross-domain updates deterministically to an offline-curated `(feature, action)` vocabulary (`PREFER`, `AVOID`, `RANK_LAST`).
- **Audited natural-language cascades:** Rewrites cross-domain context into target-domain prose screened by an in-enclave auditor LLM.

## Repository Layout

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

## Quick Start

All unit tests run locally without external data, GPUs, or cloud credentials:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pip install -e ".[audit,tokens,attestation,test]"
.venv/bin/python -m pytest -q
```

To run the DuckDB category audit as well, install the `audit` extra:

```bash
.venv/bin/python -m pip install -e ".[audit,test]"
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

Pending: real CPU/GPU attestation and model loading, production device registration, reconnect/resumption handling, cloud resource cleanup validation, and live-model development/evaluation runs. A screenshot observer is not implemented. Research control traffic and view/ranking requests remain request-driven; server response timing is not padded to a fixed release offset.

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
