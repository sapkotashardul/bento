# Bento

**Bento** is a privacy-preserving personalization system for general user models (GUMs). It organizes user preferences into isolated, fixed-size domain partitions stored in Path ORAM and connects partitions through controlled cascading updates so third-party applications can rank candidates without reading unrelated parts of a user's profile or leaking disk access patterns to a cloud host.

## Architecture

Bento's intended deployment splits user-model construction from third-party serving across two separate confidential compute services:

1. **Builder Service (stateful):** Ingests observations from the user's device, extracts natural-language propositions, routes direct within-domain preferences to their target partition, propagates cross-domain updates via a cascade policy, tracks private source-to-view lineage, and persists fixed-size encrypted blocks to external disk via Path ORAM with fixed per-update access budgets.
2. **Ranking Service (stateless):** Accepts candidate lists and capability grants from third-party applications, fetches only the single authorized partition from the Builder over an authenticated fixed-size channel, ranks the candidates within that isolated context, validates a complete candidate permutation, and returns the top-$k$ IDs.

The planned Builder compares two cross-domain cascade mechanisms:
- **Structured enum cascades:** Restricts cross-domain updates deterministically to an offline-curated `(feature, action)` vocabulary (`PREFER`, `AVOID`, `RANK_LAST`).
- **Audited natural-language cascades:** Rewrites cross-domain context into target-domain prose screened by an in-enclave auditor LLM.

## Repository Layout

| Path | Description |
| :--- | :--- |
| `bento/storage.py` | Disk-backed `PathORAMStore` (fixed-budget batches, per-bucket AEAD with generation counters, encrypted checkpoints) plus `DirectPaddedStore` and `FullScanStore` baselines. |
| `bento/protocol.py` | Fixed `4096`-byte `AES-GCM` framing (`FrameCodec`) with sequence-number replay protection, and HMAC capability grants (`GrantAuthority`). |
| `bento/schema.py` | Deterministic allowlist validator (`FeatureSchema`) for structured enum cascades. |
| `schema.dev.json` | Initial development feature vocabulary fixture. |
| `bento/eval/audit_amazon.py` | Streaming review audit and chronological cutoff selection for Amazon Reviews 2023. |
| `bento/eval/audit_category.py` | DuckDB-backed full-category overlap and history-depth audit (used for `Health_and_Household`). |
| `bento/eval/prepare_candidates.py` | Samples 19 comparable unobserved alternatives per user using exact leaf categories and pre-cutoff rating/popularity buckets. |
| `bento/eval/validate_data.py` | Structural integrity checks on frozen benchmark inputs and label separation. |
| `bento/eval/metrics.py` | Permutation validation, `NDCG@5`, `Hit@5`, `MRR`, and user-paired bootstrap confidence intervals. |
| `bento/eval/storage_bench.py` | Local microbenchmark comparing `DirectPaddedStore`, `FullScanStore`, and `PathORAMStore`. |
| `bento/eval/pilot_plan.py` | Validates local pilot configuration (`pilot.json`) and computes call/budget bounds. |
| `docs/DATA.md` | Amazon Reviews 2023 dataset construction protocol and audit statistics. |
| `tests/` | Unit tests for storage, framing, grants, enum validation, cutoffs, and metrics. |

## Quick Start

All unit tests run locally without external data, GPUs, or cloud credentials:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pip install -e ".[test]"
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

Implemented: local encrypted storage and Path ORAM, fixed-size frame codecs, grant validation, enum validation, public-data preparation, and metric utilities. Builder/Ranker services, GUM updating, cascading views, and confidential cloud deployment are planned until their implementation and deployment checks are recorded.

Deployment requires two separate confidential services, fresh CPU/GPU attestation bound to channel keys before secret release, approved software/model identities, bounded resource lifetimes, and verified cleanup. Local tests do not demonstrate these deployment properties. Frame padding and ORAM alone do not conceal message timing or the number of accesses. Confidential-computing side channels and inference from returned rankings need separate scope statements.

Keep personal accounts, cloud projects, budget approvals, and dated price quotes in ignored `pilot.json` and `LOCAL_RUNBOOK.md`. A budget estimate or alert is not an enforced spending limit.

- `PathORAMStore` encrypts ORAM buckets under a single store-wide `AES-GCM-256` key with per-bucket generation-counter AAD (preventing single-bucket tampering and replay); per-view encryption and the application-facing view layer are still to be implemented.
- `PathORAMStore.checkpoint()` authenticates snapshot integrity, but preventing whole-checkpoint rollback requires an external freshness anchor.

## Configuration

Raw datasets, frozen model inputs, evaluator labels, benchmark outputs, and local run configs (`pilot.json`) are excluded from Git via `.gitignore`. Copy `pilot.example.json` to `pilot.json` and run `.venv/bin/python -m bento.eval.pilot_plan` to check local pilot limits before deploying cloud resources.

## References

- Stefanov et al., *Path ORAM: An Extremely Simple Oblivious RAM Protocol*, ACM CCS 2013 ([ePrint 2013/280](https://eprint.iacr.org/2013/280)).
- Shaikh et al., *Creating General User Models from Computer Use*, ACM UIST 2025 ([arXiv:2505.10831](https://arxiv.org/abs/2505.10831)).
- Kaviani et al., *Opal: Private Memory for Personal AI*, 2026 ([arXiv:2604.02522](https://arxiv.org/abs/2604.02522)).
- Hou et al., *Amazon Reviews 2023* ([dataset site](https://amazon-reviews-2023.github.io/)).
