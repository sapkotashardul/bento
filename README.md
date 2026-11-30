# Bento

**Bento** is a privacy-preserving personalization system that lets third-party applications use relevant cross-domain context from a user's General User Model (GUM) without giving the ranking service access to the user's full profile or exposing storage access patterns to the cloud host.

Instead of keeping one monolithic profile and filtering at query time, Bento splits the system across two physically separated Confidential GPU enclaves:
- A stateful **Builder TEE** ingests chronological user observations into a shared canonical GUM, derives task-specific **domain views** (here, `Food`), encrypts each `(user, view)` record under its own key, and stores them inside a **shared multi-user Path ORAM** tree on untrusted disk.
- A stateless **Ranker TEE** verifies an application's capability grant, fetches only the single authorized view over a fixed-size encrypted frame (`69,632 B`), ranks up to 20 candidate items, and returns only the top-$k$ item IDs.

```mermaid
flowchart LR
    U[User observations] -->|chronological batches| B["Builder TEE<br/>GUM · Cascades · Keys · ORAM client"]
    B <-->|"fixed-budget Path ORAM<br/>(shared multi-user tree)"| D[(Untrusted Cloud Disk)]
    A[Third-party App] -->|grant + 20 candidates| R["Ranker TEE<br/>stateless · 1 view only"]
    R <-->|"mutually attested RPC<br/>69,632 B encrypted view frame"| B
    R -->|top-k item IDs| A
```

*Repository scope:* Git tracks all system code, prompts, schemas, deployment configs, counterfactual generator, and tests. Raw Amazon reviews, frozen model inputs, evaluator labels, and cloud run artifacts live locally under ignored `data/` and `results/` directories.

---

## Code folder structure

Use one benchmark case (`cf03`, a user whose hand injury makes tight bottle caps painful) to trace how an off-domain observation flows through the codebase:

| Sections | What happens | Where to look |
| :--- | :--- | :--- |
| **1. GUM memory** | Observations are micro-batched chronologically (up to 8 reviews / 4,096 tokens). The model proposes evidence-linked facts, retrieves related prior propositions via BM25, and revises or supersedes stale state. | [`bento/builder.py`](bento/builder.py) → [`bento/gum.py`](bento/gum.py), [`bento/retrieval.py`](bento/retrieval.py), [`bento/batching.py`](bento/batching.py), [`prompts/propose.txt`](prompts/propose.txt), [`prompts/revise.txt`](prompts/revise.txt) |
| **2. Cross-domain cascades** | Direct `Food` preferences are extracted once and shared across partitioned conditions. Off-domain facts add nothing (`No Cascade`), validated `(feature, action)` pairs like `(package.easy_open, PREFER)` (`Enum Cascade`), or rewritten target-domain sentences screened by an in-enclave Auditor LLM (`Audited NL Cascade`). | [`bento/cascades.py`](bento/cascades.py), [`bento/schema.py`](bento/schema.py), [`schemas/food-v1.json`](schemas/food-v1.json), [`prompts/README.md`](prompts/README.md) |
| **3. Shared Path ORAM & views** | Canonical memory, private lineage, and app views are padded to fixed capacity, encrypted per `(user, view)` with AES-GCM-256 + version/chunk AAD, and multiplexed across users in one disk-backed Path ORAM tree (`Z=5`, `4 KB` blocks) with fixed access budgets and an optional alternating read/write clock. | [`bento/views.py`](bento/views.py) → [`bento/storage.py`](bento/storage.py), [`bento/scheduling.py`](bento/scheduling.py), [`bento/protocol.py`](bento/protocol.py) |
| **4. Isolated serving** | The Ranker checks the app's HMAC capability grant, requests only the authorized view, ranks the 20 candidates using extracted candidate attributes (deterministically demoting `RANK_LAST` matches in code), and returns only item IDs. | [`bento/services.py`](bento/services.py), [`bento/ranker.py`](bento/ranker.py), [`prompts/features.txt`](prompts/features.txt), [`prompts/rank.txt`](prompts/rank.txt) |

---

## How the Confidential GPU TEE Was Set Up

The cloud TEE configuration lives in [`deploy/`](deploy/), [`bento/cloud/`](bento/cloud/), and [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md):

- **GCP Confidential Space VMs:** Builder and Ranker ran on two separate Spot `a3-highgpu-1g` instances (Intel TDX + NVIDIA H100 Confidential Computing, `confidential-space-261100`, Secure Boot) on an isolated VPC (`10.224.0.0/28`), each with its own service account and digest-pinned container image ([`bento/cloud/launch_plan.py`](bento/cloud/launch_plan.py), [`deploy/Dockerfile`](deploy/Dockerfile)).
- **Qwen + vLLM inside trusted RAM:** After startup, each VM downloads `Qwen/Qwen3-VL-30B-A3B-Instruct` (`62.15 GB`, SHA-256 pinned in [`deploy/model-lock.json`](deploy/model-lock.json)) into a `100 GiB` guest-RAM `tmpfs` (`/run/bento`) and serves it locally on loopback via `vLLM` with `xgrammar` structured JSON outputs ([`deploy/inference.json`](deploy/inference.json), [`bento/cloud/workload.py`](bento/cloud/workload.py)).
- **Attestation before data release:** Before any user inputs or views are sent, the controller attests both VMs and Builder and Ranker mutually attest each other over encrypted RPC ([`bento/cloud/controller.py`](bento/cloud/controller.py), [`bento/cloud/rpc.py`](bento/cloud/rpc.py), [`bento/attestation.py`](bento/attestation.py)).

---

## How the Benchmarks and Experiments Were Run

We compare four conditions from the same canonical GUM and shared direct `Food` preferences: `No Cascade`, `Enum Cascade`, `Audited NL Cascade`, and an experiment-only unrestricted-context baseline (`Full GUM`).

1. **Controlled Counterfactuals (`20` pairs / `40` cases, [`bento/eval/counterfactuals.py`](bento/eval/counterfactuals.py)):** Authored pairs covering `8` useful cross-domain transfers, `6` irrelevant private controls, and `6` temporal corrections/expirations. Within each pair, direct `Food` preferences, task, and the 20 candidates are identical while a single source observation changes.
2. **Amazon Reviews 2023 (`80` eval users, [`docs/DATA.md`](docs/DATA.md)):** Full-category DuckDB audit (`Health_and_Household` → `Grocery_and_Gourmet_Food`, [`audit_category.py`](bento/eval/audit_category.py)) retaining complete verified pre-cutoff source histories (`>=10` substantive reviews, `<=40` total), paired with `19` unobserved alternatives from the exact same leaf category and pre-cutoff rating/popularity bucket ([`prepare_candidates.py`](bento/eval/prepare_candidates.py)) to freeze `hh-depth10-v1`.
3. **Passive Two-History Linkage Evaluation ([`bento/eval/linkage/`](bento/eval/linkage/README.md)):** Tests whether released top-5 rankings help an app holding two externally available source histories link the user to the right history, compared against a candidates-only baseline (`gemini-3.8-flash`, `LOW` thinking, both A/B orders averaged, `40/40` explicit positive controls).
4. **Latency, Storage Scaling, and Traffic Overheads ([`docs/MEASUREMENTS.md`](docs/MEASUREMENTS.md)):** Cloud telemetry from the 80-user unscheduled run (`concurrency=6`), a separate 5-user sequential run with `1s` alternating read/write ORAM slots (`concurrency=1`), and local non-TEE buffered-I/O scaling across `16–8,192` blocks ([`storage_bench.py`](bento/eval/storage_bench.py)).

---

## Run Locally Without a GPU

Everything below runs on a laptop with no cloud credentials, GPU, or dataset downloads:

```bash
# 1. Inspect the 20 counterfactual pairs (stdlib only — compare cf03a vs cf03b)
python3.12 -m bento.eval.counterfactuals --out data/counterfactual-demo

# 2. Set up environment and run the local test suite
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pip install -e ".[audit,tokens,attestation,linkage,test]"
.venv/bin/python -m pytest -q

# 3. Reproduce the local ORAM scaling microbenchmark (Direct vs FullScan vs Path ORAM)
.venv/bin/python -m bento.eval.storage_bench
```

To rebuild the Amazon Reviews 2023 benchmark from raw category files, see [`docs/DATA.md`](docs/DATA.md) (`audit_category.py` → `prepare_candidates.py` → `validate_data.py`).

---

## Detailed Documentation

- [`prompts/README.md`](prompts/README.md) — Every prompt used for GUM updates, cascades, auditing, ranking, and linkage.
- [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) — Attestation protocol, `tmpfs` weight verification, container build, and launch commands.
- [`docs/DATA.md`](docs/DATA.md) — Amazon Reviews 2023 filtering funnel and matched-candidate construction.
- [`docs/MEASUREMENTS.md`](docs/MEASUREMENTS.md) — Overhead accounting (`overheads.json` / `OVERHEADS.md`) and measurement boundaries.
- [`bento/eval/linkage/README.md`](bento/eval/linkage/README.md) — Frozen two-history linkage protocol, controls, and paired-contrast scripts.
- [`docs/TRANSPORT.md`](docs/TRANSPORT.md) & [`docs/CHANNEL_SETUP.md`](docs/CHANNEL_SETUP.md) — Paced fixed-size upload slots, multipart reassembly, and attested channel binding.
