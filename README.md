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

## Follow the Paper in the Code

Use one benchmark case (`cf03`, a user whose hand injury makes tight bottle caps painful) to trace how an off-domain observation flows through the codebase:

| Paper component | What happens | Where to look |
| :--- | :--- | :--- |
| **1. GUM memory** | Observations are micro-batched chronologically (up to 8 reviews / 4,096 tokens). The model proposes evidence-linked facts, retrieves related prior propositions via BM25, and revises or supersedes stale state. | [`bento/builder.py`](bento/builder.py) → [`bento/gum.py`](bento/gum.py), [`bento/retrieval.py`](bento/retrieval.py), [`bento/batching.py`](bento/batching.py), [`prompts/propose.txt`](prompts/propose.txt), [`prompts/revise.txt`](prompts/revise.txt) |
| **2. Cross-domain cascades** | Direct `Food` preferences are extracted once and shared across partitioned conditions. Off-domain facts add nothing (`No Cascade`), validated `(feature, action)` pairs like `(package.easy_open, PREFER)` (`Enum Cascade`), or rewritten target-domain sentences screened by an in-enclave Auditor LLM (`Audited NL Cascade`). | [`bento/cascades.py`](bento/cascades.py), [`bento/schema.py`](bento/schema.py), [`schemas/food-v1.json`](schemas/food-v1.json), [`prompts/README.md`](prompts/README.md) |
| **3. Shared Path ORAM & views** | Canonical memory, private lineage, and app views are padded to fixed capacity, encrypted per `(user, view)` with AES-GCM-256 + version/chunk AAD, and multiplexed across users in one disk-backed Path ORAM tree (`Z=5`, `4 KB` blocks) with fixed access budgets and an optional alternating read/write clock. | [`bento/views.py`](bento/views.py) → [`bento/storage.py`](bento/storage.py), [`bento/scheduling.py`](bento/scheduling.py), [`bento/protocol.py`](bento/protocol.py) |
| **4. Isolated serving** | The Ranker checks the app's HMAC capability grant, requests only the authorized view, ranks the 20 candidates using extracted candidate attributes (deterministically demoting `RANK_LAST` matches in code), and returns only item IDs. | [`bento/services.py`](bento/services.py), [`bento/ranker.py`](bento/ranker.py), [`prompts/features.txt`](prompts/features.txt), [`prompts/rank.txt`](prompts/rank.txt) |

---

## How the Confidential GPU TEE Was Set Up

Several pieces of the paper's cloud deployment happen at the GCP Confidential Space and container layer and are easy to miss if you only browse Python modules. The full recipe lives in [`deploy/`](deploy/), [`bento/cloud/launch_plan.py`](bento/cloud/launch_plan.py), [`bento/cloud/workload.py`](bento/cloud/workload.py), and [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md):

- **Two isolated Confidential Space VMs:** Builder (`10.224.0.2`) and Ranker (`10.224.0.3`) ran on separate GCP Spot `a3-highgpu-1g` instances (Intel TDX + NVIDIA H100 Confidential Computing, `confidential-space-261100` image, Secure Boot) inside a dedicated custom VPC (`10.224.0.0/28`). Each VM had its own IAM service account and its own digest-pinned container image; firewall rules allowed port `8080` only from the local controller IP and between the two VMs.
- **Locked-down container launch policy:** [`deploy/Dockerfile`](deploy/Dockerfile) sets Confidential Space labels (`allow_cmd_override="false"`, `allow_env_override=""`, `log_redirect="never"`, `monitoring_memory_allow="never"`), disables Hugging Face / vLLM telemetry, and pins the `vllm/vllm-openai` base image by manifest digest ([`deploy/base-image.json`](deploy/base-image.json)).
- **Hash-verified model weights inside encrypted RAM (`tmpfs`):** Neither container bakes in weights. After attestation passes, each VM downloads `Qwen/Qwen3-VL-30B-A3B-Instruct` (`62.15 GB`, every file's size and SHA-256 pinned in [`deploy/model-lock.json`](deploy/model-lock.json)) into a **`100 GiB` guest-RAM `tmpfs`** mounted at `/run/bento` with swap disabled—so vLLM never reads verified weights back from untrusted disk. vLLM binds strictly to loopback (`127.0.0.1:8000`) behind a random in-VM bearer token, using `xgrammar` structured JSON outputs with prefix caching and request logging disabled ([`deploy/inference.json`](deploy/inference.json)).
- **Three-way attested handshake before data release:** Before sending any user data, the local controller (`bento/cloud/controller.py`) challenges both VMs with fresh nonces and ephemeral X25519 keys, verifies their Google-signed Confidential Space tokens (TDX, Secure Boot, H100 CC mode, image digest, service account, zone, non-debug policy), and authenticates itself using an Ed25519 key whose public key is baked into the images. Builder and Ranker then mutually attest each other directly over AES-GCM replay-protected RPC (`bento/cloud/rpc.py`) before transferring `69,632 B` encrypted padded view frames.
- **What stayed outside the evaluated prototype:** All live cloud runs used Confidential VMs (no separate non-TEE GPU latency baseline), billed invoices were not collected, outer research RPC envelopes are unpaced, and whole-checkpoint rollback protection and continuous device cover-traffic daemons remain separate engineering work.

---

## How the Benchmarks and Experiments Were Run

We compare four conditions from the same canonical GUM and shared direct `Food` preferences: `No Cascade`, `Enum Cascade`, `Audited NL Cascade`, and an experiment-only unrestricted-context baseline (`Full GUM`).

1. **Controlled Counterfactuals (`20` pairs / `40` cases, [`bento/eval/counterfactuals.py`](bento/eval/counterfactuals.py)):** Authored pairs covering `8` useful cross-domain transfers, `6` irrelevant private controls, and `6` temporal corrections/expirations. Within each pair, direct `Food` preferences, task, and the 20 candidates are identical while a single source observation changes.
2. **Amazon Reviews 2023 (`80` eval users, [`docs/DATA.md`](docs/DATA.md)):** Full-category DuckDB audit (`Health_and_Household` → `Grocery_and_Gourmet_Food`, [`audit_category.py`](bento/eval/audit_category.py)) retaining complete verified pre-cutoff source histories (`>=10` substantive reviews, `<=40` total), paired with `19` unobserved alternatives from the exact same leaf category and pre-cutoff rating/popularity bucket ([`prepare_candidates.py`](bento/eval/prepare_candidates.py)) to freeze `hh-depth10-v1`.
3. **Passive Two-History Linkage Evaluation ([`bento/eval/linkage/`](bento/eval/linkage/README.md)):** Tests whether released top-5 rankings help an app holding two externally available source histories link the user to the right history, compared against a candidates-only baseline (`gemini-3.8-flash`, `LOW` thinking, both A/B orders averaged, `40/40` explicit positive controls).
4. **Latency, Storage Scaling, and Traffic Overheads ([`docs/MEASUREMENTS.md`](docs/MEASUREMENTS.md)):** Cloud telemetry from the 80-user unscheduled run (`concurrency=6`), a separate 5-user sequential run with `1s` alternating read/write ORAM slots (`concurrency=1`), and local non-TEE buffered-I/O scaling across `16–8,192` blocks ([`storage_bench.py`](bento/eval/storage_bench.py)).

### Key Results from the Paper

**Recommendation quality & passive two-history linkage:**

| Condition | Counterfactual-40 `NDCG@5` (`MRR`) | Counterfactual-40 Linkage (`20` pairs) | Amazon Complete-74 `NDCG@5` (`MRR`) | Amazon Linkage (`33` complete pairs) |
| :--- | :---: | :---: | :---: | :---: |
| **Candidates only** | — | `50.0%` | — | `58.3%` |
| **No Cascade** | `0.650` (`0.708`) | `50.0%` | `0.159` (`0.202`) | `57.6%` (`−0.8 pp`) |
| **Enum Cascade** | `0.616` (`0.696`) | `47.5%`* | `0.167` (`0.197`) | `56.8%` (`−1.5 pp`) |
| **Audited NL Cascade** | **`0.729`** (`0.792`) | `60.0%` (`+10.0 pp`) | `0.162` (`0.211`) | `56.1%` (`−2.3 pp`) |
| **Full GUM** *(unrestricted)* | `0.754` (`0.812`) | `60.0%` (`+10.0 pp`) | `0.172` (`0.196`) | `59.1%` (`+0.8 pp`) |

- **Counterfactuals (`20` pairs / `40` cases, `0` errors):** `Audited NL` retains much of the quality of `Full GUM` (`0.729` vs. `0.754`) while improving over `No Cascade` (`+0.079 [+0.004, +0.161]`) and `Enum` (`+0.113 [+0.025, +0.203]`), with `1.000` (`0/6` diffs) on irrelevant controls. Yet both `Audited NL` and `Full GUM` yield `60.0%` linkage accuracy vs. `50.0%` with candidates alone, showing that restricting the Ranker's view does not by itself eliminate output-level linkage when an adversary holds two candidate source histories. *`Enum`'s `47.5%` includes one inverted temporal pair (`cf15`, `0%` accuracy); its `12.5 pp` direct difference vs. `Full GUM` / `Audited NL` has an exact two-sided sign-flip `p = 0.0625` (`Holm p = 0.125`, suggestive evidence).
- **Amazon-80:** Recommendation differences (`74/80` complete users; `6` `Enum` and `1` `Audited NL` failures) and passive linkage deltas (`33` complete pairs; all-returned `54.4%–56.2%`) are small and uncertain, leaving real-world cross-domain benefit and output-leakage reduction inconclusive.

**Measured latency, storage scaling, framing, and cover traffic:**

| Measurement | Scope | Key numbers |
| :--- | :--- | :--- |
| **Offline Builder construction** | Amazon-80 (`n=80`, `conc=6`) | Median `169.8 s` memory ingest (`p95 355.7 s`); `32.2 s` view build + write (`p95 103.3 s`) |
| **Online serving stages** *(elapsed)* | Amazon-80 (`n=80`, `conc=6`, unscheduled) | Median `47.0 s` uncached candidate-attribute extraction; `~6.9 s` ranking; `~0.03 s` view retrieval |
| **Scheduled retrieval & cover traffic** | Sequential timing run (`n=5`, `conc=1`, `1s` alternating slots) | Condition retrieval medians `0.59–2.00 s`; `96.9%` of slots (`1,507/1,556`, `71.26 / 73.37 GB` store-API I/O) were dummy slots at low utilization |
| **Storage scaling** | Local non-TEE buffered I/O (`8,192` `4 KB` blocks) | `PathORAMStore` `0.379 ms`/access (`max stash ≤ 4`) vs. `FullScanStore` `61.227 ms` (`~162×` faster), at `~20×` the disk allocation of `DirectPaddedStore` (`675.3` vs. `33.8 MB`) |
| **Constant-size view frames** | Amazon-80 (`n=80`) | Mean raw JSON `165–4,156 B` → fixed `69,632 B` encrypted frame (`~17×–423×` frame-size expansion; `~92.9 KB` HTTP response body); smaller raw views do not save transfer bytes |

*(Elapsed model request durations are not GPU compute time; unscheduled Amazon-80 and scheduled sequential runs differ in concurrency and cohort; billed cloud cost was not measured.)*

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
