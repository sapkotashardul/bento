# Attested research deployment

This document describes Bento's two-VM Confidential Space deployment architecture used for the live Intel TDX + NVIDIA H100 Confidential Computing runs (`v12`: 5-user dev pilot, 80-user Amazon evaluation, 40-case counterfactual suite, and 5-user sequential scheduled-ORAM run). Importing or preparing this package locally does not provision resources, grant cloud permissions, or run inference. The two services share users; there is not one TEE per user. Personal project IDs, budgets, and dated quotes remain in ignored local configuration.

## What runs where

| Location | Contents and responsibilities |
| --- | --- |
| Local controller | Frozen inputs, evaluator-only labels, Ed25519 signing key, approved service policies, results and scoring. |
| Builder confidential VM + H100 | Model, source observations, natural-language memory, cascade construction, independent user/view keys, ORAM position map and stash. One shared ORAM tree persists encrypted blocks to the VM's external disk. |
| Ranker confidential VM + H100 | Separate model instance, authorized view fetches, candidates, rankings and research output attacks. No Builder store key or source database. Full GUM is available only as an explicitly selected research reference condition. |
| Artifact Registry | Public workload images: code, prompts, schema, model-file hashes, tokenizer and controller **public** key. No review histories, labels, credentials or controller private key. |

Both workloads initially expose only an attestation handshake. The model HTTP
server later binds to loopback and requires a random in-VM bearer token. Research
factories are invoked internally, not mounted as public HTTP routes.

## Before any input is released

1. The controller sends a fresh challenge and an ephemeral X25519 public key.
   The workload generates its own ephemeral key and requests a Google-signed
   token binding the challenge, both keys, role and protocol identifier.
2. The controller verifies signature, freshness, project, dedicated service
   identity, instance, zone, immutable image digest, production TDX/secure boot,
   confidential H100 mode and explicit driver/vBIOS policy. Debug workloads,
   command/environment overrides, restart policies and memory monitoring that
   violate policy are rejected.
3. The controller proves possession of the Ed25519 private key whose public key
   is baked into that image. AES-GCM session messages bind the session, message
   purpose and sequence counter. Replays and uncertain requests fail closed;
   the controller does not automatically repeat a paid experiment.
4. **Both services must pass before either receives configuration.** The
   controller then supplies the common deadline, selected case IDs, peer
   policies and view-channel key through the encrypted channels.
5. Builder and Ranker establish separate directional connections and mutually
   attest with role-specific evidence. An application credential cannot invoke
   these research operations. Ranker may fetch each condition only once for the
   currently active, fully constructed case.

The protocol is implemented in `bento/cloud/rpc.py` and integrated by
`workload.py`. Signed test evidence exercises the entire Builder-to-Ranker-to-
Builder flow. It is not evidence of a successful real TEE deployment. The
production device's paced-upload registration remains separate work.

## Loading the model

`deploy/model-lock.json` pins the Qwen repository revision and every required
file's size and SHA-256. Each VM downloads about 62.15 GB of weights/configuration
after controller authorization. Downloads are checked before files are published
to vLLM. Existing mismatched files cause startup to fail.

Verified model files and caches live on a 100 GiB `tmpfs` inside the trusted guest,
with swap disabled. This avoids hashing a file on untrusted storage and then
reading a changed copy. The image contains the tokenizer and its independent
manifest. Bento's CPU Python dependencies use a separate virtual environment
from the base image's vLLM dependencies.

The intended configuration is one model per H100, 32,768 context tokens, at most
2,048 generated tokens per attempt, and no multimodal inputs in this text-review
pilot. Whether this exact model/image fits and serves successfully in confidential
GPU mode still requires the hardware smoke test. A public warm-up call on each
service precedes private input processing.

## Local preparation and launch review

Two linux/amd64 role images have now been built and inspected locally. The full
host suite passes 79 tests; the 13 cloud RPC/deployment tests also pass inside the
Builder image with networking disabled. Image config digests and build logs are
recorded in the ignored deployment review directory. Registry manifests and live
hardware validation remain unresolved; these are not deployed images.

```bash
python -m bento.cloud.prepare \
  --tokenizer data/tokenizers/qwen3-vl-30b --out .cloud/build-v1
```

Use a fresh output directory. This creates two minimal contexts, manifests and
one local mode-0600 controller signing key. Build the role-specific contexts with
the linux/amd64 base manifest in `deploy/base-image.json`. Inspect the final
images' architecture, labels, entrypoint and dependency checks before approval.

`launch_plan.render` generates command arrays for a dedicated network, restricted
controller/peer firewall rules, separate service accounts, a repository, two
Spot TDX H100 VMs and exact cleanup targets. It never executes these commands.
The registry read role is scoped to this repository. Each VM has an auto-delete
boot disk, no automatic restart and the same absolute deletion deadline, at most
two hours after review. External deletion is required even if the workload exits.

After upload is approved, compare each registry manifest's config digest with
the inspected local image ID, then pin the **registry manifest digest** in both
VM configuration and attestation policy. A local Docker image ID alone is not a
registry manifest digest. Freeze the final command/plan files after resolving
these digests and the current controller address. Do not execute placeholder
image references. `controller.py` additionally requires the reviewed plan SHA-256
on its command line; this technical gate does not substitute for user approval.

Cleanup must check unique run ownership, delete only resources created by that
run, skip absent resources, and verify remaining VM/disk/registry inventory. The
generated cleanup commands have not yet been exercised against live resources.
Do not relaunch automatically following Spot preemption or a startup failure.

## Experiment and cost bounds

The frozen five-user workload allows 97 logical experiment calls. The two public
warm-ups bring the deployment ceiling to **99 logical calls, 198 HTTP attempts,
and 405,504 generated tokens**. Builder gets 96 attempts; Ranker plus the research
attacker gets 102. Chronological micro-batches and one final view refresh preserve
the original experiment bound. These ceilings are not throughput predictions.

Charge startup, model downloads/loading, failed attempts, idle GPU time, dummy
ORAM I/O, disk retention, image storage and network traffic to the pilot. A fixed
VM deadline limits lifetime; neither an estimate nor a budget alert is an exact
spending cutoff. Keep dated price evidence and allowances in the local runbook.

## Limits on claims

The outer research RPC protects message contents, identities and replay order.
It does **not** pad bulk control requests or hide their size, timing, IP addresses
or GPU activity. Inner view frames and scheduled ORAM accesses retain their own
fixed-size/count properties; that does not turn the whole experiment into a
traffic-oblivious deployment. The separate paced device upload tests must not be
reported as part of this bulk experiment. Internal TEE side channels, whole-state
rollback and semantic inference from released preferences/rankings remain outside
these implemented guarantees.

Primary deployment references: Google's [workload deployment guide](https://docs.cloud.google.com/confidential-computing/confidential-space/docs/deploy-workloads),
[launch-policy reference](https://docs.cloud.google.com/confidential-computing/confidential-space/docs/reference/launch-policies),
[token claims](https://docs.cloud.google.com/confidential-computing/confidential-space/docs/reference/token-claims),
and [VM runtime limits](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime).
