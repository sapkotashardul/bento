"""Explicitly approved pilot controller. Never provisions or deletes cloud resources.

A plan hash is required before connecting to live services. Both services must
pass attestation before either receives configuration. Labels never leave here.
"""

import argparse
import hashlib
import json
from pathlib import Path
import secrets
import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from bento.cloud.rpc import AttestedClient
from bento.cloud.workload import parse_policy
from bento.cascades import CONDITIONS
from bento.eval.overheads import summarize, write_report


def execute(plan, *, controller_key, inputs, out, client_factory=AttestedClient):
    if hashlib.sha256(Path(inputs).read_bytes()).hexdigest() != plan["input_sha256"]:
        raise ValueError("frozen_input_changed")
    all_cases = json.loads(Path(inputs).read_text())["cases"]
    cases = [c for c in all_cases if c["split"] == "dev"][:5]
    if [c["case_id"] for c in cases] != plan["case_ids"]:
        raise ValueError("selected_cases_changed")
    if not time.time() + 60 < plan["expires_at"] <= time.time() + 7200:
        raise ValueError("pilot_deadline")
    shutdown_on_exit = plan.get("shutdown_on_exit", True)
    if type(shutdown_on_exit) is not bool:
        raise ValueError("shutdown_policy")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    key = Ed25519PrivateKey.from_private_bytes(Path(controller_key).read_bytes())
    clients = {}
    results = []
    started = time.monotonic()
    controller_times = {}
    metrics = {}
    try:
        # Do not move configuration/data release into this loop.
        for role in ("builder", "ranker"):
            service = plan["services"][role]
            clients[role] = client_factory(
                service["controller_url"],
                server_role=role,
                policy=parse_policy(service["policy"]),
                controller_key=key,
                request_timeout=max(1, plan["expires_at"] - time.time() - 30),
            )
            clients[role].connect()
        controller_times["attest_both_seconds"] = time.monotonic() - started
        startup_started = time.monotonic()
        view_key = secrets.token_hex(32)
        run_id = secrets.token_hex(16)
        for role, client in clients.items():
            peer = "ranker" if role == "builder" else "builder"
            client.post(
                "/configure",
                {
                    "run_id": run_id,
                    "expires_at": plan["expires_at"],
                    "case_ids": plan["case_ids"],
                    "peer_url": plan["services"][peer]["peer_url"],
                    "peer_policy": plan["services"][peer]["policy"],
                    "view_key": view_key,
                },
            )
        while time.time() < plan["expires_at"] - 60:
            statuses = {
                role: client.post("/status", {}).json()
                for role, client in clients.items()
            }
            (out / "startup-status.json").write_text(
                json.dumps(statuses, indent=2) + "\n"
            )
            if any(s["state"] == "failed" for s in statuses.values()):
                raise RuntimeError("workload_startup_failed")
            if all(s["state"] == "ready" for s in statuses.values()):
                break
            time.sleep(5)
        else:
            raise TimeoutError("model_startup_deadline")
        controller_times["configure_to_both_ready_seconds"] = (
            time.monotonic() - startup_started
        )
        for case in cases:
            if time.time() >= plan["expires_at"] - 60:
                raise TimeoutError("experiment_deadline")
            try:
                result = clients["builder"].post("/research/run", case).json()
            except Exception as exc:
                result = {
                    "case_id": case["case_id"],
                    "model_mode": "live",
                    "errors": [type(exc).__name__],
                    "conditions": {
                        c: {"ok": False, "error": "service_failed"} for c in CONDITIONS
                    },
                }
                results.append(result)
                (out / f"case-{len(results):02d}.json").write_text(
                    json.dumps(result, indent=2) + "\n"
                )
                # RPC is fail-stop: never repeat an uncertain paid case.
                raise
            results.append(result)
            (out / f"case-{len(results):02d}.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )
    finally:
        completed = {r["case_id"] for r in results}
        for case in cases:
            if case["case_id"] not in completed:
                results.append(
                    {
                        "case_id": case["case_id"],
                        "model_mode": "live",
                        "errors": ["not_completed"],
                        "conditions": {
                            c: {"ok": False, "error": "not_completed"}
                            for c in CONDITIONS
                        },
                    }
                )
        shutdown = {}
        for role, client in clients.items():
            try:
                metrics[role] = client.post("/metrics", {}).json()
            except Exception as exc:
                metrics[role] = {"unavailable": type(exc).__name__}
            try:
                shutdown[role] = (
                    client.post("/shutdown", {}).json()
                    if shutdown_on_exit
                    else {"stopping": False, "retained_for_debugging": True,
                          "expires_at": plan["expires_at"]}
                )
            except Exception:
                shutdown[role] = {"stopping": False, "external_cleanup_required": True}
            client.close()
        controller_times["controller_elapsed_seconds"] = time.monotonic() - started
        communication = {
            role: client.measurements.snapshot()
            for role, client in clients.items()
            if hasattr(client, "measurements")
        }
        (out / "report.json").write_text(
            json.dumps(
                {
                    "cases": results,
                    "cloud_measurements": {
                        "services": metrics,
                        "controller_seconds": controller_times,
                        "controller_rpc": communication,
                    },
                    "service_shutdown": shutdown,
                    "vm_cleanup_required": True,
                    "scope": "Workload shutdown is not VM deletion. Execute the reviewed external cleanup and verify inventory.",
                },
                indent=2,
            )
            + "\n"
        )
        write_report(summarize(json.loads((out / "report.json").read_text())), out)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--controller-key", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute-approved-plan-sha256")
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if args.execute_approved_plan_sha256 != digest:
        print(
            json.dumps(
                {
                    "status": "not_executed",
                    "required_plan_sha256": digest,
                    "message": "Review and obtain explicit launch/inference approval before executing.",
                },
                indent=2,
            )
        )
        return
    execute(
        json.loads(raw),
        controller_key=args.controller_key,
        inputs=args.inputs,
        out=args.out,
    )


if __name__ == "__main__":
    main()
