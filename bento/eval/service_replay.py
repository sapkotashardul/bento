"""Replay up to five development users across two localhost fixture processes.

No live-model option, cloud access, or hardware-attestation claim. This evaluates
service wiring, not recommendation quality. Control requests are ordinary local
HTTP; paced device transport has its own independent smoke test.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import multiprocessing
from pathlib import Path
import secrets
import socket
import time
import threading

from bento.eval.execution_plan import stage_caps
from bento.eval.research_services import (
    ResearchClient,
    ResearchViewFetcher,
    create_research_builder_app,
    create_research_ranker_app,
)
from bento.eval.service_smoke import port
from bento.transport import TransportProfile


def serve(
    role,
    ports,
    directory,
    users,
    tokenizer_path,
    schema_path,
    channel_key,
    controller_token,
    builder_token,
    ranker_token,
    storage_interval,
    stop_event,
):
    import uvicorn
    from bento.batching import PinnedTokenizer
    from bento.eval.dry_run import FixtureModel
    from bento.eval.runtime import SharedRuntime
    from bento.schema import FeatureSchema

    class RecordedFixture(FixtureModel):
        def __init__(self):
            super().__init__()
            self.records = []

        def complete(self, stage, payload):
            started = time.monotonic()
            value = super().complete(stage, payload)
            self.records.append(
                {
                    "stage": stage,
                    "ok": True,
                    "mode": "fixture",
                    "seconds": time.monotonic() - started,
                }
            )
            return value

    root, model = Path(directory), RecordedFixture()
    schema, runtime = FeatureSchema(schema_path), None
    frames = TransportProfile.load().channel("view", channel_key, "research-replay")
    clients = []
    try:
        if role == "builder":
            # Load the tokenizer before starting the active storage schedule.
            tokenizer = PinnedTokenizer(tokenizer_path)
            runtime = SharedRuntime(
                users,
                path=root / "shared-store",
                model=model,
                schema=schema,
                storage_interval=storage_interval,
            )
            peer = ResearchClient(f"http://127.0.0.1:{ports['ranker']}", builder_token)
            clients.append(peer)
            app = create_research_builder_app(
                runtime,
                controller_token=controller_token,
                ranker_token=ranker_token,
                frame_sender=frames,
                remote_ranking=lambda payload: peer.post(
                    "/research/rank", payload
                ).json(),
                count_tokens=tokenizer.count,
                directory=root / "unused-builder-results",
                enabled=True,
            )
        else:
            peer = ResearchClient(f"http://127.0.0.1:{ports['builder']}", ranker_token)
            clients.append(peer)
            app = create_research_ranker_app(
                builder_token=builder_token,
                allowed_cases=users,
                fetch_view=ResearchViewFetcher(peer, frames),
                ranker_model=model,
                attacker_model=model,
                schema=schema,
                enabled=True,
            )
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=ports[role],
                log_level="error",
                access_log=False,
            )
        )

        def stop():
            stop_event.wait()
            server.should_exit = True

        threading.Thread(target=stop, daemon=True).start()
        server.run()

    finally:
        for client in clients:
            client.close()
        if runtime:
            runtime.close()
        report = {"role": role, "fixture_calls": dict(model.calls)}
        if runtime:
            report["shared_storage"] = runtime.report()
        (root / f"{role}-fixture-summary.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=Path("schemas/food-v1.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--users", type=int, default=5)
    parser.add_argument("--storage-interval", type=float, default=1.0)
    args = parser.parse_args()
    if not 1 <= args.users <= 5 or args.storage_interval <= 0:
        raise ValueError("development_replay_limits")
    cases = [
        c for c in json.loads(args.inputs.read_text())["cases"] if c["split"] == "dev"
    ][: args.users]
    if len(cases) != args.users:
        raise ValueError("development_cases_required")
    args.out.mkdir(parents=True, exist_ok=False)
    ports = {"builder": port(), "ranker": port()}
    while ports["builder"] == ports["ranker"]:
        ports["ranker"] = port()
    channel_key = secrets.token_bytes(32)
    tokens = [secrets.token_urlsafe(32) for _ in range(3)]
    ctx, workers, results = multiprocessing.get_context("spawn"), [], []
    stop_event = ctx.Event()
    client = None
    try:
        for role in ("builder", "ranker"):
            worker = ctx.Process(
                target=serve,
                args=(
                    role,
                    ports,
                    str(args.out),
                    [c["case_id"] for c in cases],
                    str(args.tokenizer),
                    str(args.schema),
                    channel_key,
                    *tokens,
                    args.storage_interval,
                    stop_event,
                ),
            )
            worker.start()
            workers.append(worker)
        for role, worker in zip(("builder", "ranker"), workers):
            deadline = time.monotonic() + 30
            while True:
                if not worker.is_alive():
                    raise RuntimeError("fixture_service_exited")
                try:
                    with socket.create_connection(
                        ("127.0.0.1", ports[role]), timeout=0.2
                    ):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("fixture_service_startup")
                    time.sleep(0.1)
        client = ResearchClient(f"http://127.0.0.1:{ports['builder']}", tokens[0])
        for case in cases:
            try:
                result = client.post("/research/run", case).json()
            except Exception as exc:
                # Keep the selected case and all condition failures in the denominator.
                from bento.cascades import CONDITIONS

                result = {
                    "case_id": case["case_id"],
                    "model_mode": "fixture",
                    "errors": [type(exc).__name__],
                    "conditions": {
                        c: {"ok": False, "error": "service_failed"} for c in CONDITIONS
                    },
                }
            results.append(result)
            # Controller owns experiment results. Builder does not write plaintext reports.
            (args.out / f"case-{len(results):02d}.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )
            print(
                json.dumps(
                    {
                        "case": result["case_id"],
                        "ok": all(c["ok"] for c in result["conditions"].values()),
                        "batches": result.get("batches"),
                        "errors": result["errors"],
                    }
                ),
                flush=True,
            )
    finally:
        if client:
            client.close()
        stop_event.set()
        for worker in workers:
            worker.join(timeout=15)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=5)
    summaries = {
        role: json.loads((args.out / f"{role}-fixture-summary.json").read_text())
        for role in ("builder", "ranker")
    }
    actual, caps = Counter(), Counter()
    for summary in summaries.values():
        actual.update(summary["fixture_calls"])
    for result in results:
        if result.get("batches"):
            caps.update(stage_caps(result["batches"]))
    bound_ok = all(value <= caps[stage] for stage, value in actual.items())
    report = {
        "mode": "two_process_fixture_replay_not_TEE_or_quality_evidence",
        "separate_processes": len({p.pid for p in workers}) == 2,
        "processes_terminated": all(not p.is_alive() for p in workers),
        "process_exit_codes": [p.exitcode for p in workers],
        "cases": results,
        "fixture_calls": dict(actual),
        "stage_call_caps": dict(caps),
        "observed_calls_within_plan": bound_ok,
        "shared_storage": summaries["builder"]["shared_storage"],
        "view_ciphertext_bytes": TransportProfile.load().capacity("view")[
            "ciphertext_bytes"
        ],
        "scope": "Scripted models, ephemeral fixture keys, no attestation. Controller RPCs are unpaced local HTTP. Only Builder-to-Ranker views use the fixed-size encrypted channel. Production padded uploads are tested separately. No cloud or paid inference.",
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    from bento.eval.overheads import summarize, write_report

    write_report(summarize(report), args.out)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in {"cases", "shared_storage"}}
        )
    )
    if (
        not bound_ok
        or any(p.exitcode != 0 for p in workers)
        or len(results) != args.users
        or any(not all(c["ok"] for c in r["conditions"].values()) for r in results)
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
