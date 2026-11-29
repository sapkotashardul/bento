"""Two real localhost processes with scripted models. No cloud or model inference.

All keys are temporary fixture keys distributed by this test controller. This is
not a secret-release implementation and does not demonstrate TEE attestation.
"""

from __future__ import annotations

import json
import argparse
import multiprocessing
from pathlib import Path
import secrets
import socket
import tempfile
import time
from urllib.request import Request, urlopen

from bento.protocol import GrantAuthority
from bento.ingress import PacedUploadClient, UploadSession
from bento.transport import TransportProfile


def serve(
    role, port, builder_port, directory, channel_key, grant_key, upload_key, ack_key
):
    import uvicorn
    from bento.eval.dry_run import FixtureModel
    from bento.eval.runtime import SharedRuntime
    from bento.ranker import Ranker
    from bento.schema import FeatureSchema
    from bento.services import create_builder_app, create_ranker_app, RemoteViewFetcher

    model = FixtureModel()
    schema = FeatureSchema(Path(__file__).resolve().parents[2] / "schemas/food-v1.json")
    profile = TransportProfile.load()
    frames = profile.channel("view", channel_key, "local-smoke-view")
    runtime = None
    if role == "builder":
        runtime = SharedRuntime(
            ["fixture-user"],
            path=Path(directory) / "tree",
            model=model,
            schema=schema,
            storage_interval=0.5,
        )
        builder = runtime.builder
        builder.authority = GrantAuthority(key=grant_key)
        builder.clock = lambda: 200
        _, mailbox = profile.device_mailboxes(upload_key, ack_key, "local-smoke-device")
        app = create_builder_app(
            builder,
            device_tokens={"fixture-device": "fixture-user"},
            ranker_token="fixture-ranker",
            frame_sender=frames,
            upload_sessions={"fixture-user": UploadSession("fixture-user", mailbox)},
        )
    else:
        fetch = RemoteViewFetcher(
            f"http://127.0.0.1:{builder_port}", "fixture-ranker", frames
        )
        app = create_ranker_app(
            Ranker(model, fetch),
            app_tokens={"fixture-app-token": "fixture-app"},
            schema=schema,
        )
    try:
        uvicorn.run(
            app, host="127.0.0.1", port=port, log_level="error", access_log=False
        )
    finally:
        if runtime:
            runtime.close()


def port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def post(port, route, token, payload):
    request = Request(
        f"http://127.0.0.1:{port}/{route}",
        method="POST",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
    )
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    builder_port, ranker_port = port(), port()
    channel_key, grant_key = secrets.token_bytes(32), secrets.token_bytes(32)
    upload_key, ack_key = secrets.token_bytes(32), secrets.token_bytes(32)
    ctx = multiprocessing.get_context("spawn")
    workers = []
    with tempfile.TemporaryDirectory(prefix="bento-service-fixture-") as directory:
        try:
            for role, number in (("builder", builder_port), ("ranker", ranker_port)):
                worker = ctx.Process(
                    target=serve,
                    args=(
                        role,
                        number,
                        builder_port,
                        directory,
                        channel_key,
                        grant_key if role == "builder" else None,
                        upload_key if role == "builder" else None,
                        ack_key if role == "builder" else None,
                    ),
                )
                worker.start()
                workers.append(worker)
            for number, worker in zip((builder_port, ranker_port), workers):
                deadline = time.monotonic() + 20
                while True:
                    if not worker.is_alive():
                        raise RuntimeError("service_exited")
                    try:
                        with socket.create_connection(
                            ("127.0.0.1", number), timeout=0.2
                        ):
                            break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("service_startup")
                        time.sleep(0.1)
            observation = {
                "id": "o0",
                "timestamp": 100,
                "text": "The household recently grew to six people and prefers bulk staples. "
                * 800,
                "product_title": "",
                "review_title": "Fixture",
                "rating": 0,
            }
            profile = TransportProfile.load()
            mailbox, _ = profile.device_mailboxes(
                upload_key, ack_key, "local-smoke-device"
            )
            uploader = PacedUploadClient(
                f"http://127.0.0.1:{builder_port}", "fixture-device", mailbox
            )
            uploader.enqueue(
                "fixture-update", {"observations": [observation], "as_of": 200}
            )
            try:
                uploader.run(slots=20, interval_seconds=0.5)
                assert uploader.collect_acknowledgements() == [
                    {"id": "fixture-update", "status": "committed"}
                ]
                assert uploader.pending_uploads() == []
                assert {
                    (r["upload_bytes"], r["reply_bytes"]) for r in uploader.trace
                } == {(16384, 4096)}
            finally:
                uploader.close()
            grant = GrantAuthority(key=grant_key).issue(
                "fixture-user", "fixture-app", "Food"
            )
            result = post(
                ranker_port,
                "rank",
                "fixture-app-token",
                {
                    "user": "fixture-user",
                    "grant": grant,
                    "task": "Rank dinner kits",
                    "candidates": [
                        {
                            "id": str(i),
                            "title": f"Fixture {i}",
                            "description": "Fictional meal",
                        }
                        for i in range(6)
                    ],
                    "top_k": 5,
                },
            )
            assert result == {"ids": ["0", "1", "2", "3", "4"]}
            report = {
                "mode": "scripted_local_processes_not_TEE_or_quality_evidence",
                "separate_processes": len({p.pid for p in workers}) == 2,
                "response": result,
                "transport_profile_sha256": profile.digest,
                "upload_schedule": uploader.trace,
                "view_response_bytes": profile.capacity("view")["ciphertext_bytes"],
                "storage_interval_seconds": 0.5,
                "observation_text_bytes": len(observation["text"].encode()),
                "scope": "Fixed application payload sizes and paced client requests. HTTP/TLS overhead, server response timing, GPU activity, and anonymity are not covered. Fixture keys bypass attestation only in this local smoke test.",
            }
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                with args.out.open("x") as stream:
                    stream.write(json.dumps(report, indent=2) + "\n")
            print(
                json.dumps({k: v for k, v in report.items() if k != "upload_schedule"})
            )
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
                worker.join(timeout=5)
                if worker.is_alive():
                    worker.kill()
                    worker.join(timeout=5)


if __name__ == "__main__":
    main()
