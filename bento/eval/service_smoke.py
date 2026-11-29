"""Two real localhost processes with scripted models. No cloud or model inference.

All keys are temporary fixture keys distributed by this test controller. This is
not a secret-release implementation and does not demonstrate TEE attestation.
"""

from __future__ import annotations

import json
import multiprocessing
from pathlib import Path
import secrets
import socket
import tempfile
import time
from urllib.request import Request, urlopen

from bento.protocol import FrameCodec, GrantAuthority, MessageFrames


def serve(role, port, builder_port, directory, channel_key, grant_key):
    import uvicorn
    from bento.builder import Builder
    from bento.cascades import CONDITIONS
    from bento.eval.dry_run import FixtureModel
    from bento.ranker import Ranker
    from bento.schema import FeatureSchema
    from bento.services import create_builder_app, create_ranker_app, RemoteViewFetcher
    from bento.storage import PathORAMStore
    from bento.views import PrivateViewStore

    model = FixtureModel()
    schema = FeatureSchema(Path(__file__).resolve().parents[2] / "schemas/food-v1.json")
    frames = MessageFrames(FrameCodec(channel_key, b"local-smoke-only"))
    if role == "builder":
        layout = {
            ("fixture-user", name): 4
            for name in ["__memory__", "__lineage__"]
            + [f"Food:{c}" for c in CONDITIONS]
        }
        store = PrivateViewStore(
            PathORAMStore(Path(directory) / "tree", capacity=32), layout
        )
        builder = Builder(
            store, GrantAuthority(key=grant_key), model, schema, clock=lambda: 200
        )
        app = create_builder_app(
            builder,
            device_tokens={"fixture-device": "fixture-user"},
            ranker_token="fixture-ranker",
            frame_sender=frames,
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
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="error", access_log=False)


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
    builder_port, ranker_port = port(), port()
    channel_key, grant_key = secrets.token_bytes(32), secrets.token_bytes(32)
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
                "text": "The household recently grew to six people.",
                "product_title": "",
                "review_title": "Fixture",
                "rating": 0,
            }
            assert post(
                builder_port,
                "ingest",
                "fixture-device",
                {"user": "fixture-user", "observations": [observation], "as_of": 200},
            )["view_refreshed"]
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
            print(
                json.dumps(
                    {
                        "mode": "scripted_local_processes_not_TEE_or_quality_evidence",
                        "separate_processes": len({p.pid for p in workers}) == 2,
                        "response": result,
                    }
                )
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
