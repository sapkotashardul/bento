from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from fastapi.testclient import TestClient
import pytest

from bento.builder import Builder
from bento.cascades import CONDITIONS
from bento.inference import ScriptedModel
from bento.protocol import FrameCodec, GrantAuthority, MessageFrames, ProtocolError
from bento.ranker import Ranker
from bento.schema import FeatureSchema
from bento.services import RemoteViewFetcher, create_builder_app, create_ranker_app
from bento.storage import PathORAMStore
from bento.views import PrivateViewStore
from test_gum import obs, prop


def test_two_service_authorization_encrypted_view_and_rank_last(tmp_path):
    schema = FeatureSchema(Path(__file__).resolve().parents[1] / "schema.dev.json")
    layout = {
        ("u", name): 4
        for name in ["__memory__", "__lineage__"] + [f"Food:{c}" for c in CONDITIONS]
    }
    store = PrivateViewStore(
        PathORAMStore(tmp_path / "tree", capacity=32, payload_bytes=512), layout
    )
    authority = GrantAuthority()
    builder_model = ScriptedModel(
        [
            ("propose", {"propositions": [prop()]}),
            (
                "enum",
                {
                    "entries": [
                        {
                            "feature": "texture.crunchy",
                            "action": "RANK_LAST",
                            "parents": ["p000000"],
                        }
                    ]
                },
            ),
            (
                "cascade",
                {"entries": [{"text": "Prefer soft food", "parents": ["p000000"]}]},
            ),
            (
                "audit",
                {
                    "allow": True,
                    "reason": "broad preference",
                    "inferred_other_domain_facts": [],
                },
            ),
        ]
    )
    builder = Builder(store, authority, builder_model, schema, clock=lambda: 200)
    key = AESGCM.generate_key(bit_length=256)
    sender = MessageFrames(FrameCodec(key, b"view"), frames=2)
    receiver = MessageFrames(FrameCodec(key, b"view"), frames=2)
    with pytest.raises(ValueError, match="view_transport_capacity"):
        create_builder_app(
            builder,
            device_tokens={"device": "u"},
            ranker_token="ranker",
            frame_sender=MessageFrames(
                FrameCodec(key, b"small", frame_bytes=256), frames=1
            ),
        )
    builder_app = create_builder_app(
        builder,
        device_tokens={"device": "u"},
        ranker_token="ranker",
        frame_sender=sender,
    )
    with TestClient(builder_app) as backend:
        assert (
            backend.post(
                "/ingest", json={"user": "u", "observations": [obs()], "as_of": 200}
            ).status_code
            == 401
        )
        assert (
            backend.post(
                "/ingest",
                json={"user": "u", "observations": [obs()], "as_of": 200},
                headers={"Authorization": "Bearer device"},
            ).status_code
            == 200
        )
        fetch = RemoteViewFetcher(
            "http://testserver", "ranker", receiver, client=backend
        )
        features = {str(i): (["texture.crunchy"] if i == 0 else []) for i in range(6)}
        model = ScriptedModel(
            [("features", {"features": features}), ("rank", {"order": list(features)})]
        )
        ranker = Ranker(model, fetch)
        rank_app = create_ranker_app(
            ranker, app_tokens={"app": "food-app"}, schema=schema
        )
        candidates = [
            {"id": str(i), "title": f"Item {i}", "description": "Public description"}
            for i in range(6)
        ]
        request = {
            "user": "u",
            "grant": authority.issue("u", "food-app", "Food"),
            "candidates": candidates,
            "task": "Rank lunch",
        }
        with TestClient(rank_app) as client:
            response = client.post(
                "/rank", json=request, headers={"Authorization": "Bearer app"}
            )
            assert response.json() == {"ids": ["1", "2", "3", "4", "5"]}
            assert "jaw" not in response.text.casefold()
        assert "Temporary jaw recovery" not in str(model.calls)
        with pytest.raises(Exception):
            fetch(user="u", app="other-app", grant=request["grant"])
        assert backend.post("/experiment_view").status_code == 404
        assert backend.post("/research/view").status_code == 404
        assert backend.post("/research/run").status_code == 404
    store.oram.close()


def test_message_frames_fixed_size_and_replay():
    key = AESGCM.generate_key(bit_length=256)
    sender = MessageFrames(FrameCodec(key, b"test"), frames=3)
    receiver = MessageFrames(FrameCodec(key, b"test"), frames=3)
    short = sender.seal(b"a")
    long = sender.seal(b"b" * 9000)
    assert len(short) == len(long) == 3 * 4096
    assert receiver.open(short) == b"a"
    assert receiver.open(long) == b"b" * 9000
    with pytest.raises(ProtocolError):
        receiver.open(long)


def test_ranking_reads_last_committed_view_during_update(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    entered, release = threading.Event(), threading.Event()

    class BlockingProposer:
        def complete(self, stage, payload):
            assert stage == "propose"
            entered.set()
            assert release.wait(5)
            return {"propositions": []}

    schema = FeatureSchema(Path(__file__).resolve().parents[1] / "schema.dev.json")
    layout = {
        ("u", name): 4
        for name in ["__memory__", "__lineage__"] + [f"Food:{c}" for c in CONDITIONS]
    }
    store = PrivateViewStore(
        PathORAMStore(tmp_path / "tree", capacity=32, payload_bytes=512), layout
    )
    authority = GrantAuthority()
    builder = Builder(store, authority, BlockingProposer(), schema, clock=lambda: 200)
    builder.refresh("u", 100)
    grant = authority.issue("u", "app", "Food")
    old = builder.fetch(user="u", app="app", grant=grant)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            update = pool.submit(builder.ingest, "u", [obs()], refresh=False)
            try:
                assert entered.wait(3)
                read = pool.submit(builder.fetch, user="u", app="app", grant=grant)
                assert read.result(timeout=2) == old
            finally:
                release.set()
            update.result(timeout=3)
        with pytest.raises(ProtocolError, match="view_requires_refresh"):
            builder.fetch(user="u", app="app", grant=grant)
    finally:
        release.set()
        store.oram.close()
