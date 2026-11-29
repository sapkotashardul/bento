from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace
import threading
import time

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from fastapi.testclient import TestClient
import pytest

from bento.builder import Builder
from bento.cascades import CONDITIONS
from bento.eval.audit_transport import audit
from bento.ingress import PacedUploadClient, UploadSession, UploadWorker
from bento.protocol import GrantAuthority, ProtocolError
from bento.schema import FeatureSchema
from bento.services import create_builder_app
from bento.scheduling import ScheduleError
from bento.storage import PathORAMStore
from bento.transport import TransportProfile
from bento.views import PrivateViewStore
from test_gum import obs as memory_observation


def obs():
    return {
        **memory_observation(),
        "rating": 0,
        "review_title": "",
        "product_title": "",
    }


def keys():
    return AESGCM.generate_key(bit_length=256), AESGCM.generate_key(bit_length=256)


def test_explicit_channel_sizes_exact_capacity_and_context_binding():
    profile = TransportProfile.load()
    key, ack = keys()
    with pytest.raises(FrozenInstanceError):
        profile.upload_frames = 20
    client, server = profile.device_mailboxes(key, ack, "session")
    client.enqueue("x", {"text": "hello"})
    for slot in range(2):
        packet = client.send_slot(slot)
        assert len(packet) == 16384
        server.receive_slot(slot, packet)
        assert len(server.send_slot(slot)) == 4096
    channel = profile.channel("view", key, "session")
    payload = b"x" * channel.payload_capacity
    with pytest.raises(ProtocolError):
        channel.seal(payload + b"x")
    packet = channel.seal(payload)
    assert len(packet) == 69632
    assert profile.channel("view", key, "session").open(packet) == payload
    # Same length/key, different session or profile: still fails authentication.
    with pytest.raises(ProtocolError):
        profile.channel("view", key, "different-session").open(packet)
    with pytest.raises(ProtocolError):
        replace(profile, upload_frames=5).channel("view", key, "session").open(packet)
    with pytest.raises(ValueError):
        profile.device_mailboxes(key, key, "session")
    assert channel.codec.sent == channel.frames  # rejected overflow sent nothing


def test_view_capacity_startup_gate_uses_the_actual_transport_payload():
    profile = TransportProfile.load()
    builder = SimpleNamespace(
        target="Food",
        condition="enum_cascade",
        store=SimpleNamespace(
            chunk_bytes=4068,
            records={("u", "Food:enum_cascade"): {"addresses": list(range(16))}},
        ),
    )
    key, _ = keys()
    with pytest.raises(ValueError, match="view_transport_capacity"):
        create_builder_app(
            builder,
            device_tokens={"token": "u"},
            ranker_token="ranker",
            frame_sender=replace(profile, view_frames=16).channel("view", key, "s"),
        )
    create_builder_app(
        builder,
        device_tokens={"token": "u"},
        ranker_token="ranker",
        frame_sender=profile.channel("view", key, "s"),
    )


def test_audit_uses_development_inputs_and_reports_overflow_without_resize():
    profile = TransportProfile.load()
    observation = {**obs(), "text": "x" * 7000}
    inputs = {
        "cases": [
            {"split": "dev", "source_observations": [observation], "cutoff": 200},
            {"split": "eval", "source_observations": [{"invalid": "not inspected"}]},
        ]
    }
    report = audit(inputs, lambda s: len(s) // 4, profile)
    assert report["users"] == report["batches"] == 1
    assert report["all_fit"]
    small = audit(inputs, lambda s: len(s) // 4, replace(profile, upload_frames=1))
    assert small["all_fit"] and small["batches_requiring_multiple_slots"] == 1
    assert small["channels"]["upload"]["ciphertext_bytes"] == 4096
    bounded = audit(
        inputs, lambda s: len(s) // 4, replace(profile, max_message_bytes=4096)
    )
    assert not bounded["all_fit"] and bounded["upload_overflow_batches"] == 1
    assert bounded["discarded_batches"] == 0 and bounded["batches"] == 1


def test_full_reply_queue_only_closes_its_own_user_session():
    profile = TransportProfile.load()
    alice_client, alice_server = profile.device_mailboxes(*keys(), "alice")
    bob_client, bob_server = profile.device_mailboxes(*keys(), "bob")
    alice_server = type(alice_server)(
        alice_server.sender,
        alice_server.receiver,
        queue_capacity=1,
        max_message_bytes=profile.max_message_bytes,
    )
    alice_server.enqueue("undelivered", {"status": "committed"})
    sessions = {
        "alice": UploadSession("alice", alice_server),
        "bob": UploadSession("bob", bob_server),
    }
    worker = UploadWorker(SimpleNamespace(ingest=lambda *a, **kw: None), sessions)
    for client, server in ((alice_client, alice_server), (bob_client, bob_server)):
        client.enqueue("new", {"observations": [obs()], "as_of": 200})
        server.receive_slot(0, client.send_slot(0))
    worker.process_one(sessions["alice"])
    worker.process_one(sessions["bob"])
    assert sessions["alice"].failed and not sessions["bob"].failed
    assert worker.failed is None
    bob_client.receive_slot(0, bob_server.send_slot(0))
    assert bob_client.take() == ("new", {"status": "committed"})


def test_padded_http_does_not_wait_for_model_and_binds_user_outside_body(tmp_path):
    entered, release = threading.Event(), threading.Event()

    class BlockingModel:
        def __init__(self):
            self.calls = 0

        def complete(self, stage, payload):
            assert stage == "propose"
            self.calls += 1
            entered.set()
            assert release.wait(5)
            return {"propositions": []}

    model = BlockingModel()
    schema = FeatureSchema(Path(__file__).parents[1] / "schema.dev.json")
    layout = {
        ("u", name): 4
        for name in ["__memory__", "__lineage__"] + [f"Food:{c}" for c in CONDITIONS]
    }
    store = PrivateViewStore(
        PathORAMStore(tmp_path / "tree", capacity=32, payload_bytes=512), layout
    )
    builder = Builder(store, GrantAuthority(), model, schema)
    profile = TransportProfile.load()
    up, down = keys()
    client, server = profile.device_mailboxes(up, down, "test-device")
    session = UploadSession("u", server)
    app = create_builder_app(
        builder,
        device_tokens={"device": "u"},
        ranker_token="ranker",
        frame_sender=profile.channel("view", keys()[0], "test-view"),
        upload_sessions={"u": session},
    )
    try:
        with TestClient(app) as http:
            assert http.post("/ingest", json={}).status_code == 404
            assert http.post("/exchange/0", content=b"x").status_code == 401
            assert (
                http.post(
                    "/exchange/0",
                    content=b"x" * 16385,
                    headers={"Authorization": "Bearer device"},
                ).status_code
                == 413
            )
            uploader = PacedUploadClient(
                "http://testserver", "device", client, client=http
            )
            with pytest.raises(ValueError, match="capacity"):
                client.enqueue(
                    "too-large", {"text": "x" * (profile.max_message_bytes + 1)}
                )
            assert client.last_send_slot == -1
            client.enqueue("one", {"observations": [obs()], "as_of": 200})
            with ThreadPoolExecutor(max_workers=1) as pool:
                try:
                    pool.submit(uploader.exchange, 0).result(timeout=2)
                    assert entered.wait(2)
                    assert client.take() is None
                    # Dummy exchange completes while model inference is blocked.
                    pool.submit(uploader.exchange, 1).result(timeout=2)
                    assert client.take() is None
                finally:
                    release.set()

            def receive_result(start):
                for slot in range(start, start + 100):
                    uploader.exchange(slot)
                    result = client.take()
                    if result is not None:
                        return slot + 1, result
                    time.sleep(0.01)
                pytest.fail("missing queued acknowledgement")

            slot, result = receive_result(2)
            assert result == ("one", {"status": "committed"})
            client.enqueue(
                "other-user", {"user": "victim", "observations": [obs()], "as_of": 200}
            )
            slot, result = receive_result(slot)
            assert result == ("other-user", {"status": "rejected"})
            client.enqueue("one", {"observations": [obs()], "as_of": 200})
            slot, result = receive_result(slot)
            assert result == ("one", {"status": "rejected"})
            assert model.calls == 1 and set(builder.memory) == {"u"}
            assert {(r["upload_bytes"], r["reply_bytes"]) for r in uploader.trace} == {
                (16384, 4096)
            }
            with pytest.raises(Exception):
                uploader.exchange(slot + 1)
            assert uploader.failed
    finally:
        release.set()
        store.oram.close()


@pytest.mark.parametrize("overrun", [False, True])
def test_upload_clock_has_fixed_duration_and_no_catchup(overrun, monkeypatch):
    class Clock:
        now = 0.0

        def monotonic(self):
            return self.now

        def sleep(self, seconds):
            self.now += seconds

    clock = Clock()
    monkeypatch.setattr("bento.ingress.time", clock)
    client, server = TransportProfile.load().device_mailboxes(*keys(), "clock-test")

    class HTTP:
        def post(self, url, *, content, headers):
            slot = int(url.rsplit("/", 1)[1])
            server.receive_slot(slot, content)
            if overrun:
                clock.now += 0.2
            return SimpleNamespace(
                content=server.send_slot(slot), raise_for_status=lambda: None
            )

    uploader = PacedUploadClient("http://testserver", "token", client, client=HTTP())
    if overrun:
        with pytest.raises(ScheduleError, match="overrun"):
            uploader.run(slots=4, interval_seconds=0.1)
        assert uploader.failed and len(uploader.trace) == 1
    else:
        uploader.run(slots=4, interval_seconds=0.1)
        assert len(uploader.trace) == 4  # no real messages; still runs all slots
        assert [r["scheduled_at"] for r in uploader.trace] == pytest.approx(
            [0.1, 0.2, 0.3, 0.4]
        )
