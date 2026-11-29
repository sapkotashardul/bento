from concurrent.futures import ThreadPoolExecutor
import time

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import pytest

from bento.protocol import FrameCodec, MessageFrames, ProtocolError
from bento.scheduling import PaddedMailbox, ScheduledViewStore, ScheduleError
from bento.storage import PathORAMStore, CapacityError
from bento.views import PrivateViewStore


def mailbox_pair():
    up, down = AESGCM.generate_key(bit_length=256), AESGCM.generate_key(bit_length=256)

    def frames(key, context):
        return MessageFrames(FrameCodec(key, context), frames=2)

    return (
        PaddedMailbox(frames(up, b"up"), frames(down, b"down")),
        PaddedMailbox(frames(down, b"down"), frames(up, b"up")),
    )


def test_real_dummy_and_reply_messages_have_equal_size_without_worker_side_effects():
    client, server = mailbox_pair()
    observed_lengths = []
    for slot in range(4):
        if slot == 1:
            client.enqueue("job", {"observation": "private source observation"})
        upload = client.send_slot(slot)
        server.receive_slot(slot, upload)
        response = server.send_slot(slot)
        client.receive_slot(slot, response)
        observed_lengths.append((len(upload), len(response)))
        # Merely receiving a request does not perform work or produce a result.
        assert client.take() is None
    assert len(set(observed_lengths)) == 1
    assert observed_lengths[0] == (8192, 8192)
    assert server.take() == ("job", {"observation": "private source observation"})
    assert server.take() is None
    server.enqueue("job", {"done": True})
    client.receive_slot(4, server.send_slot(4))
    assert client.take() == ("job", {"done": True})
    with pytest.raises(ScheduleError):
        client.send_slot(7)
    with pytest.raises(ValueError, match="capacity"):
        client.enqueue("large", {"text": "x" * 10000})


def test_mailbox_keys_separate_users():
    alice, alice_server = mailbox_pair()
    bob, _ = mailbox_pair()
    alice.enqueue("a", {"text": "alice"})
    packet = alice.send_slot(0)
    with pytest.raises(ProtocolError):
        bob.receive_slot(0, packet)
    alice_server.receive_slot(0, packet)
    assert alice_server.take()[1] == {"text": "alice"}


def test_fixed_storage_trace_includes_idle_and_rejected_writes(tmp_path):
    def trial(name, real):
        oram = PathORAMStore(tmp_path / name, capacity=4, payload_bytes=256)
        plain = PrivateViewStore(oram, {("alice", "Food"): 2, ("bob", "Food"): 2})
        scheduled = ScheduledViewStore(plain)
        if real:
            write = scheduled._submit(
                scheduled._writes, {("alice", "Food"): {"preference": "soft"}}
            )
        for slot in range(4):
            scheduled.tick(scheduled_at=slot * 30)
        if real:
            assert write.result(timeout=1) is None
            read = scheduled._submit(scheduled._reads, ("alice", "Food"))
        scheduled.tick(scheduled_at=120)
        if real:
            assert read.result(timeout=1) == {"preference": "soft"}
            oversized = scheduled._submit(
                scheduled._writes, {("alice", "Food"): {"text": "x" * 1000}}
            )
        scheduled.tick(scheduled_at=150)
        if real:
            with pytest.raises(CapacityError):
                oversized.result(timeout=1)
        trace = [
            {
                k: t[k]
                for k in (
                    "slot",
                    "kind",
                    "scheduled_at",
                    "logical_accesses",
                    "disk_io_bytes",
                )
            }
            for t in scheduled.trace
        ]
        scheduled.close()
        oram.close()
        return trace

    assert trial("idle", False) == trial("real", True)


def test_monotonic_worker_services_queue_and_stops_cleanly(tmp_path):
    oram = PathORAMStore(tmp_path / "tree", capacity=4, payload_bytes=256)
    store = ScheduledViewStore(PrivateViewStore(oram, {("u", "Food"): 1}))
    store.start(interval_seconds=0.1, max_start_lateness=0.1)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(store.write_many, {("u", "Food"): {"x": 1}}).result(timeout=3)
            assert pool.submit(store.read, "u", "Food").result(timeout=3) == {"x": 1}
        assert [t["kind"] for t in store.trace[:3]] == ["read", "write", "read"]
        times = [t["scheduled_at"] for t in store.trace]
        assert all(b - a == pytest.approx(0.1) for a, b in zip(times, times[1:]))
    finally:
        store.close()
        oram.close()
    with pytest.raises(ScheduleError):
        store.read("u", "Food")


def test_overrun_fails_pending_operations_without_catchup_burst(tmp_path, monkeypatch):
    oram = PathORAMStore(tmp_path / "tree", capacity=4, payload_bytes=256)
    plain = PrivateViewStore(oram, {("u", "Food"): 1})
    original = plain.read

    def slow_read(*args):
        time.sleep(0.06)
        return original(*args)

    monkeypatch.setattr(plain, "read", slow_read)
    store = ScheduledViewStore(plain)
    read = store._submit(store._reads, ("u", "Food"))
    write = store._submit(store._writes, {("u", "Food"): {}})
    store.start(interval_seconds=0.02, max_start_lateness=0.1)
    try:
        assert read.result(timeout=3) is None
        with pytest.raises(ScheduleError):
            write.result(timeout=3)
        assert store.failed
        assert len(store.trace) == 1
    finally:
        store.close()
        oram.close()
