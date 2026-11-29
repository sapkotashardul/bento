from concurrent.futures import ThreadPoolExecutor
import random

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import pytest

from bento.storage import (
    CapacityError,
    DirectPaddedStore,
    FullScanStore,
    IntegrityError,
    PathORAMStore,
)


@pytest.mark.parametrize("store_cls", [PathORAMStore, DirectPaddedStore, FullScanStore])
def test_random_history_matches_dictionary(tmp_path, store_cls):
    store = store_cls(tmp_path / "disk", capacity=32, payload_bytes=128)
    expected: dict[int, bytes] = {}
    rng = random.Random(12)

    for _ in range(500):
        address = rng.randrange(32)
        value = rng.randbytes(rng.randrange(129)) if rng.random() < 0.6 else None
        assert store.access(address, value) == expected.get(address, b"")
        if value is not None:
            expected[address] = value
        if rng.random() < 0.15:
            store.access()

    for address in range(32):
        assert store.access(address) == expected.get(address, b"")
    store.close()


def test_idle_and_cascade_same_budget_shape(tmp_path):
    store = PathORAMStore(tmp_path / "disk", capacity=16, payload_bytes=128)
    shapes = []
    batches = [
        [],
        [(0, b"one")],
        [(0, b"new"), (1, b"two"), (2, b"three")],
    ]
    for ops in batches:
        store.disk.trace.clear()
        store.batch(ops, budget=4)
        shapes.append([(op, size) for op, _, size in store.disk.trace])

    assert shapes[0] == shapes[1] == shapes[2]
    assert len(shapes[0]) == 4 * 2 * (store.height + 1)
    assert store.access(0) == b"new"
    assert store.access(2) == b"three"
    store.close()


def test_tampering_and_same_bucket_replay_rejected(tmp_path):
    store = PathORAMStore(tmp_path / "disk", capacity=8, payload_bytes=64)
    old_root = store.disk.read(0)
    store.access(0, b"secret")
    store.disk.write(0, old_root)
    with pytest.raises(IntegrityError):
        store.access(0)
    store.close()


def test_snapshot_restores_tree_positions_and_stash(tmp_path):
    store = PathORAMStore(tmp_path / "disk", capacity=64, payload_bytes=128)
    for address in range(64):
        store.access(address, f"value-{address}".encode())

    key = AESGCM.generate_key(bit_length=256)
    checkpoint_path = tmp_path / "checkpoint"
    store.checkpoint(checkpoint_path, key)
    store.close()

    restored = PathORAMStore.restore(checkpoint_path, key, tmp_path / "restored")
    for address in range(64):
        assert restored.access(address) == f"value-{address}".encode()
    restored.access(12, b"updated")
    assert restored.access(12) == b"updated"
    restored.close()


def test_reject_overflow_before_partial_batch(tmp_path):
    store = PathORAMStore(tmp_path / "disk", capacity=8, payload_bytes=8)
    before = (tmp_path / "disk").read_bytes()
    accesses = store.accesses
    with pytest.raises(CapacityError):
        store.batch([(0, b"ok"), (1, b"x" * 9)], budget=4)
    assert (tmp_path / "disk").read_bytes() == before
    assert store.accesses == accesses
    assert store.access(0) == b""
    store.close()


def test_concurrent_store_accesses_are_serialized(tmp_path):
    store = PathORAMStore(tmp_path / "disk", capacity=16, payload_bytes=128)

    def worker(address: int) -> None:
        for step in range(20):
            store.access(address, f"{address}-{step}".encode())

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(16)))

    for address in range(16):
        assert store.access(address) == f"{address}-19".encode()
    store.close()


def test_oram_refuses_further_access_after_partial_write(tmp_path, monkeypatch):
    store = PathORAMStore(tmp_path / "failed-tree", capacity=8, payload_bytes=64)

    def fail_write(*_args):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(store.disk, "write", fail_write)
    with pytest.raises(OSError):
        store.access(0, b"observation")
    with pytest.raises(IntegrityError, match="store_failed_restore_checkpoint"):
        store.access(1)
    store.close()
