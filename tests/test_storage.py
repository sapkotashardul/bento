import os
import random
from concurrent.futures import ThreadPoolExecutor

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from bento.storage import CapacityError, DirectPaddedStore, FullScanStore, IntegrityError, PathORAMStore


@pytest.mark.parametrize("kind",[PathORAMStore,DirectPaddedStore,FullScanStore])
def test_random_history_matches_dictionary(tmp_path,kind):
    store=kind(tmp_path/"disk",capacity=32,payload_bytes=128)
    truth={}
    rng=random.Random(12)
    for _ in range(500):
        i=rng.randrange(32)
        value=rng.randbytes(rng.randrange(129)) if rng.random()<.6 else None
        assert store.access(i,value)==truth.get(i,b"")
        if value is not None: truth[i]=value
        if rng.random()<.15: store.access()
    for i in range(32): assert store.access(i)==truth.get(i,b"")
    store.close()


def test_idle_and_cascade_same_budget_shape(tmp_path):
    store=PathORAMStore(tmp_path/"disk",capacity=16,payload_bytes=128)
    shapes=[]
    for ops in [[],[(0,b"one")],[(0,b"new"),(1,b"two"),(2,b"three")]]:
        store.disk.trace.clear()
        store.batch(ops,4)
        shapes.append([(op,size) for op,_,size in store.disk.trace])
    assert shapes[0]==shapes[1]==shapes[2]
    assert len(shapes[0])==4*2*(store.height+1)
    assert store.access(0)==b"new" and store.access(2)==b"three"
    store.close()


def test_tampering_and_same_bucket_replay_rejected(tmp_path):
    store=PathORAMStore(tmp_path/"disk",capacity=8,payload_bytes=64)
    old_root=store.disk.read(0)
    store.access(0,b"secret")
    store.disk.write(0,old_root)
    with pytest.raises(IntegrityError): store.access(0)
    store.close()


def test_snapshot_restores_tree_positions_and_stash(tmp_path):
    store=PathORAMStore(tmp_path/"disk",capacity=64,payload_bytes=128)
    for i in range(64): store.access(i,f"value-{i}".encode())
    key=AESGCM.generate_key(bit_length=256)
    store.checkpoint(tmp_path/"checkpoint",key)
    store.close()
    restored=PathORAMStore.restore(tmp_path/"checkpoint",key,tmp_path/"restored")
    for i in range(64): assert restored.access(i)==f"value-{i}".encode()
    restored.access(12,b"updated")
    assert restored.access(12)==b"updated"
    restored.close()


def test_reject_overflow_before_partial_batch(tmp_path):
    store=PathORAMStore(tmp_path/"disk",capacity=8,payload_bytes=8)
    with pytest.raises(CapacityError): store.batch([(0,b"ok"),(1,b"x"*9)],4)
    assert store.access(0)==b""
    assert b"ok" not in (tmp_path/"disk").read_bytes()
    store.close()


def test_concurrent_store_accesses_are_serialized(tmp_path):
    store=PathORAMStore(tmp_path/"disk",capacity=16,payload_bytes=128)
    def worker(i):
        for j in range(20): store.access(i,f"{i}-{j}".encode())
    with ThreadPoolExecutor(8) as pool: list(pool.map(worker,range(16)))
    for i in range(16): assert store.access(i)==f"{i}-19".encode()
    store.close()

def test_oram_refuses_further_access_after_partial_write(tmp_path, monkeypatch):
    store = PathORAMStore(tmp_path / "failed-tree", capacity=8, payload_bytes=64)
    def fail_write(*args):
        raise OSError("simulated disk failure")
    monkeypatch.setattr(store.disk, "write", fail_write)
    with pytest.raises(OSError):
        store.access(0, b"observation")
    with pytest.raises(IntegrityError, match="store_failed_restore_checkpoint"):
        store.access(1)
    store.close()

