import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from bento.storage import PathORAMStore, CapacityError, IntegrityError
from bento.views import PrivateViewStore


def test_view_store_padding_recovery_and_cross_view_binding(tmp_path):
    oram = PathORAMStore(tmp_path / "tree", capacity=8, payload_bytes=256)
    store = PrivateViewStore(oram, {("u", "Food"): 2, ("u", "Health"): 3})
    start = oram.accesses
    store.write_many({("u", "Food"): {"text": "soup"}})
    assert oram.accesses - start == 5
    start = oram.accesses
    assert store.read("u", "Food") == {"text": "soup"}
    assert oram.accesses - start == 3
    with pytest.raises(CapacityError):
        store.write_many({("u", "Food"): {"text": "x" * 1000}})
    assert store.read("u", "Food") == {"text": "soup"}
    key = AESGCM.generate_key(bit_length=256)
    store.checkpoint(tmp_path / "snapshot", key)
    restored = PrivateViewStore.restore(
        tmp_path / "snapshot", key, tmp_path / "newtree"
    )
    assert restored.read("u", "Food") == {"text": "soup"}
    assert b"soup" not in (tmp_path / "tree").read_bytes()
    store.write_many({("u", "Health"): {"text": "private diagnosis"}})
    food = store.records[("u", "Food")]["addresses"][0]
    health = store.records[("u", "Health")]["addresses"][0]
    oram.access(food, oram.access(health))
    with pytest.raises(IntegrityError, match="view_authentication"):
        store.read("u", "Food")
    with pytest.raises(IntegrityError, match="view_store_failed"):
        store.read("u", "Health")
    oram.close()
    restored.oram.close()


def test_write_budget_is_fixed_per_user_not_total_users(tmp_path):
    oram = PathORAMStore(tmp_path / "tree", capacity=8, payload_bytes=256)
    store = PrivateViewStore(
        oram, {("a", "Food"): 2, ("a", "Health"): 2, ("b", "Food"): 1}
    )
    for user in ("a", "b"):
        start = oram.accesses
        store.write_many({(user, "Food"): {"text": "soup"}})
        assert oram.accesses - start == 4
    start = oram.accesses
    with pytest.raises(ValueError, match="one_user_per_view_update"):
        store.write_many({("a", "Food"): {}, ("b", "Food"): {}})
    assert oram.accesses == start
    oram.close()
