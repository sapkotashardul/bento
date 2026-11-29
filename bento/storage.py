"""Disk-backed Path ORAM store and encrypted storage baselines."""
from __future__ import annotations

import base64
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import secrets
import struct
import threading

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

DEFAULT_PAYLOAD_BYTES = 4096

class IntegrityError(Exception):
    """Raised when disk contents fail authentication or structural checks."""


class CapacityError(Exception):
    """Raised when a payload, stash, or access budget exceeds configured bounds."""


class CloudDisk:
    """External fixed-size bucket file recording physical I/O metadata."""

    def __init__(self, path, buckets: int, bucket_bytes: int, *, create: bool = True):
        self.path = Path(path)
        self.buckets = buckets
        self.bucket_bytes = bucket_bytes
        self.path.parent.mkdir(parents=True, exist_ok=True)

        flags = os.O_RDWR | (os.O_CREAT | os.O_EXCL if create else 0)
        self.fd = os.open(self.path, flags, 0o600)
        if create:
            os.ftruncate(self.fd, buckets * bucket_bytes)
        elif os.fstat(self.fd).st_size != buckets * bucket_bytes:
            os.close(self.fd)
            raise IntegrityError("disk_size")
        self.trace: list[tuple[str, int, int]] = []

    def read(self, index: int) -> bytes:
        if not 0 <= index < self.buckets:
            raise ValueError("bucket_index")
        value = os.pread(self.fd, self.bucket_bytes, index * self.bucket_bytes)
        self.trace.append(("read", index, len(value)))
        if len(value) != self.bucket_bytes:
            raise IntegrityError("short_read")
        return value

    def write(self, index: int, value: bytes) -> None:
        if not 0 <= index < self.buckets or len(value) != self.bucket_bytes:
            raise ValueError("bucket_write")
        offset = index * self.bucket_bytes
        written = 0
        while written < len(value):
            n = os.pwrite(self.fd, value[written:], offset + written)
            if n <= 0:
                raise OSError("short_write")
            written += n
        self.trace.append(("write", index, len(value)))

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class PathORAMStore:
    """Binary-tree Path ORAM holding N logical blocks plus one dummy slot.

    Buckets are authenticated under a single store-wide AES-GCM-256 key with
    per-bucket generation counters (preventing single-bucket replay). Per-view
    key separation lives in the higher-level view layer, and whole-checkpoint
    rollback protection requires an external freshness anchor.
    """

    header = struct.Struct(">qqI")  # (logical_id, assigned_leaf, payload_length)

    def __init__(
        self,
        path,
        capacity: int = 64,
        payload_bytes: int = DEFAULT_PAYLOAD_BYTES,
        bucket_slots: int = 5,
        stash_limit: int = 128,
    ):
        if capacity < 1 or payload_bytes < 1 or bucket_slots < 1 or stash_limit < 1:
            raise ValueError("store_parameters")
        self.capacity = capacity
        self.payload_bytes = payload_bytes
        self.z = bucket_slots
        self.stash_limit = stash_limit
        self.height = math.ceil(math.log2(capacity + 1))
        self.leaves = 1 << self.height
        self.slot_bytes = self.header.size + payload_bytes

        self.store_id = secrets.token_bytes(16)
        self.key = AESGCM.generate_key(bit_length=256)
        self.aead = AESGCM(self.key)
        self.positions = [secrets.randbelow(self.leaves) for _ in range(capacity + 1)]
        self.stash: dict[int, tuple[int, bytes]] = {}
        self.generations = [0] * (2 * self.leaves - 1)

        self.lock = threading.RLock()
        self.failed = False
        self.accesses = 0
        self.max_stash = 0

        bucket_bytes = self.z * self.slot_bytes + 28  # 12B nonce + 16B GCM tag
        self.disk = CloudDisk(path, len(self.generations), bucket_bytes)
        for node in range(len(self.generations)):
            self._write_bucket(node, [])
        self.disk.trace.clear()

    def _path(self, leaf: int) -> list[int]:
        node = self.leaves - 1 + leaf
        nodes = [node]
        while node:
            node = (node - 1) // 2
            nodes.append(node)
        return nodes[::-1]

    def _aad(self, node: int) -> bytes:
        return self.store_id + struct.pack(">QQ", node, self.generations[node])

    def _write_bucket(self, node: int, entries: list[tuple[int, int, bytes]]) -> None:
        plain = bytearray()
        for ident, leaf, value in entries:
            plain.extend(self.header.pack(ident, leaf, len(value)))
            plain.extend(value.ljust(self.payload_bytes, b"\0"))
        for _ in range(self.z - len(entries)):
            plain.extend(self.header.pack(-1, -1, 0))
            plain.extend(b"\0" * self.payload_bytes)
        self.generations[node] += 1
        nonce = secrets.token_bytes(12)
        ciphertext = self.aead.encrypt(nonce, bytes(plain), self._aad(node))
        self.disk.write(node, nonce + ciphertext)

    def _read_bucket(self, node: int) -> list[tuple[int, int, bytes]]:
        data = self.disk.read(node)
        try:
            plain = self.aead.decrypt(data[:12], data[12:], self._aad(node))
        except InvalidTag as exc:
            raise IntegrityError("bucket_authentication") from exc

        entries = []
        for offset in range(0, len(plain), self.slot_bytes):
            ident, leaf, size = self.header.unpack_from(plain, offset)
            if ident == -1:
                continue
            if not (0 <= ident <= self.capacity and 0 <= leaf < self.leaves and 0 <= size <= self.payload_bytes):
                raise IntegrityError("block_format")
            start = offset + self.header.size
            entries.append((ident, leaf, plain[start : start + size]))
        return entries

    @contextmanager
    def _healthy_operation(self):
        with self.lock:
            if self.failed:
                raise IntegrityError("store_failed_restore_checkpoint")
            try:
                yield
            except (OSError, IntegrityError, CapacityError):
                # Fail-stop so subsequent calls cannot run against torn state.
                self.failed = True
                raise

    def access(self, address: int | None = None, value: bytes | None = None) -> bytes | None:
        """Read or write a logical block; address=None performs a dummy access."""
        ident = self.capacity if address is None else address
        if type(ident) is not int or not 0 <= ident <= self.capacity or address == self.capacity:
            raise ValueError("logical_address")
        if value is not None and (type(value) is not bytes or len(value) > self.payload_bytes):
            raise CapacityError("payload_overflow")

        with self._healthy_operation():
            path = self._path(self.positions[ident])
            for node in path:
                for block, leaf, data in self._read_bucket(node):
                    if block in self.stash or self.positions[block] != leaf:
                        raise IntegrityError("duplicate_or_misplaced_record")
                    self.stash[block] = (leaf, data)

            previous = self.stash.get(ident, (0, b""))[1]
            new_leaf = secrets.randbelow(self.leaves)
            self.positions[ident] = new_leaf
            self.stash[ident] = (new_leaf, previous if value is None else value)

            for level in range(self.height, -1, -1):
                node = path[level]
                chosen = [
                    block
                    for block, (assigned, _) in self.stash.items()
                    if self._path(assigned)[level] == node
                ][: self.z]
                entries = [(block, *self.stash.pop(block)) for block in chosen]
                self._write_bucket(node, entries)

            self.accesses += 1
            self.max_stash = max(self.max_stash, len(self.stash))
            if len(self.stash) > self.stash_limit:
                raise CapacityError("stash_overflow_fail_stop")
            return previous if address is not None else None

    def batch(self, operations, budget: int) -> list[bytes | None]:
        """Execute operations padded with dummy accesses up to a fixed budget."""
        operations = list(operations)
        if type(budget) is not int or budget < len(operations) or budget < 1:
            raise CapacityError("access_budget")
        for address, value in operations:
            if type(address) is not int or not 0 <= address < self.capacity:
                raise ValueError("logical_address")
            if value is not None and (type(value) is not bytes or len(value) > self.payload_bytes):
                raise CapacityError("payload_overflow")

        with self.lock:
            values = [self.access(address, value) for address, value in operations]
            for _ in range(budget - len(operations)):
                self.access()
            return values

    def checkpoint(self, path, checkpoint_key: bytes) -> None:
        """Write an authenticated snapshot of the tree, position map, stash, and keys."""
        with self._healthy_operation():
            os.fsync(self.disk.fd)
            tree = os.pread(self.disk.fd, self.disk.buckets * self.disk.bucket_bytes, 0)
            state = {
                "capacity": self.capacity,
                "payload_bytes": self.payload_bytes,
                "z": self.z,
                "stash_limit": self.stash_limit,
                "positions": self.positions,
                "generations": self.generations,
                "key": self.key.hex(),
                "store_id": self.store_id.hex(),
                "stash": {
                    str(block): [leaf, base64.b64encode(data).decode()]
                    for block, (leaf, data) in self.stash.items()
                },
                "tree": base64.b64encode(tree).decode(),
                "accesses": self.accesses,
                "max_stash": self.max_stash,
            }
            nonce = secrets.token_bytes(12)
            payload = nonce + AESGCM(checkpoint_key).encrypt(
                nonce, json.dumps(state).encode(), b"bento-checkpoint-v1"
            )
            dest = Path(path)
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            with open(tmp, "wb") as out:
                os.chmod(tmp, 0o600)
                out.write(payload)
                out.flush()
                os.fsync(out.fileno())
            tmp.replace(dest)

    @classmethod
    def restore(cls, checkpoint, checkpoint_key: bytes, new_disk_path) -> PathORAMStore:
        raw = Path(checkpoint).read_bytes()
        try:
            plain = AESGCM(checkpoint_key).decrypt(raw[:12], raw[12:], b"bento-checkpoint-v1")
            state = json.loads(plain)
        except (InvalidTag, ValueError) as exc:
            raise IntegrityError("checkpoint_authentication") from exc

        store = cls(
            new_disk_path,
            state["capacity"],
            state["payload_bytes"],
            state["z"],
            state["stash_limit"],
        )
        store.key = bytes.fromhex(state["key"])
        store.aead = AESGCM(store.key)
        store.store_id = bytes.fromhex(state["store_id"])
        store.positions = state["positions"]
        store.generations = state["generations"]
        store.stash = {
            int(block): (leaf, base64.b64decode(encoded))
            for block, (leaf, encoded) in state["stash"].items()
        }

        tree = base64.b64decode(state["tree"])
        if len(tree) != store.disk.buckets * store.disk.bucket_bytes:
            raise IntegrityError("checkpoint_tree_size")
        for node in range(store.disk.buckets):
            start = node * store.disk.bucket_bytes
            store.disk.write(node, tree[start : start + store.disk.bucket_bytes])
        store.accesses = state["accesses"]
        store.max_stash = state["max_stash"]
        store.disk.trace.clear()
        return store

    def close(self) -> None:
        self.disk.close()


class DirectPaddedStore:
    """Fixed-size AES-GCM record store without access-pattern hiding."""

    def __init__(self, path, capacity: int = 64, payload_bytes: int = 4096, *, full_scan: bool = False):
        self.capacity = capacity
        self.payload_bytes = payload_bytes
        self.full_scan = full_scan
        self.key = AESGCM.generate_key(bit_length=256)
        self.aead = AESGCM(self.key)
        self.disk = CloudDisk(path, capacity + 1, payload_bytes + 4 + 28)
        self.lock = threading.RLock()
        for index in range(capacity + 1):
            self._write(index, b"")
        self.disk.trace.clear()

    def _write(self, index: int, value: bytes) -> None:
        nonce = secrets.token_bytes(12)
        plain = struct.pack(">I", len(value)) + value.ljust(self.payload_bytes, b"\0")
        aad = struct.pack(">Q", index)
        self.disk.write(index, nonce + self.aead.encrypt(nonce, plain, aad))

    def _read(self, index: int) -> bytes:
        data = self.disk.read(index)
        try:
            plain = self.aead.decrypt(data[:12], data[12:], struct.pack(">Q", index))
        except InvalidTag as exc:
            raise IntegrityError("direct_authentication") from exc
        size = struct.unpack_from(">I", plain)[0]
        if size > self.payload_bytes:
            raise IntegrityError("direct_length")
        return plain[4 : 4 + size]

    def access(self, address: int | None = None, value: bytes | None = None) -> bytes | None:
        index = self.capacity if address is None else address
        if type(index) is not int or not 0 <= index <= self.capacity or address == self.capacity:
            raise ValueError("logical_address")
        if value is not None and (type(value) is not bytes or len(value) > self.payload_bytes):
            raise CapacityError("payload_overflow")

        with self.lock:
            previous = None
            targets = range(self.capacity + 1) if self.full_scan else [index]
            for pos in targets:
                old = self._read(pos)
                if pos == index:
                    previous = old
                self._write(pos, value if pos == index and value is not None else old)
            return previous if address is not None else None

    def close(self) -> None:
        self.disk.close()


class FullScanStore(DirectPaddedStore):
    """Oblivious baseline that reads and re-encrypts every block per access."""

    def __init__(self, path, capacity: int = 64, payload_bytes: int = 4096):
        super().__init__(path, capacity, payload_bytes, full_scan=True)
