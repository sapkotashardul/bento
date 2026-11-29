"""Fixed-capacity private view records above Path ORAM; keys stay with Builder."""

from __future__ import annotations

import base64
from collections import Counter
import json
import os
from pathlib import Path
import secrets
import struct
import tempfile
import threading

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from bento.batching import wire_json
from bento.storage import CapacityError, IntegrityError, PathORAMStore


class PrivateViewStore:
    def __init__(self, oram, layout):
        """layout maps (user, view) to a fixed block count, provisioned in advance."""
        self.oram, self.lock = oram, threading.RLock()
        self.records = {}
        self.failed = False
        self.measurements = {
            "view_block_accesses": 0,
            "padding_block_accesses": 0,
            "written_json_bytes": 0,
            "written_reserved_bytes": 0,
        }
        offset = 0
        self.chunk_bytes = oram.payload_bytes - 28
        if self.chunk_bytes < 8:
            raise ValueError("view_block_size")
        for (user, view), count in sorted(layout.items()):
            if not user or not view or type(count) is not int or count < 1:
                raise ValueError("view_layout")
            self.records[(user, view)] = {
                "addresses": list(range(offset, offset + count)),
                "key": AESGCM.generate_key(bit_length=256),
                "version": 0,
            }
            offset += count
        if not layout or offset > oram.capacity:
            raise CapacityError("view_layout_capacity")
        per_user = Counter()
        for (user, _), record in self.records.items():
            per_user[user] += len(record["addresses"])
        self.write_budget = max(per_user.values())
        self.read_budget = max(len(r["addresses"]) for r in self.records.values())

    def _aad(self, user, view, version, index, count):
        return wire_json(["bento-view-v1", user, view, version, index, count]).encode()

    def write_many(self, updates):
        with self.lock:
            if self.failed:
                raise IntegrityError("view_store_failed")
            if len({user for user, _ in updates}) > 1:
                raise ValueError("one_user_per_view_update")
            operations, versions = [], {}
            json_bytes, reserved_bytes = 0, 0
            # Complete validation/serialization before any write.
            for (user, view), value in sorted(updates.items()):
                record = self.records[(user, view)]
                raw = wire_json(value).encode()
                plain = struct.pack(">Q", len(raw)) + raw
                count = len(record["addresses"])
                if len(plain) > count * self.chunk_bytes:
                    raise CapacityError("view_capacity")
                plain = plain.ljust(count * self.chunk_bytes, b"\0")
                json_bytes += len(raw)
                reserved_bytes += len(plain)
                version = record["version"] + 1
                for index, address in enumerate(record["addresses"]):
                    nonce = secrets.token_bytes(12)
                    block = plain[
                        index * self.chunk_bytes : (index + 1) * self.chunk_bytes
                    ]
                    ciphertext = nonce + AESGCM(record["key"]).encrypt(
                        nonce, block, self._aad(user, view, version, index, count)
                    )
                    operations.append((address, ciphertext))
                versions[(user, view)] = version
            try:
                self.oram.batch(operations, budget=self.write_budget)
            except Exception:
                self.failed = True
                raise
            self.measurements["view_block_accesses"] += len(operations)
            self.measurements["padding_block_accesses"] += self.write_budget - len(
                operations
            )
            self.measurements["written_json_bytes"] += json_bytes
            self.measurements["written_reserved_bytes"] += reserved_bytes
            for key, version in versions.items():
                self.records[key]["version"] = version

    def read(self, user, view):
        with self.lock:
            if self.failed:
                raise IntegrityError("view_store_failed")
            record = self.records[(user, view)]
            try:
                blocks = self.oram.batch(
                    [(address, None) for address in record["addresses"]],
                    budget=self.read_budget,
                )
                self.measurements["view_block_accesses"] += len(record["addresses"])
                self.measurements["padding_block_accesses"] += self.read_budget - len(
                    record["addresses"]
                )
                if record["version"] == 0:
                    return None
                parts = []
                for index, block in enumerate(blocks):
                    parts.append(
                        AESGCM(record["key"]).decrypt(
                            block[:12],
                            block[12:],
                            self._aad(
                                user, view, record["version"], index, len(blocks)
                            ),
                        )
                    )
                plain = b"".join(parts)
                size = struct.unpack_from(">Q", plain)[0]
                if size > len(plain) - 8:
                    raise IntegrityError("view_length")
                return json.loads(plain[8 : 8 + size])
            except Exception as exc:
                self.failed = True
                if isinstance(exc, InvalidTag):
                    raise IntegrityError("view_authentication") from exc
                raise

    def checkpoint(self, path, key):
        """Atomic encrypted whole-state snapshot, without an external freshness anchor."""
        with self.lock:
            if self.failed:
                raise IntegrityError("view_store_failed")
            with tempfile.TemporaryDirectory(
                prefix="bento-encrypted-snapshot-"
            ) as directory:
                tree = Path(directory) / "tree"
                self.oram.checkpoint(tree, key)
                state = {
                    "records": [
                        {**r, "user": u, "view": v, "key": r["key"].hex()}
                        for (u, v), r in self.records.items()
                    ],
                    "tree": base64.b64encode(tree.read_bytes()).decode(),
                }
                nonce = secrets.token_bytes(12)
                raw = nonce + AESGCM(key).encrypt(
                    nonce, wire_json(state).encode(), b"bento-view-snapshot-v1"
                )
                path = Path(path)
                tmp = path.with_suffix(path.suffix + ".tmp")
                with open(tmp, "wb") as stream:
                    os.chmod(tmp, 0o600)
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                tmp.replace(path)

    @classmethod
    def restore(cls, path, key, disk_path):
        raw = Path(path).read_bytes()
        try:
            state = json.loads(
                AESGCM(key).decrypt(raw[:12], raw[12:], b"bento-view-snapshot-v1")
            )
        except (InvalidTag, ValueError) as exc:
            raise IntegrityError("view_snapshot_authentication") from exc
        with tempfile.TemporaryDirectory(
            prefix="bento-encrypted-restore-"
        ) as directory:
            tree = Path(directory) / "tree"
            tree.write_bytes(base64.b64decode(state["tree"]))
            oram = PathORAMStore.restore(tree, key, disk_path)
        store = cls(
            oram,
            {(r["user"], r["view"]): len(r["addresses"]) for r in state["records"]},
        )
        for r in state["records"]:
            record = store.records[(r["user"], r["view"])]
            if record["addresses"] != r["addresses"]:
                raise IntegrityError("view_snapshot_layout")
            record.update(key=bytes.fromhex(r["key"]), version=r["version"])
        return store
