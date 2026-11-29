"""Small, disk-backed Path ORAM research implementation.

AEAD, access correctness and budget tests are not a cryptographic audit. Trusted
state is ordinary Python memory in local runs. Scheduling/timing, physical OS
cache traces, enclave side channels and whole-checkpoint rollback are not hidden.
"""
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


class IntegrityError(Exception):
    pass


class CapacityError(Exception):
    pass


class CloudDisk:
    """External fixed-size bucket file. Trace contains ONLY physical I/O metadata."""

    def __init__(self, path, buckets, bucket_bytes, *, create=True):
        self.path = Path(path)
        self.buckets, self.bucket_bytes = buckets, bucket_bytes
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(self.path, os.O_RDWR | (os.O_CREAT | os.O_EXCL if create else 0), 0o600)
        if create:
            os.ftruncate(self.fd, buckets * bucket_bytes)
        elif os.fstat(self.fd).st_size != buckets * bucket_bytes:
            os.close(self.fd)
            raise IntegrityError("disk_size")
        self.trace = []

    def read(self, index):
        if not 0 <= index < self.buckets:
            raise ValueError("bucket_index")
        value = os.pread(self.fd, self.bucket_bytes, index * self.bucket_bytes)
        self.trace.append(("read", index, len(value)))
        if len(value) != self.bucket_bytes:
            raise IntegrityError("short_read")
        return value

    def write(self, index, value):
        if not 0 <= index < self.buckets or len(value) != self.bucket_bytes:
            raise ValueError("bucket_write")
        offset = index * self.bucket_bytes
        done = 0
        while done < len(value):
            n = os.pwrite(self.fd, value[done:], offset + done)
            if n <= 0:
                raise OSError("short_write")
            done += n
        self.trace.append(("write", index, len(value)))

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class PathORAMStore:
    """N data addresses plus one reserved dummy address; one owner per tree."""

    header = struct.Struct(">qqI")  # logical ID, assigned leaf, content length

    def __init__(self, path, capacity=64, payload_bytes=4096, bucket_slots=5, stash_limit=128):
        if capacity < 1 or payload_bytes < 1 or bucket_slots < 1 or stash_limit < 1:
            raise ValueError("store_parameters")
        self.capacity, self.payload_bytes = capacity, payload_bytes
        self.z, self.stash_limit = bucket_slots, stash_limit
        self.height = math.ceil(math.log2(capacity + 1))
        self.leaves = 1 << self.height
        self.slot_bytes = self.header.size + payload_bytes
        self.store_id = secrets.token_bytes(16)
        self.key = AESGCM.generate_key(bit_length=256)
        self.aead = AESGCM(self.key)
        self.positions = [secrets.randbelow(self.leaves) for _ in range(capacity + 1)]
        self.stash = {}
        self.generations = [0] * (2 * self.leaves - 1)
        self.lock = threading.RLock()
        self.failed = False
        self.accesses = 0
        self.max_stash = 0
        self.disk = CloudDisk(path, len(self.generations), self.z * self.slot_bytes + 28)
        for node in range(len(self.generations)):
            self._write_bucket(node, [])
        self.disk.trace.clear()

    def _path(self, leaf):
        node = self.leaves - 1 + leaf
        result = [node]
        while node:
            node = (node - 1) // 2
            result.append(node)
        return result[::-1]

    def _aad(self, node):
        return self.store_id + struct.pack(">QQ", node, self.generations[node])

    def _write_bucket(self, node, entries):
        plain = bytearray()
        for ident, leaf, value in entries:
            plain.extend(self.header.pack(ident, leaf, len(value)))
            plain.extend(value.ljust(self.payload_bytes, b"\0"))
        for _ in range(self.z - len(entries)):
            plain.extend(self.header.pack(-1, -1, 0))
            plain.extend(b"\0" * self.payload_bytes)
        self.generations[node] += 1
        nonce = secrets.token_bytes(12)
        self.disk.write(node, nonce + self.aead.encrypt(nonce, bytes(plain), self._aad(node)))

    def _read_bucket(self, node):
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
            entries.append((ident, leaf, plain[start:start+size]))
        return entries

    @contextmanager
    def _healthy_operation(self):
        with self.lock:
            if self.failed:
                raise IntegrityError("store_failed_restore_checkpoint")
            try:
                yield
            except (OSError, IntegrityError, CapacityError):
                # A partial I/O or eviction must not be followed by further
                # operations on potentially inconsistent trusted state.
                self.failed = True
                raise

    def access(self, address=None, value=None):
        """None address is a real access to a reserved dummy logical record."""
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
            leaf = secrets.randbelow(self.leaves)
            self.positions[ident] = leaf
            self.stash[ident] = (leaf, previous if value is None else value)
            for level in range(self.height, -1, -1):
                node = path[level]
                chosen = [block for block, (assigned, _) in self.stash.items()
                          if self._path(assigned)[level] == node][:self.z]
                entries = [(block, *self.stash.pop(block)) for block in chosen]
                self._write_bucket(node, entries)
            self.accesses += 1
            self.max_stash = max(self.max_stash, len(self.stash))
            if len(self.stash) > self.stash_limit:
                raise CapacityError("stash_overflow_fail_stop")
            return previous if address is not None else None

    def batch(self, operations, budget):
        """Fixed number of complete accesses. Caller chooses a public budget."""
        operations = list(operations)
        if type(budget) is not int or budget < len(operations) or budget < 1:
            raise CapacityError("access_budget")
        # Validate all inputs before any write so a malformed later operation
        # cannot leave an avoidable partial batch. Crash-atomicity is separate.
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

    def checkpoint(self, path, checkpoint_key):
        """Consistent encrypted snapshot. Caller retains key; rollback not prevented.

        This simple research snapshot copies the entire tree. Its overhead and
        visible checkpoint schedule must not be confused with ordinary accesses.
        """
        with self._healthy_operation():
            os.fsync(self.disk.fd)
            tree = os.pread(self.disk.fd, self.disk.buckets*self.disk.bucket_bytes, 0)
            state = {"capacity":self.capacity,"payload_bytes":self.payload_bytes,"z":self.z,
                "stash_limit":self.stash_limit,"positions":self.positions,"generations":self.generations,
                "key":self.key.hex(),"store_id":self.store_id.hex(),
                "stash":{str(k):[leaf,base64.b64encode(data).decode()] for k,(leaf,data) in self.stash.items()},
                "tree":base64.b64encode(tree).decode(),"accesses":self.accesses,"max_stash":self.max_stash}
            nonce = secrets.token_bytes(12)
            payload = nonce + AESGCM(checkpoint_key).encrypt(nonce,json.dumps(state).encode(),b"bento-checkpoint-v1")
            path = Path(path)
            temp = path.with_suffix(path.suffix + ".tmp")
            with open(temp,"wb") as out:
                os.chmod(temp,0o600)
                out.write(payload)
                out.flush()
                os.fsync(out.fileno())
            temp.replace(path)

    @classmethod
    def restore(cls, checkpoint, checkpoint_key, new_disk_path):
        raw = Path(checkpoint).read_bytes()
        try:
            state = json.loads(AESGCM(checkpoint_key).decrypt(raw[:12],raw[12:],b"bento-checkpoint-v1"))
        except (InvalidTag, ValueError) as exc:
            raise IntegrityError("checkpoint_authentication") from exc
        obj = cls(new_disk_path,state["capacity"],state["payload_bytes"],state["z"],state["stash_limit"])
        obj.key = bytes.fromhex(state["key"])
        obj.aead = AESGCM(obj.key)
        obj.store_id = bytes.fromhex(state["store_id"])
        obj.positions, obj.generations = state["positions"],state["generations"]
        obj.stash = {int(k):(v[0],base64.b64decode(v[1])) for k,v in state["stash"].items()}
        tree = base64.b64decode(state["tree"])
        if len(tree) != obj.disk.buckets*obj.disk.bucket_bytes:
            raise IntegrityError("checkpoint_tree_size")
        for node in range(obj.disk.buckets):
            start=node*obj.disk.bucket_bytes
            obj.disk.write(node,tree[start:start+obj.disk.bucket_bytes])
        obj.accesses,obj.max_stash=state["accesses"],state["max_stash"]
        obj.disk.trace.clear()
        return obj

    def close(self):
        self.disk.close()


class DirectPaddedStore:
    """Equal payload capacity, encrypted direct accesses; address leakage baseline."""

    def __init__(self,path,capacity=64,payload_bytes=4096,*,full_scan=False):
        self.capacity,self.payload_bytes,self.full_scan=capacity,payload_bytes,full_scan
        self.key=AESGCM.generate_key(bit_length=256)
        self.aead=AESGCM(self.key)
        self.disk=CloudDisk(path,capacity+1,payload_bytes+4+28)
        self.lock=threading.RLock()
        for i in range(capacity+1): self._write(i,b"")
        self.disk.trace.clear()

    def _write(self,i,value):
        nonce=secrets.token_bytes(12)
        plain=struct.pack(">I",len(value))+value.ljust(self.payload_bytes,b"\0")
        self.disk.write(i,nonce+self.aead.encrypt(nonce,plain,struct.pack(">Q",i)))

    def _read(self,i):
        data=self.disk.read(i)
        try: plain=self.aead.decrypt(data[:12],data[12:],struct.pack(">Q",i))
        except InvalidTag as exc: raise IntegrityError("direct_authentication") from exc
        size=struct.unpack_from(">I",plain)[0]
        if size>self.payload_bytes: raise IntegrityError("direct_length")
        return plain[4:4+size]

    def access(self,address=None,value=None):
        i=self.capacity if address is None else address
        if type(i) is not int or not 0<=i<=self.capacity or address==self.capacity:
            raise ValueError("logical_address")
        if value is not None and (type(value) is not bytes or len(value)>self.payload_bytes):
            raise CapacityError("payload_overflow")
        with self.lock:
            previous=None
            # Full scan reencrypts EVERY block for reads, writes, and dummies.
            for j in (range(self.capacity+1) if self.full_scan else [i]):
                old=self._read(j)
                if j==i: previous=old
                self._write(j,value if j==i and value is not None else old)
            return previous if address is not None else None

    def close(self): self.disk.close()


class FullScanStore(DirectPaddedStore):
    def __init__(self,path,capacity=64,payload_bytes=4096):
        super().__init__(path,capacity,payload_bytes,full_scan=True)
