"""Attested, authenticated RPC for the research pilot.

Server evidence binds fresh X25519 keys. A controller proves possession of an
image-pinned Ed25519 key; workloads instead present a second, role-bound Google
attestation token. HTTP carries ciphertext after verification. This protocol
protects content, not traffic size/timing, and deliberately has no retry mode.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
import hashlib
import json
import secrets
import struct
import threading
import time

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from fastapi import FastAPI, HTTPException, Request, Response
import httpx

from bento.attestation import (
    WorkloadHandshake,
    channel_binding,
    request_workload_token,
    session_keys,
    verify_live,
)
from bento.measurements import RpcMeasurements
from bento.batching import wire_json
from bento.channel_setup import _unhex32

MAX_BODY = 1024 * 1024
AUTH_PREFIX = b"bento-controller-auth-v1\0"


def profile(kind):
    if kind not in {"controller", "peer"}:
        raise ValueError("rpc_kind")
    return hashlib.sha256(b"bento-research-rpc-v1\0" + kind.encode()).hexdigest()


class Cipher:
    def __init__(self, key, binding):
        self.aead, self.binding = AESGCM(key), binding.encode()
        self.sequence, self.failed = 0, False

    def seal(self, purpose, payload):
        raw = wire_json(payload).encode()
        if self.failed or len(raw) > MAX_BODY or self.sequence >= 2**64:
            raise ValueError("rpc_send_limit")
        sequence = struct.pack(">Q", self.sequence)
        self.sequence += 1
        return sequence + self.aead.encrypt(
            b"\0" * 4 + sequence,
            raw,
            self.binding + b"\0" + purpose.encode() + sequence,
        )

    def open(self, purpose, body):
        try:
            if (
                self.failed
                or not 24 <= len(body) <= MAX_BODY + 24
                or body[:8] != struct.pack(">Q", self.sequence)
            ):
                raise ValueError("rpc_sequence_or_size")
            raw = self.aead.decrypt(
                b"\0" * 4 + body[:8],
                body[8:],
                self.binding + b"\0" + purpose.encode() + body[:8],
            )
            value = json.loads(raw)
            if type(value) is not dict:
                raise ValueError("rpc_object_required")
            self.sequence += 1
            return value
        except Exception:
            self.failed = True
            raise


@dataclass
class Session:
    principal: str
    receiver: Cipher
    sender: Cipher
    expires: float
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class RpcServer:
    def __init__(self, role, controller_public, *, audience, dispatch, max_sessions=64):
        if role not in {"builder", "ranker"}:
            raise ValueError("rpc_role")
        self.role, self.audience, self.dispatch = role, audience, dispatch
        self.controller = Ed25519PublicKey.from_public_bytes(controller_public)
        self.peer_policy = None
        self.pending, self.sessions = {}, {}
        self.lock = threading.RLock()
        self.max_sessions = max_sessions

    def set_peer_policy(self, policy):
        with self.lock:
            if self.peer_policy is not None:
                raise ValueError("peer_policy_already_set")
            self.peer_policy = policy

    def hello(self, value):
        if (
            type(value) is not dict
            or set(value) != {"challenge", "client_public", "kind", "profile_sha256"}
            or value["profile_sha256"] != profile(value["kind"])
        ):
            raise ValueError("rpc_hello")
        challenge, public = (
            _unhex32(value["challenge"]),
            _unhex32(value["client_public"]),
        )
        with self.lock:
            now = time.monotonic()
            self.pending = {k: v for k, v in self.pending.items() if v[2] > now}
            self.sessions = {k: v for k, v in self.sessions.items() if v.expires > now}
            if value["kind"] == "peer" and self.peer_policy is None:
                raise ValueError("peer_not_configured")
            if (
                len(self.pending) >= 16
                or len(self.sessions) + len(self.pending) >= self.max_sessions
            ):
                raise ValueError("rpc_session_limit")
            offer = WorkloadHandshake(
                challenge, public, self.role, profile_digest=value["profile_sha256"]
            )
            ident = offer.binding
            self.pending[ident] = (offer, value["kind"], now + 90)
        try:
            token = offer.token(self.audience)
            return {
                "server_public": offer.server_public.hex(),
                "profile_sha256": value["profile_sha256"],
                "session": ident,
                "token": token,
            }
        except Exception:
            with self.lock:
                self.pending.pop(ident, None)
            raise

    def finish(self, ident, body):
        with self.lock:
            offer, kind, deadline = self.pending.pop(ident)
        if time.monotonic() >= deadline:
            raise ValueError("handshake_expired")
        keys = offer.keys()
        receiver, sender = (
            Cipher(keys["client_to_server"], ident),
            Cipher(keys["server_to_client"], ident),
        )
        proof = receiver.open("finish", body)
        if kind == "controller":
            if set(proof) != {"signature"}:
                raise ValueError("controller_proof")
            self.controller.verify(
                bytes.fromhex(proof["signature"]), AUTH_PREFIX + ident.encode()
            )
            principal = "controller"
        else:
            if set(proof) != {"token"} or self.peer_policy is None:
                raise ValueError("peer_proof")
            principal = "ranker" if self.role == "builder" else "builder"
            verify_live(
                proof["token"],
                self.peer_policy,
                challenge=offer.challenge,
                client_public=offer.client_public,
                server_public=offer.server_public,
                role=principal,
                profile_digest=profile(kind),
            )
        session = Session(principal, receiver, sender, time.monotonic() + 14400)
        with self.lock:
            self.sessions[ident] = session
        return sender.seal("finish", {"ok": True, "session": ident})

    async def exchange(self, ident, body):
        session = self.sessions[ident]
        async with session.lock:
            if session.expires <= time.monotonic():
                raise ValueError("rpc_expired")
            request = session.receiver.open("rpc", body)
            if set(request) != {"path", "payload"} or type(request["path"]) is not str:
                raise ValueError("rpc_request")
            if request["path"] == "/session/close":
                with self.lock:
                    self.sessions.pop(ident, None)
                status, content = 200, wire_json({"closed": True}).encode()
            else:
                status, content = await self.dispatch(
                    session.principal, request["path"], request["payload"]
                )
            return session.sender.seal(
                "rpc",
                {
                    "status": status,
                    "content": base64.b64encode(content).decode(),
                },
            )


def create_rpc_app(server):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    async def read(request, limit):
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > limit:
                raise HTTPException(413, "request too large")
            body.extend(chunk)
        return bytes(body)

    @app.get("/health")
    def health():
        return {"up": True}

    @app.post("/hello")
    async def hello(request: Request):
        try:
            value = json.loads(await read(request, 2048))
            return await asyncio.to_thread(server.hello, value)
        except Exception:
            raise HTTPException(400, "handshake unavailable")

    @app.post("/finish/{ident}")
    async def finish(ident: str, request: Request):
        try:
            result = await asyncio.to_thread(
                server.finish, ident, await read(request, 100000)
            )
            return Response(result, media_type="application/octet-stream")
        except Exception:
            raise HTTPException(400, "handshake unavailable")

    @app.post("/rpc/{ident}")
    async def rpc(ident: str, request: Request):
        try:
            result = await server.exchange(ident, await read(request, MAX_BODY + 24))
            return Response(result, media_type="application/octet-stream")
        except Exception:
            raise HTTPException(400, "session unavailable")

    return app


class AttestedClient:
    def __init__(
        self,
        url,
        *,
        server_role,
        policy,
        controller_key=None,
        workload_role=None,
        client=None,
        request_timeout=1800,
    ):
        if (controller_key is None) == (workload_role is None):
            raise ValueError("one_client_identity_required")
        if server_role not in {"builder", "ranker"} or workload_role == server_role:
            raise ValueError("rpc_roles")
        if not url.startswith(("https://", "http://")):
            raise ValueError("rpc_url")
        self.url, self.server_role, self.policy = url.rstrip("/"), server_role, policy
        self.controller_key, self.workload_role = controller_key, workload_role
        if type(request_timeout) not in (int, float) or not 0 < request_timeout <= 14400:
            raise ValueError("rpc_timeout")
        self.client = client or httpx.Client(timeout=request_timeout)
        self.owns_client = client is None
        self.lock, self.connected, self.failed = threading.Lock(), False, False
        self.started = False
        self.measurements = RpcMeasurements()

    def _send(self, phase, path, *, json=None, content=None):
        raw = wire_json(json).encode() if json is not None else content
        headers = {"Content-Type": "application/json"} if json is not None else {}
        started, response = time.monotonic(), None
        try:
            response = self.client.post(self.url + path, content=raw, headers=headers)
            return response
        finally:
            self.measurements.add(phase, len(raw), response, time.monotonic() - started)

    def connect(self):
        if self.started:
            raise ValueError("handshake_is_single_use")
        self.started = True
        kind = "controller" if self.controller_key is not None else "peer"
        private, challenge = X25519PrivateKey.generate(), secrets.token_bytes(32)
        public = private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        try:
            reply = self._send(
                "handshake",
                "/hello",
                json={
                    "challenge": challenge.hex(),
                    "client_public": public.hex(),
                    "kind": kind,
                    "profile_sha256": profile(kind),
                },
            )
            reply.raise_for_status()
            value = reply.json()
            if set(value) != {
                "server_public",
                "profile_sha256",
                "session",
                "token",
            } or value["profile_sha256"] != profile(kind):
                raise ValueError("rpc_reply")
            peer = _unhex32(value["server_public"])
            ident = channel_binding(
                challenge, public, peer, self.server_role, profile_digest=profile(kind)
            )
            if value["session"] != ident:
                raise ValueError("rpc_binding")
            verify_live(
                value["token"],
                self.policy,
                challenge=challenge,
                client_public=public,
                server_public=peer,
                role=self.server_role,
                profile_digest=profile(kind),
            )
            keys = session_keys(
                private,
                peer,
                challenge,
                public,
                peer,
                self.server_role,
                profile_digest=profile(kind),
            )
            self.sender, self.receiver = (
                Cipher(keys["client_to_server"], ident),
                Cipher(keys["server_to_client"], ident),
            )
            if self.controller_key is not None:
                proof = {
                    "signature": self.controller_key.sign(
                        AUTH_PREFIX + ident.encode()
                    ).hex()
                }
            else:
                binding = channel_binding(
                    challenge,
                    public,
                    peer,
                    self.workload_role,
                    profile_digest=profile(kind),
                )
                proof = {"token": request_workload_token(self.policy.audience, binding)}
            response = self._send(
                "handshake",
                "/finish/" + ident,
                content=self.sender.seal("finish", proof),
            )
            response.raise_for_status()
            if self.receiver.open("finish", response.content) != {
                "ok": True,
                "session": ident,
            }:
                raise ValueError("rpc_confirmation")
            self.ident, self.connected = ident, True
            return self
        except Exception:
            self.failed = True
            raise

    def post(self, path, payload):
        with self.lock:
            if not self.connected or self.failed:
                raise ValueError("rpc_not_verified")
            try:
                raw = self.sender.seal("rpc", {"path": path, "payload": payload})
                response = self._send(
                    "control"
                    if path in {"/configure", "/session/reconfigure", "/status", "/metrics", "/shutdown"}
                    else "research",
                    "/rpc/" + self.ident,
                    content=raw,
                )
                response.raise_for_status()
                value = self.receiver.open("rpc", response.content)
                if (
                    set(value) != {"status", "content"}
                    or type(value["status"]) is not int
                ):
                    raise ValueError("rpc_response")
                result = httpx.Response(
                    value["status"],
                    content=base64.b64decode(value["content"], validate=True),
                    request=httpx.Request("POST", self.url + path),
                )
                result.raise_for_status()
                return result
            except Exception:
                self.failed = True
                raise

    def close(self):
        if self.connected and not self.failed:
            try:
                with self.lock:
                    raw = self.sender.seal("rpc", {"path": "/session/close", "payload": {}})
                    self.client.post(self.url + "/rpc/" + self.ident, content=raw)
            except Exception:
                pass
            finally:
                self.connected = False
        if self.owns_client:
            self.client.close()
