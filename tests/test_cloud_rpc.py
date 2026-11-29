from copy import deepcopy
from dataclasses import replace
import json
import secrets
import time

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
import httpx
import jwt
import pytest

from bento.attestation import _verify_with_trusted_key, channel_binding
from bento.cloud import rpc
from test_attestation import attestation_material


@pytest.fixture
def evidence(monkeypatch):
    signer, base_policy, base_claims = attestation_material()
    policies = {
        role: replace(
            base_policy,
            instance_name=role,
            image_digest="sha256:" + ("1" if role == "builder" else "2") * 64,
        )
        for role in ("builder", "ranker")
    }

    def token(role, binding):
        claims = deepcopy(base_claims)
        claims["eat_nonce"] = [binding]
        claims["submods"]["gce"]["instance_name"] = role
        claims["submods"]["container"]["image_digest"] = policies[role].image_digest
        return jwt.encode(claims, signer, algorithm="RS256")

    def verify(encoded, policy, **kwargs):
        return _verify_with_trusted_key(
            encoded,
            signer.public_key(),
            policy,
            channel_binding(
                kwargs["challenge"],
                kwargs["client_public"],
                kwargs["server_public"],
                kwargs["role"],
                profile_digest=kwargs["profile_digest"],
            ),
        )

    monkeypatch.setattr(rpc, "verify_live", verify)
    monkeypatch.setattr(
        rpc.WorkloadHandshake,
        "token",
        lambda self, audience: token(self.role, self.binding),
    )
    return policies, token


def raw(key):
    return key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )


def test_controller_authenticated_encrypted_rpc_and_replay(evidence):
    policies, _ = evidence
    controller = Ed25519PrivateKey.generate()
    received = []

    async def dispatch(principal, path, payload):
        received.append((principal, path, payload))
        return 200, json.dumps({"reply": payload["secret"]}).encode()

    server = rpc.RpcServer(
        "builder", raw(controller), audience="test-audience", dispatch=dispatch
    )
    with TestClient(rpc.create_rpc_app(server)) as transport:
        client = rpc.AttestedClient(
            "http://testserver",
            server_role="builder",
            policy=policies["builder"],
            controller_key=controller,
            client=transport,
        )
        with pytest.raises(ValueError, match="not_verified"):
            client.post("/run", {"secret": "private"})
        client.connect()
        assert client.post("/run", {"secret": "private"}).json() == {"reply": "private"}
        assert received == [("controller", "/run", {"secret": "private"})]
        from bento.batching import wire_json

        stats = client.measurements.snapshot()
        assert stats["phases"]["handshake"]["requests"] == 2
        assert (
            stats["phases"]["research"]["request_body_bytes"]
            == len(
                wire_json({"path": "/run", "payload": {"secret": "private"}}).encode()
            )
            + 24
        )
        assert "private" not in json.dumps(stats)

        with pytest.raises(ValueError, match="single_use"):
            client.connect()
        # Replayed counter/ciphertext cannot dispatch a second model request.
        body = client.sender.seal(
            "rpc", {"path": "/run", "payload": {"secret": "more private"}}
        )
        assert b"private" not in body
        assert transport.post("/rpc/" + client.ident, content=body).status_code == 200
        assert transport.post("/rpc/" + client.ident, content=body).status_code == 400
        assert len(received) == 2


def test_server_rejection_precedes_controller_proof_or_private_data(evidence):
    policies, _ = evidence
    controller = Ed25519PrivateKey.generate()

    async def dispatch(*args):
        raise AssertionError("must not dispatch")

    server = rpc.RpcServer(
        "builder", raw(controller), audience="test-audience", dispatch=dispatch
    )
    with TestClient(rpc.create_rpc_app(server)) as transport:
        client = rpc.AttestedClient(
            "http://testserver",
            server_role="builder",
            policy=replace(policies["builder"], image_digest="sha256:wrong"),
            controller_key=controller,
            client=transport,
        )
        with pytest.raises(ValueError, match="workload"):
            client.connect()
        assert not server.sessions and client.failed
        impostor = rpc.AttestedClient(
            "http://testserver",
            server_role="builder",
            policy=policies["builder"],
            controller_key=Ed25519PrivateKey.generate(),
            client=transport,
        )
        with pytest.raises(httpx.HTTPStatusError):
            impostor.connect()
        assert not server.sessions


def test_peer_verifies_both_roles_before_rpc(evidence, monkeypatch):
    policies, token = evidence
    controller = Ed25519PrivateKey.generate()
    received = []

    async def dispatch(principal, path, payload):
        received.append(principal)
        return 200, b"{}"

    server = rpc.RpcServer(
        "ranker", raw(controller), audience="test-audience", dispatch=dispatch
    )
    server.set_peer_policy(policies["builder"])
    with TestClient(rpc.create_rpc_app(server)) as transport:
        monkeypatch.setattr(
            rpc,
            "request_workload_token",
            lambda audience, binding: token("builder", binding),
        )
        client = rpc.AttestedClient(
            "http://testserver",
            server_role="ranker",
            policy=policies["ranker"],
            workload_role="builder",
            client=transport,
        )
        client.connect()
        client.post("/research/rank", {})
        assert received == ["builder"]
        monkeypatch.setattr(
            rpc,
            "request_workload_token",
            lambda audience, binding: token("ranker", binding),
        )
        bad = rpc.AttestedClient(
            "http://testserver",
            server_role="ranker",
            policy=policies["ranker"],
            workload_role="builder",
            client=transport,
        )
        with pytest.raises(httpx.HTTPStatusError):
            bad.connect()
        assert len(server.sessions) == 1


def test_cipher_direction_binding_corruption_and_size():
    key = secrets.token_bytes(32)
    send, receive = rpc.Cipher(key, "a"), rpc.Cipher(key, "a")
    body = send.seal("finish", {"secret": "hello"})
    assert receive.open("finish", body) == {"secret": "hello"}
    for binding, purpose in [("b", "finish"), ("a", "rpc")]:
        other = rpc.Cipher(key, binding)
        with pytest.raises(Exception):
            other.open(purpose, body)
        assert other.failed
    with pytest.raises(ValueError):
        send.seal("rpc", {"x": "x" * rpc.MAX_BODY})


def test_complete_service_chain_uses_mutual_attestation(
    evidence, monkeypatch, tmp_path
):
    from dataclasses import asdict
    from pathlib import Path
    from types import SimpleNamespace
    from bento.cloud import workload
    from bento.eval.dry_run import FixtureModel
    from bento.schema import FeatureSchema
    from test_research_services import case

    policies, token = evidence
    monkeypatch.setattr(workload, "AUDIENCE", "test-audience")
    controller = Ed25519PrivateKey.generate()
    root = Path(__file__).parents[1]
    clients, workloads = {}, {}

    # Each test-only peer emits a signed token for its own fixed workload role.
    class TestPeer:
        def __init__(self, url, role, policy):
            self.role = role
            self.client = rpc.AttestedClient(
                url,
                server_role=("ranker" if role == "builder" else "builder"),
                policy=policy,
                workload_role=role,
                client=clients[url],
            )

        def post(self, path, payload):
            if not self.client.started:
                # The fake signer stands in for the per-workload token socket.
                monkeypatch.setattr(
                    rpc,
                    "request_workload_token",
                    lambda audience, binding: token(self.role, binding),
                )
                self.client.connect()
            return self.client.post(path, payload)

        def close(self):
            pass

    monkeypatch.setattr(workload, "LazyPeer", TestPeer)
    monkeypatch.setattr(workload, "LazyPeerPool", lambda url, role, policy, max_size: TestPeer(url, role, policy))

    def initialize(self):
        self.model = FixtureModel()
        self.model.attempts = 0
        import threading

        self.model.lock = threading.Lock()
        self.model.records = []
        self.install_services(
            FeatureSchema(root / "schemas/food-v1.json"),
            SimpleNamespace(count=lambda s: len(s.split())),
            {
                "storage_interval_seconds": None,
                "max_reviews_per_batch": 8,
                "max_batch_tokens": 4096,
            },
        )

    monkeypatch.setattr(workload.Workload, "initialize", initialize)
    try:
        for role in ("builder", "ranker"):
            value = workload.Workload(
                root, {"role": role, "controller_public": raw(controller).hex()}
            )
            value.state_path = tmp_path / (role + "-store")
            workloads[role] = value
            clients["http://" + role] = TestClient(rpc.create_rpc_app(value.rpc))
        controllers = {
            role: rpc.AttestedClient(
                "http://" + role,
                server_role=role,
                policy=policies[role],
                controller_key=controller,
                client=clients["http://" + role],
            ).connect()
            for role in workloads
        }
        view_key = secrets.token_hex(32)
        for role, client in controllers.items():
            peer = "ranker" if role == "builder" else "builder"
            policy = asdict(policies[peer])
            for key in ("driver_versions", "vbios_versions"):
                policy[key] = list(policy[key])
            client.post(
                "/configure",
                {
                    "run_id": "a" * 32,
                    "expires_at": int(time.time()) + 600,
                    "case_ids": ["alice"],
                    "peer_url": "http://" + peer,
                    "peer_policy": policy,
                    "view_key": view_key,
                },
            )
        deadline = time.monotonic() + 5
        while (
            any(w.state != "ready" for w in workloads.values())
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        assert all(w.state == "ready" for w in workloads.values())
        result = controllers["builder"].post("/research/run", case("alice")).json()
        assert not result["errors"] and all(
            c["ok"] for c in result["conditions"].values()
        ), result
        assert {s.principal for s in workloads["builder"].rpc.sessions.values()} == {
            "controller",
            "ranker",
        }
        assert {s.principal for s in workloads["ranker"].rpc.sessions.values()} == {
            "controller",
            "builder",
        }
        cached = controllers["builder"].post("/research/result", {"case_id": "alice"}).json()
        assert cached["state"] == "completed" and cached["result"] == result
        assert workloads["builder"].active_case is None
        for role, client in controllers.items():
            changed = client.post("/debug/inference-options", {"output_mode": "plain_json"}).json()
            assert changed["output_mode"] == workloads[role].model.output_mode == "plain_json"
        assert workloads["ranker"].model.calls["features"] == 1
        assert workloads["ranker"].model.calls["rank"] == 4
        assert not (root / "unused-results").exists()
        # Metrics travel only over the attested controller channel. They contain
        # counters, not observations, keys, view text, or raw inference records.
        metrics = {
            role: c.post("/metrics", {}).json() for role, c in controllers.items()
        }
        assert metrics["builder"]["shared_storage"]["physical_io_bytes"] > 0
        assert (
            metrics["ranker"]["outbound_peer_rpc"]["phases"]["research"]["requests"]
            == 4
        )
        assert "view_key" not in json.dumps(metrics)
        from bento.eval.overheads import summarize, write_report

        result["model_mode"] = "fixture"
        report = {
            "cases": [result],
            "cloud_measurements": {
                "services": metrics,
                "controller_rpc": {
                    role: c.measurements.snapshot() for role, c in controllers.items()
                },
            },
        }
        (tmp_path / "report.json").write_text(json.dumps(report, indent=2))
        write_report(summarize(report), tmp_path)
        # Reconfigure swaps case_ids and concurrency without reloading the model.
        next_view_key = secrets.token_hex(32)
        for role, client in controllers.items():
            peer = "ranker" if role == "builder" else "builder"
            policy = asdict(policies[peer])
            for key in ("driver_versions", "vbios_versions"):
                policy[key] = list(policy[key])
            reconf = client.post(
                "/session/reconfigure",
                {
                    "run_id": "b" * 32,
                    "expires_at": int(time.time()) + 600,
                    "case_ids": ["bob", "carol"],
                    "peer_url": "http://" + peer,
                    "peer_policy": policy,
                    "view_key": next_view_key,
                    "max_concurrency": 2,
                    "storage_interval_seconds": None,
                },
            ).json()
            assert reconf["state"] == "ready" and reconf["cases"] == 2
            assert reconf["max_concurrency"] == 2
        res_bob = controllers["builder"].post("/research/run", case("bob")).json()
        assert not res_bob["errors"] and all(c["ok"] for c in res_bob["conditions"].values())
        assert res_bob["storage"]["concurrent_mode"] is True
        # Peer identity may not export controller telemetry.
        with pytest.raises(httpx.HTTPStatusError):
            workloads["builder"].peer.post("/metrics", {})
        # A controller cannot use the peer-only endpoint to fetch Full GUM.
        with pytest.raises(httpx.HTTPStatusError):
            controllers["builder"].post(
                "/research/view", {"case_id": "bob", "condition": "full_gum"}
            )
    finally:
        for w in workloads.values():
            # FixtureModel has no network client to close.
            w.model = None
            w.close()
        for client in clients.values():
            client.close()


def test_attested_client_close_releases_server_session_slot(evidence):
    policies, _ = evidence
    controller = Ed25519PrivateKey.generate()

    async def dispatch(principal, path, payload):
        return 200, b'{"ok":true}'

    server = rpc.RpcServer(
        "builder", raw(controller), audience="test-audience", dispatch=dispatch, max_sessions=2
    )
    app_client = TestClient(rpc.create_rpc_app(server))
    for _ in range(5):
        client = rpc.AttestedClient(
            "http://testserver",
            server_role="builder",
            policy=policies["builder"],
            controller_key=controller,
            client=app_client,
        ).connect()
        assert len(server.sessions) == 1
        assert client.post("/ping", {}).json() == {"ok": True}
        client.close()
        assert len(server.sessions) == 0
