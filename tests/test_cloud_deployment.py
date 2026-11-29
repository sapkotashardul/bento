from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import time

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import httpx
import pytest

from bento.cloud import controller, model, workload
from bento.cloud.launch_plan import render
from bento.eval.pilot_plan import summarize
from test_attestation import attestation_material
from test_contracts import _make_pilot_config


def test_model_download_checks_bytes_and_digest_before_publish(tmp_path, monkeypatch):
    data = b"small public test model"
    entry = {
        "name": "model.safetensors",
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    lock = {"repository": "test/model", "revision": "a" * 40}
    monkeypatch.setattr(
        model.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(data)
    )
    model.download_file(tmp_path, lock, entry)
    assert model.verify_file(tmp_path / entry["name"], entry)
    # Tampering with a cached file stops startup rather than reusing it.
    (tmp_path / entry["name"]).write_bytes(b"x" * len(data))
    with pytest.raises(ValueError, match="existing_model_file_mismatch"):
        model.download_file(tmp_path, lock, entry)
    other = {**entry, "name": "other.safetensors", "sha256": "0" * 64}
    with pytest.raises(ValueError, match="integrity"):
        model.download_file(tmp_path, lock, other)
    assert not (tmp_path / other["name"]).exists()
    assert not (tmp_path / (other["name"] + ".partial")).exists()


def test_model_lock_has_no_traversal_and_tmpfs_cannot_swap(tmp_path, monkeypatch):
    lock = json.loads(
        (Path(__file__).parents[1] / "deploy/model-lock.json").read_text()
    )
    path = tmp_path / "lock.json"
    lock["files"][0]["name"] = "../private"
    path.write_text(json.dumps(lock))
    with pytest.raises(ValueError, match="model_file"):
        model.load_lock(path)
    original = Path.read_text
    mounts = "1 0 0:1 / / rw - overlay overlay rw\n2 1 0:2 / /run/bento rw - tmpfs tmpfs rw\n"
    swaps = "Filename Type Size Used Priority\n"

    def read(self, *a, **k):
        if str(self) == "/proc/self/mountinfo":
            return mounts
        if str(self) == "/proc/swaps":
            return swaps
        return original(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", read)
    model.require_tmpfs("/run/bento/model")
    with pytest.raises(ValueError, match="trusted_memory"):
        model.require_tmpfs("/app-state/model")
    swaps += "/swapfile file 4096 0 -2\n"
    with pytest.raises(ValueError, match="swap"):
        model.require_tmpfs("/run/bento")


def policies():
    _, policy, _ = attestation_material()
    return {
        role: asdict(
            replace(
                policy,
                audience=workload.AUDIENCE,
                image_digest="sha256:" + str(i) * 64,
                driver_versions=("test-driver",),
                vbios_versions=("test-vbios",),
            )
        )
        for i, role in enumerate(("builder", "ranker"), 1)
    }


def test_workload_config_rejects_unbounded_or_unpinned_execution():
    policy = json.loads(json.dumps(policies()["ranker"]))
    good = {
        "run_id": "a" * 32,
        "view_key": "b" * 64,
        "expires_at": int(time.time()) + 300,
        "case_ids": ["c1"],
        "peer_url": "http://10.0.0.2:8080",
        "peer_policy": policy,
    }
    assert workload.validate_config(good) == good
    good_concurrent = {**good, "max_concurrency": 6, "storage_interval_seconds": None}
    assert workload.validate_config(good_concurrent) == good_concurrent
    for change in (
        {"expires_at": int(time.time()) + 15000},
        {"case_ids": ["c1"] * 2},
        {"case_ids": [str(i) for i in range(257)]},
        {"max_concurrency": 0},
        {"max_concurrency": 13},
        {"storage_interval_seconds": 0},
        {"view_key": "bad"},
        {"peer_policy": {**policy, "driver_versions": []}},
        {"peer_policy": {**policy, "image_digest": "sha256:" + "z" * 64}},
    ):
        with pytest.raises(ValueError):
            workload.validate_config({**good, **change})


def test_launch_plan_pins_two_vms_and_deletes_at_same_deadline():
    cfg = {
        "project": "test-project",
        "zone": "us-central1-a",
        "resource_prefix": "bento-test123",
    }
    images = {
        r: f"us-central1-docker.pkg.dev/test-project/bento-test123-images/{r}@sha256:"
        + "a" * 64
        for r in ("builder", "ranker")
    }
    deadline = (datetime.now(timezone.utc) + timedelta(minutes=90)).isoformat()
    value = render(cfg, images, deadline, "192.0.2.1/32")
    assert len(value["vm_commands"]) == 2
    for item in value["vm_commands"]:
        args = item["argv"]
        assert "--termination-time=" + deadline in args
        assert "--instance-termination-action=DELETE" in args
        assert "--boot-disk-auto-delete" in args
        assert "--confidential-compute-type=TDX" in args
        assert "--no-restart-on-failure" in args
        assert any("tee-restart-policy=Never" in a for a in args)
    with pytest.raises(ValueError, match="single_ipv4"):
        render(cfg, images, deadline, "0.0.0.0/0")
    with pytest.raises(ValueError, match="immutable"):
        render(cfg, {**images, "builder": "image:latest"}, deadline, "192.0.2.1/32")
    with pytest.raises(ValueError, match="two_hours"):
        render(
            cfg,
            images,
            (datetime.now(timezone.utc) + timedelta(hours=3)).isoformat(),
            "192.0.2.1/32",
        )


@pytest.mark.parametrize("shutdown_on_exit", [True, False])
@pytest.mark.parametrize("failure", ["attestation", "case", "startup", None])
def test_controller_attests_both_before_config_and_preserves_failures(
    tmp_path, failure, shutdown_on_exit
):
    inputs = tmp_path / "inputs.json"
    inputs.write_text(
        json.dumps({"cases": [{"case_id": str(i), "split": "dev"} for i in range(5)]})
    )
    key = Ed25519PrivateKey.generate()
    key_path = tmp_path / "controller.key"
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.Raw,
            serialization.PrivateFormat.Raw,
            serialization.NoEncryption(),
        )
    )
    policy = json.loads(json.dumps(policies()))
    plan = {
        "shutdown_on_exit": shutdown_on_exit,
        "input_sha256": hashlib.sha256(inputs.read_bytes()).hexdigest(),
        "case_ids": [str(i) for i in range(5)],
        "expires_at": int(time.time()) + 300,
        "services": {
            r: {
                "controller_url": "http://" + r,
                "peer_url": "http://" + r,
                "policy": policy[r],
            }
            for r in policy
        },
    }
    events = []

    class Client:
        def __init__(self, url, *, server_role, **kw):
            self.role = server_role

        def connect(self):
            events.append((self.role, "attest"))
            if failure == "attestation" and self.role == "ranker":
                raise ValueError("bad_quote")
            return self

        def post(self, path, payload):
            events.append((self.role, path))
            if path == "/research/run" and failure == "case":
                raise TimeoutError("uncertain_request")
            return httpx.Response(
                200,
                json={
                    "state": "failed"
                    if failure == "startup" and path == "/status"
                    else "ready",
                    "case_id": payload.get("case_id"),
                    "stopping": True,
                },
            )

        def close(self):
            events.append((self.role, "close"))

    out = tmp_path / "results"
    if failure:
        with pytest.raises((ValueError, TimeoutError, RuntimeError)):
            controller.execute(
                plan,
                controller_key=key_path,
                inputs=inputs,
                out=out,
                client_factory=Client,
            )
    else:
        assert (
            len(
                controller.execute(
                    plan,
                    controller_key=key_path,
                    inputs=inputs,
                    out=out,
                    client_factory=Client,
                )
            )
            == 5
        )
    report = json.loads((out / "report.json").read_text())
    assert len(report["cases"]) == 5
    assert report["vm_cleanup_required"] is True
    assert any(path == "/shutdown" for _, path in events) == shutdown_on_exit
    overheads = json.loads((out / "overheads.json").read_text())
    assert overheads["cases"] == 5
    assert overheads["cost"]["status"] == "not_measured"
    if failure == "startup":
        assert not any(path == "/research/run" for _, path in events)
        assert overheads["completed_users"] == 0
    assert events[:2] == [("builder", "attest"), ("ranker", "attest")]
    if failure == "attestation":
        assert not any(path == "/configure" for _, path in events)
    if failure == "case":
        assert sum(path == "/research/run" for _, path in events) == 1
        assert all(
            not c["ok"] for r in report["cases"] for c in r["conditions"].values()
        )


def test_pilot_budget_includes_public_bootstrap_calls(tmp_path):
    config = _make_pilot_config(tmp_path)
    base = summarize(config, tmp_path)
    extra = summarize({**config, "bootstrap_logical_calls": 2}, tmp_path)
    assert extra["logical_call_cap"] == base["logical_call_cap"] + 2
    assert (
        extra["attempt_cap_including_retries"]
        == base["attempt_cap_including_retries"] + 4
    )
    with pytest.raises(ValueError):
        summarize({**config, "bootstrap_logical_calls": -1}, tmp_path)


def test_decoding_controls_require_idle_controller_and_preserve_expiry(tmp_path):
    import asyncio
    import threading
    from types import SimpleNamespace
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    w = workload.Workload(tmp_path, {"role": "builder", "controller_public": public})
    w.state = "ready"
    w.config = {"expires_at": time.time() + 60, "case_ids": ["alice"]}
    w.model = SimpleNamespace(output_mode="compact_json", lock=threading.Lock(), records=[])
    def call(principal, value):
        return asyncio.run(w.dispatch(principal, "/debug/inference-options", value))[0]
    assert call("ranker", {"output_mode": "plain_json"}) == 403
    w.active_case = "alice"
    assert call("controller", {"output_mode": "plain_json"}) == 409
    w.active_case = None
    assert call("controller", {"output_mode": []}) == 422
    for bad in (0, 4097, True, "2048"):
        assert call("controller", {"max_new_tokens": bad}) == 422
    assert call("controller", {"prompt_overrides": {"unknown": "x"}}) == 422
    assert call("controller", {"output_mode": "plain_json"}) == 200
    assert w.model.output_mode == "plain_json" and len(w.decoding_changes) == 1
    w.config["expires_at"] = time.time() - 1
    assert call("controller", {"output_mode": "compact_json"}) == 409
    assert w.model.output_mode == "plain_json"
