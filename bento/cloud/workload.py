"""Confidential Space entrypoint. Only attested RPC is exposed on port 8080.

No model inference or observation processing starts until an image-pinned
controller has authenticated and configured this single-use workload.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import queue

from contextlib import contextmanager
from dataclasses import fields
import json
import os
from pathlib import Path
import resource
import re
import secrets
import signal
import subprocess
import threading
import time

import httpx
import uvicorn

from bento.attestation import AttestationPolicy
from bento.batching import PinnedTokenizer, wire_json
from bento.measurements import inference_summary
from bento.cloud.model import prepare_model, require_tmpfs
from bento.cloud.rpc import AttestedClient, RpcServer, create_rpc_app
from bento.eval.research_services import (
    ResearchViewFetcher,
    create_research_builder_app,
    create_research_ranker_app,
)
from bento.eval.runtime import SharedRuntime
from bento.inference import HttpJsonModel
from bento.ranker import extract_candidate_features
from bento.schema import FeatureSchema
from bento.transport import TransportProfile

AUDIENCE = "https://bento.invalid/research-pilot-v1"


def parse_policy(value):
    required = {f.name for f in fields(AttestationPolicy)}
    if set(value) != required or value["audience"] != AUDIENCE:
        raise ValueError("peer_policy_fields")
    for name in ("driver_versions", "vbios_versions"):
        if type(value[name]) is not list or not value[name]:
            raise ValueError("peer_hardware_policy_required")
    if type(value["image_digest"]) is not str or not re.fullmatch(
        r"sha256:[0-9a-f]{64}", value["image_digest"]
    ):
        raise ValueError("peer_image_pin")
    return AttestationPolicy(
        **{
            **value,
            "driver_versions": tuple(value["driver_versions"]),
            "vbios_versions": tuple(value["vbios_versions"]),
        }
    )


def validate_config(value):
    required = {
        "run_id",
        "expires_at",
        "case_ids",
        "peer_url",
        "peer_policy",
        "view_key",
    }
    optional = {"max_concurrency", "storage_interval_seconds"}
    if type(value) is not dict or not (required <= set(value) <= required | optional):
        raise ValueError("workload_config")
    if (
        type(value["expires_at"]) is not int
        or not time.time() + 30 < value["expires_at"] <= time.time() + 14400
        or type(value["case_ids"]) is not list
        or not 1 <= len(value["case_ids"]) <= 256
        or any(type(x) is not str or not 1 <= len(x) <= 128 for x in value["case_ids"])
        or len(set(value["case_ids"])) != len(value["case_ids"])
    ):
        raise ValueError("workload_limits")
    if "max_concurrency" in value and (
        type(value["max_concurrency"]) is not int
        or not 1 <= value["max_concurrency"] <= 12
    ):
        raise ValueError("workload_concurrency")
    if "storage_interval_seconds" in value:
        interval = value["storage_interval_seconds"]
        if interval is not None and (
            type(interval) not in (int, float)
            or not math.isfinite(interval)
            or not 0 < interval <= 60
        ):
            raise ValueError("workload_storage_interval")
    if type(value["run_id"]) is not str or len(value["run_id"]) != 32:
        raise ValueError("run_id")
    bytes.fromhex(value["run_id"])
    if type(value["view_key"]) is not str or len(value["view_key"]) != 64:
        raise ValueError("view_key")
    bytes.fromhex(value["view_key"])
    if type(value["peer_url"]) is not str or not value["peer_url"].startswith(
        ("http://", "https://")
    ):
        raise ValueError("peer_url")
    parse_policy(value["peer_policy"])
    return value


class LazyPeer:
    def __init__(self, url, role, policy):
        self.client = AttestedClient(
            url,
            server_role=("ranker" if role == "builder" else "builder"),
            policy=policy,
            workload_role=role,
        )
        self.lock = threading.Lock()

    def post(self, path, payload):
        with self.lock:
            if not self.client.started:
                self.client.connect()
            return self.client.post(path, payload)

    def snapshot(self):
        return self.client.measurements.snapshot()

    def close(self):
        self.client.close()


class LazyPeerPool:
    def __init__(self, url, role, policy, max_size):
        self.url, self.role, self.policy, self.max_size = url, role, policy, max_size
        self.pool = queue.Queue()
        self.clients = []
        self.lock = threading.Lock()

    def _acquire(self):
        try:
            return self.pool.get_nowait()
        except queue.Empty:
            pass
        with self.lock:
            if len(self.clients) < self.max_size:
                c = AttestedClient(
                    self.url,
                    server_role=("ranker" if self.role == "builder" else "builder"),
                    policy=self.policy,
                    workload_role=self.role,
                )
                c.connect()
                self.clients.append(c)
                return c
        return self.pool.get()

    def post(self, path, payload):
        c = self._acquire()
        try:
            return c.post(path, payload)
        finally:
            if not c.failed:
                self.pool.put(c)
            else:
                c.close()
                with self.lock:
                    if c in self.clients:
                        self.clients.remove(c)

    def snapshot(self):
        with self.lock:
            snaps = [c.measurements.snapshot() for c in self.clients]
        if not snaps:
            return {"pool_sessions": 0, "phases": {}}
        phases = {}
        for snap in snaps:
            for phase, row in snap.get("phases", {}).items():
                agg = phases.setdefault(
                    phase,
                    {
                        "requests": 0,
                        "request_body_bytes": 0,
                        "response_body_bytes": 0,
                        "missing_responses": 0,
                    },
                )
                for k in agg:
                    agg[k] += row.get(k, 0)
        return {"pool_sessions": len(snaps), "phases": phases}

    def close(self):
        with self.lock:
            clients = list(self.clients)
            self.clients.clear()
        for c in clients:
            c.close()


class Workload:
    def __init__(self, root, spec):
        self.root, self.role = Path(root), spec["role"]
        self.lock, self.stop = threading.RLock(), threading.Event()
        self.state, self.error, self.config = "unconfigured", None, None
        self.model = self.runtime = self.peer = self.model_process = self.inner = None
        self.local_controller_token, self.local_peer_token = (
            secrets.token_urlsafe(32),
            secrets.token_urlsafe(32),
        )
        self.rpc = RpcServer(
            self.role,
            bytes.fromhex(spec["controller_public"]),
            audience=AUDIENCE,
            dispatch=self.dispatch,
        )
        self.state_path = Path("/app-state/private-store")
        self.created = time.monotonic()
        self.server = None
        self.phase_seconds = {}
        self.ready_at = None
        self.active_cases = set()
        self.research_results = {}
        self.decoding_changes = []
        self.debug_retried_attempts = set()
        self._schema = self._tokenizer = self._settings = None

    @property
    def active_case(self):
        with self.lock:
            return next(iter(self.active_cases), None)

    @active_case.setter
    def active_case(self, value):
        with self.lock:
            self.active_cases.clear()
            if value is not None:
                self.active_cases.add(value)

    @contextmanager
    def phase(self, name):
        start = time.monotonic()
        try:
            yield
        finally:
            with self.lock:
                self.phase_seconds[name] = time.monotonic() - start

    def metrics(self):
        with self.lock:
            value = {
                "role": self.role,
                "state": self.state,
                "active_case": self.active_case,
                "server_unix_time": time.time(),
                "decoding_changes": list(self.decoding_changes),
                "workload_alive_seconds": time.monotonic() - self.created,
                "startup_phase_seconds": dict(self.phase_seconds),
                "ready_elapsed_seconds": time.monotonic() - self.ready_at
                if self.ready_at is not None
                else None,
                "scope": "Trusted controller-only measurements; not GPU utilization or VM billed lifetime.",
            }
        if self.model is not None:
            with self.model.lock:
                records = list(self.model.records)
            value["inference"] = inference_summary(records)
            diagnostic_fields = {"stage", "attempt", "ok", "error", "seconds", "finish_reason",
                                 "output_mode", "max_new_tokens", "prompt_sha256", "content_chars", "whitespace_chars",
                                 "trailing_whitespace_chars", "parseable_json"}
            value["recent_inference_diagnostics"] = [
                {k: v for k, v in record.items() if k in diagnostic_fields}
                for record in records[-12:]
            ]
        if self.peer is not None:
            value["outbound_peer_rpc"] = (
                self.peer.snapshot()
                if hasattr(self.peer, "snapshot")
                else self.peer.client.measurements.snapshot()
            )
        if self.runtime is not None:
            value["shared_storage"] = self.runtime.snapshot()
        return value

    def configure(self, value):
        value = validate_config(value)
        with self.lock:
            if self.state != "unconfigured":
                raise ValueError("workload_already_configured")
            self.rpc.set_peer_policy(parse_policy(value["peer_policy"]))
            self.config, self.state = value, "loading_model"
        threading.Thread(target=self.initialize, daemon=True).start()

    def initialize(self):
        try:
            scratch = Path("/run/bento")
            require_tmpfs(scratch)
            settings = json.loads((self.root / "deploy/inference.json").read_text())
            with self.phase("model_download_and_hash_verification"):
                prepare_model(self.root / "deploy/model-lock.json", scratch / "model")
            if self.stop.is_set() or time.time() >= self.config["expires_at"]:
                raise ValueError("startup_deadline")
            api_key = secrets.token_urlsafe(32)
            command = [
                "python3",
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                str(scratch / "model"),
                "--served-model-name",
                settings["served_model_name"],
                "--api-key",
                api_key,
                *settings["vllm_args"],
            ]
            with self.phase("model_process_start_to_health"):
                self.model_process = subprocess.Popen(
                    command,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                with httpx.Client(timeout=5) as probe:
                    while (
                        not self.stop.is_set()
                        and time.time() < self.config["expires_at"]
                    ):
                        if self.model_process.poll() is not None:
                            raise ValueError("model_server_exited")
                        try:
                            if (
                                probe.get("http://127.0.0.1:8000/health").status_code
                                == 200
                            ):
                                break
                        except httpx.HTTPError:
                            pass
                        self.stop.wait(2)
                    else:
                        raise ValueError("model_startup_deadline")
            tokenizer = PinnedTokenizer(self.root / "tokenizer")
            self.model = HttpJsonModel(
                "http://127.0.0.1:8000/v1",
                settings["served_model_name"],
                self.root / "prompts",
                live=True,
                api_key=api_key,
                tokenizer=tokenizer,
                context_limit=settings["context_limit"],
                max_new_tokens=settings["max_new_tokens"],
                timeout=settings["request_timeout_seconds"],
                output_mode=settings.get("output_mode", "typed_json"),
                max_attempts=settings["max_attempts_per_call"],
                max_calls=settings["builder_attempt_budget"]
                if self.role == "builder"
                else settings["ranker_attempt_budget_including_attacker"],
            )
            schema = FeatureSchema(self.root / "schemas/food-v1.json")
            # One public call per service is included in the deployment attempt budget.
            with self.phase("public_warmup"):
                extract_candidate_features(
                    [
                        {
                            "id": "public-smoke",
                            "title": "Fictional plain rice",
                            "description": "A small bag of plain rice.",
                        }
                    ],
                    schema,
                    "Food",
                    self.model,
                )
            with self.phase("service_and_storage_initialization"):
                self.install_services(schema, tokenizer, settings)
        except Exception as exc:
            with self.lock:
                self.state, self.error = "failed", type(exc).__name__

    def install_services(self, schema, tokenizer, settings):
        self._schema, self._tokenizer, self._settings = schema, tokenizer, settings
        max_concurrency = self.config.get("max_concurrency", 1)
        if self.role == "builder" and max_concurrency > 1:
            self.peer = LazyPeerPool(
                self.config["peer_url"],
                self.role,
                parse_policy(self.config["peer_policy"]),
                max_concurrency,
            )
        else:
            self.peer = LazyPeer(
                self.config["peer_url"],
                self.role,
                parse_policy(self.config["peer_policy"]),
            )
        frames = TransportProfile.load(self.root / "config/transport-v2.json").channel(
            "view", bytes.fromhex(self.config["view_key"]), self.config["run_id"]
        )
        storage_interval = (
            self.config["storage_interval_seconds"]
            if "storage_interval_seconds" in self.config
            else settings["storage_interval_seconds"]
        )
        if self.role == "builder":
            self.runtime = SharedRuntime(
                self.config["case_ids"],
                path=self.state_path,
                model=self.model,
                schema=schema,
                storage_interval=storage_interval,
            )
            self.inner = create_research_builder_app(
                self.runtime,
                controller_token=self.local_controller_token,
                ranker_token=self.local_peer_token,
                frame_sender=frames,
                remote_ranking=lambda payload: self.peer.post(
                    "/research/rank", payload
                ).json(),
                count_tokens=tokenizer.count,
                directory=Path("/run/bento/unused-results"),
                max_reviews=settings["max_reviews_per_batch"],
                max_batch_tokens=settings["max_batch_tokens"],
                model_mode="live",
                enabled=True,
                max_concurrency=max_concurrency,
            )
        else:
            self.inner = create_research_ranker_app(
                builder_token=self.local_peer_token,
                allowed_cases=self.config["case_ids"],
                fetch_view=ResearchViewFetcher(self.peer, frames),
                ranker_model=self.model,
                attacker_model=self.model,
                schema=schema,
                enabled=True,
                max_concurrency=max_concurrency,
            )
        with self.lock:
            self.ready_at = time.monotonic()
            self.state = "ready"

    def reconfigure(self, value):
        value = validate_config(value)
        with self.lock:
            if (
                self.state != "ready"
                or self.active_cases
                or self.stop.is_set()
                or self._schema is None
            ):
                raise RuntimeError("service_not_idle")
            self.state = "reconfiguring"
        try:
            if self.runtime is not None:
                self.runtime.close()
                self.runtime = None
            if self.role == "builder":
                self.state_path.unlink(missing_ok=True)
            if self.peer is not None:
                self.peer.close()
                self.peer = None
            with self.rpc.lock:
                self.rpc.peer_policy = parse_policy(value["peer_policy"])
            with self.lock:
                self.config = value
                self.research_results.clear()
                self.debug_retried_attempts.clear()
            self.install_services(self._schema, self._tokenizer, self._settings)
        except Exception as exc:
            with self.lock:
                self.state, self.error = "failed", type(exc).__name__
            raise

    async def dispatch(self, principal, path, payload):
        def response(status, value):
            return status, wire_json(value).encode()

        if principal == "controller":
            if path == "/debug/inference-options":
                with self.lock:
                    if (self.state != "ready" or self.active_case is not None
                            or self.stop.is_set() or time.time() >= self.config["expires_at"]):
                        return response(409, {"error": "service_not_idle"})
                    stages = {"propose", "revise", "direct", "enum", "cascade", "audit", "rank", "attacker", "features"}
                    if (not payload or not set(payload) <= {"output_mode", "max_new_tokens", "prompt_overrides"}
                            or len(self.decoding_changes) >= 16):
                        return response(422, {"error": "invalid_decoding_options"})
                    mode = payload.get("output_mode", getattr(self.model, "output_mode", "compact_json"))
                    tokens = payload.get("max_new_tokens", getattr(self.model, "max_new_tokens", 2048))
                    prompts = payload.get("prompt_overrides", {})
                    if (type(mode) is not str or mode not in {"compact_json", "json_object", "plain_json", "typed_json"}
                            or type(tokens) is not int or not 128 <= tokens <= 4096
                            or type(prompts) is not dict or not set(prompts) <= stages
                            or any(type(v) is not str or not 1 <= len(v) <= 16000 for v in prompts.values())):
                        return response(422, {"error": "invalid_decoding_options"})
                    self.model.output_mode, self.model.max_new_tokens = mode, tokens
                    if not hasattr(self.model, "prompt_overrides"):
                        self.model.prompt_overrides = {}
                    self.model.prompt_overrides.update(prompts)
                    self.decoding_changes.append({"output_mode": mode, "max_new_tokens": tokens,
                        "prompt_sha256": {k: hashlib.sha256(v.encode()).hexdigest() for k,v in self.model.prompt_overrides.items()},
                        "changed_at": time.time()})
                    return response(200, self.decoding_changes[-1])
            if path == "/debug/last-failure":
                if not self.model or payload:
                    return response(422, {"error": "invalid_debug_request"})
                with self.model.lock:
                    return response(200, {"failure": getattr(self.model, "last_failed_response", None)})
            if path == "/debug/retry-last-failure":
                with self.lock:
                    if (self.state != "ready" or self.active_case is not None or self.stop.is_set()
                            or time.time() >= self.config["expires_at"]):
                        return response(409, {"error": "service_not_idle"})
                    failed = getattr(self.model, "last_failed_request", None)
                    if (not failed or set(payload) != {"attempt"} or type(payload["attempt"]) is not int
                            or payload["attempt"] != failed["attempt"] or payload["attempt"] in self.debug_retried_attempts):
                        return response(409, {"error": "failure_not_available_for_retry"})
                    self.debug_retried_attempts.add(payload["attempt"])
                    self.active_case = "__diagnostic_retry__"
                try:
                    value = await asyncio.to_thread(self.model.complete, failed["stage"], failed["payload"])
                    return response(200, {"ok": True, "stage": failed["stage"], "value": value,
                        "scope": "Diagnostic only; does not rewrite completed experiment results."})
                except Exception as exc:
                    return response(200, {"ok": False, "error": type(exc).__name__})
                finally:
                    with self.lock:
                        self.active_case = None
            if path == "/research/result" and self.role == "builder":
                with self.lock:
                    if (not self.config or set(payload) != {"case_id"}
                            or payload["case_id"] not in self.config["case_ids"]):
                        return response(403, {"error": "case_not_registered"})
                    ident = payload["case_id"]
                    if ident in self.research_results:
                        return response(200, {"state": "completed", **self.research_results[ident]})
                    return response(202, {"state": "running" if ident in self.active_cases else "not_started"})
            if path == "/session/reconfigure":
                try:
                    await asyncio.to_thread(self.reconfigure, payload)
                    return response(
                        200,
                        {
                            "state": self.state,
                            "run_id": self.config["run_id"],
                            "cases": len(self.config["case_ids"]),
                            "max_concurrency": self.config.get("max_concurrency", 1),
                        },
                    )
                except RuntimeError:
                    return response(409, {"error": "service_not_idle"})
                except (ValueError, KeyError, TypeError):
                    return response(422, {"error": "configuration_rejected"})
            if path == "/configure":
                try:
                    self.configure(payload)
                    return response(202, {"state": "loading_model"})
                except (ValueError, KeyError, TypeError):
                    return response(422, {"error": "configuration_rejected"})
            if path == "/status":
                with self.lock:
                    return response(
                        200,
                        {
                            "state": self.state,
                            "error": self.error,
                            "role": self.role,
                            "inference_attempts": self.model.attempts
                            if self.model
                            else 0,
                        },
                    )
            if path == "/metrics":
                return response(200, self.metrics())
            if path == "/shutdown":
                self.stop.set()
                return response(200, {"stopping": True})
        with self.lock:
            if (
                self.state != "ready"
                or self.stop.is_set()
                or time.time() >= self.config["expires_at"]
            ):
                return response(503, {"error": "workload_unavailable"})
        allowed = (
            {("controller", "/research/run"), ("ranker", "/research/view")}
            if self.role == "builder"
            else {("builder", "/research/rank")}
        )
        if (principal, path) not in allowed:
            return response(403, {"error": "unauthorized"})
        token = (
            self.local_controller_token
            if principal == "controller"
            else self.local_peer_token
        )
        is_case = path in {"/research/run", "/research/rank"}
        case_id = payload.get("case_id") if is_case else None
        if is_case:
            with self.lock:
                limit = self.config.get("max_concurrency", 1)
                if len(self.active_cases) >= limit or case_id in self.active_cases:
                    return response(409, {"error": "research_case_in_progress"})
                self.active_cases.add(case_id)
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.inner),
                base_url="http://internal",
                timeout=None,
            ) as client:
                result = await client.post(
                    path, json=payload, headers={"Authorization": f"Bearer {token}"}
                )
            if path == "/research/run" and result.status_code == 200:
                with self.lock:
                    self.research_results[payload["case_id"]] = {
                        "http_status": result.status_code, "result": result.json()}
            return result.status_code, result.content
        finally:
            if is_case:
                with self.lock:
                    self.active_cases.discard(case_id)

    def watch(self):
        while not self.stop.wait(1):
            deadline = self.config["expires_at"] if self.config else None
            if (
                deadline and time.time() >= deadline
            ) or time.monotonic() - self.created >= 14400:
                self.stop.set()
        if self.server:
            self.server.should_exit = True

    def close(self):
        self.stop.set()
        if self.model_process and self.model_process.poll() is None:
            os.killpg(self.model_process.pid, signal.SIGTERM)
            try:
                self.model_process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(self.model_process.pid, signal.SIGKILL)
                self.model_process.wait(timeout=5)
        if self.runtime:
            self.runtime.close()
        if self.model:
            self.model.close()
        if self.peer:
            self.peer.close()


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    require_tmpfs("/run/bento")
    for name in ("tmp", "cache", "vllm", "hf"):
        Path("/run/bento", name).mkdir(exist_ok=True)
    root = Path("/app")
    spec = json.loads((root / "deploy/service-spec.json").read_text())
    workload = Workload(root, spec)
    workload.server = uvicorn.Server(
        uvicorn.Config(
            create_rpc_app(workload.rpc),
            host="0.0.0.0",
            port=8080,
            log_level="critical",
            access_log=False,
        )
    )
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: workload.stop.set())
    threading.Thread(target=workload.watch, daemon=True).start()
    try:
        workload.server.run()
    finally:
        workload.close()


if __name__ == "__main__":
    main()
