"""Isolated research service factories; never mount on the public app services.

Full GUM is intentionally available only to the experiment Ranker. The controller
gets rankings and measurements, not view text. This is not a production bootstrap:
TLS/bearer credentials alone do not establish attested workload identity.
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
import uuid
from urllib.parse import urlparse
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import Field

from bento.batching import wire_json
from bento.cascades import CONDITIONS
from bento.eval.runner import rank_conditions, run_case, validate_case
from bento.inference import CURRENT_CASE_ID
from bento.services import Candidate, StrictRequest, identity


class ResearchCase(StrictRequest):
    case_id: str = Field(min_length=1, max_length=128)
    pair_id: str | None = None
    split: str | None = None
    source_category: str | None = None
    target_view: Literal["Food"] = "Food"
    cutoff: int
    source_observations: list[dict] = Field(min_length=1, max_length=40)
    candidates: list[Candidate] = Field(min_length=1, max_length=20)
    task: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(ge=1, le=20)


class ResearchRanking(StrictRequest):
    case_id: str = Field(min_length=1, max_length=128)
    candidates: list[Candidate] = Field(min_length=1, max_length=20)
    task: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(ge=1, le=20)


class ResearchView(StrictRequest):
    case_id: str
    condition: str


def research_app(name, enabled):
    if enabled is not True:
        raise ValueError("explicit_research_only_opt_in_required")
    return FastAPI(title=name, docs_url=None, redoc_url=None, openapi_url=None)


class ResearchClient:
    """No automatic retries: an uncertain response must not repeat paid work."""

    def __init__(self, url, token, *, client=None, timeout=600):
        import httpx

        parsed = urlparse(url)
        if parsed.scheme != "https" and not (
            parsed.scheme == "http"
            and parsed.hostname in {"127.0.0.1", "localhost", "testserver"}
        ):
            raise ValueError("research_transport_requires_tls_or_loopback")
        self.url, self.token = url.rstrip("/"), token
        self.client = client or httpx.Client(timeout=timeout)
        self.owns_client = client is None

    def post(self, path, payload):
        response = self.client.post(
            self.url + path,
            json=payload,
            headers={"Authorization": f"Bearer {self.token}"},
        )
        response.raise_for_status()
        return response

    def close(self):
        if self.owns_client:
            self.client.close()


class ResearchViewFetcher:
    def __init__(self, client, frame_receiver):
        self.client, self.receiver = client, frame_receiver
        self.lock = threading.Lock()

    def __call__(self, case_id, condition):
        # Sequential decryption matches the channel's replay-protected sequence.
        with self.lock:
            response = self.client.post(
                "/research/view", {"case_id": case_id, "condition": condition}
            )
            raw = self.receiver.open(response.content)
            record = json.loads(raw)
            record["capacity"].update(
                view_frame_bytes=len(response.content),
                view_wrapper_bytes=len(raw),
                view_padding_and_encryption_bytes=len(response.content) - len(raw),
            )
            if record["case_id"] != case_id or record["condition"] != condition:
                raise ValueError("research_view_binding")
            return record


def create_research_builder_app(
    runtime,
    *,
    controller_token,
    ranker_token,
    frame_sender,
    remote_ranking,
    count_tokens,
    directory,
    max_reviews=8,
    max_batch_tokens=4096,
    model_mode="fixture",
    enabled=False,
    max_concurrency=1,
):
    app = research_app("Bento Research Builder", enabled)
    if controller_token == ranker_token:
        raise ValueError("research_role_credentials_must_differ")
    if type(max_concurrency) is not int or not 1 <= max_concurrency <= 12:
        raise ValueError("max_concurrency")
    # The encrypted wrapper carries case/condition binding and storage metadata.
    max_json = max(
        len(record["addresses"]) * runtime.store.chunk_bytes - 8
        for (_, name), record in runtime.store.records.items()
        if name.startswith("Food:")
    )
    wrapper = {
        "case_id": "x" * 128,
        "condition": max(CONDITIONS, key=len),
        "context": None,
        "capacity": {
            "reserved_view_bytes": max_json + 8,
            "read_accesses": runtime.store.read_budget,
        },
    }
    if max_json + len(wire_json(wrapper).encode()) > frame_sender.payload_capacity:
        raise ValueError("research_view_transport_capacity")
    gate = threading.Semaphore(max_concurrency)
    state_lock = threading.RLock()
    active_cases = {}

    @app.post("/research/run")
    def run(request: ResearchCase, authorization: str | None = Header(default=None)):
        identity(authorization, {controller_token: "controller"})
        case = request.model_dump(exclude_none=True)
        try:
            validate_case(case)
            if request.top_k > len(request.candidates):
                raise ValueError("top_k")
        except ValueError:
            raise HTTPException(422, "invalid model input")
        if request.case_id not in runtime.users:
            raise HTTPException(403, "case not registered")
        if not gate.acquire(blocking=False):
            raise HTTPException(409, "research case in progress")
        try:
            with runtime.case_lock:
                if request.case_id in runtime.started_cases:
                    raise HTTPException(409, "case already started; no automatic rerun")
            with state_lock:
                active_cases[request.case_id] = {"ready": False, "served": set()}

            def rank_remote(payload):
                # Called by run_case only after all batches and the single final refresh.
                with state_lock:
                    active_cases[request.case_id]["ready"] = True
                return remote_ranking(payload)

            try:
                return run_case(
                    case,
                    builder_model=runtime.model,
                    ranker_model=None,
                    attacker_model=None,
                    schema=runtime.schema,
                    count_tokens=count_tokens,
                    directory=Path(directory) / uuid.uuid4().hex,
                    max_reviews=max_reviews,
                    max_batch_tokens=max_batch_tokens,
                    model_mode=model_mode,
                    shared_runtime=runtime,
                    remote_ranking=rank_remote,
                    persist_result=False,
                    allow_concurrent=(max_concurrency > 1),
                )
            except ValueError:
                # Validation before any model work is also a visible case failure.
                raise HTTPException(422, "research input unavailable")
        finally:
            with state_lock:
                active_cases.pop(request.case_id, None)
            gate.release()

    @app.post("/research/view")
    def view(request: ResearchView, authorization: str | None = Header(default=None)):
        identity(authorization, {ranker_token: "research-ranker"})
        with state_lock:
            entry = active_cases.get(request.case_id)
            if (
                entry is None
                or not entry["ready"]
                or request.condition not in CONDITIONS
                or request.condition in entry["served"]
            ):
                raise HTTPException(403, "research view unavailable")
            # One retrieval per condition; no arbitrary user/view oracle.
            entry["served"].add(request.condition)
            context = runtime.builder.experiment_view(
                request.case_id, request.condition
            )
            reserved = (
                len(
                    runtime.store.records[
                        (request.case_id, f"Food:{request.condition}")
                    ]["addresses"]
                )
                * runtime.store.chunk_bytes
            )
            record = {
                **request.model_dump(),
                "context": context,
                "capacity": {
                    "reserved_view_bytes": reserved,
                    "read_accesses": runtime.store.read_budget,
                },
            }
            return Response(
                content=frame_sender.seal(wire_json(record).encode()),
                media_type="application/octet-stream",
            )

    return app


def create_research_ranker_app(
    *,
    builder_token,
    allowed_cases,
    fetch_view,
    ranker_model,
    attacker_model,
    schema,
    enabled=False,
    max_concurrency=1,
):
    app = research_app("Bento Research Ranker", enabled)
    if type(max_concurrency) is not int or not 1 <= max_concurrency <= 12:
        raise ValueError("max_concurrency")
    allowed_cases, started = frozenset(allowed_cases), set()
    gate = threading.Semaphore(max_concurrency)
    started_lock = threading.Lock()

    @app.post("/research/rank")
    def rank(
        request: ResearchRanking, authorization: str | None = Header(default=None)
    ):
        identity(authorization, {builder_token: "research-builder"})
        if request.case_id not in allowed_cases:
            raise HTTPException(403, "case not registered")
        ids = [c.id for c in request.candidates]
        if len(ids) != len(set(ids)) or request.top_k > len(ids):
            raise HTTPException(422, "invalid candidates")
        if not gate.acquire(blocking=False):
            raise HTTPException(409, "research case in progress")
        clients = {}
        case_token = CURRENT_CASE_ID.set(request.case_id)
        try:
            with started_lock:
                if request.case_id in started:
                    raise HTTPException(409, "case already started; no automatic rerun")
                started.add(request.case_id)
            for role, model in (("ranker", ranker_model), ("attacker", attacker_model)):
                if (
                    model is not None
                    and hasattr(model, "records")
                    and id(model) not in clients
                ):
                    clients[id(model)] = (role, model, len(model.records))
            capacities = {}

            def fetch(condition):
                record = fetch_view(request.case_id, condition)
                capacities[condition] = record["capacity"]
                return record["context"]

            try:
                result = rank_conditions(
                    request.model_dump(),
                    fetch_view=fetch,
                    view_capacity=lambda condition: capacities[condition],
                    ranker_model=ranker_model,
                    attacker_model=attacker_model,
                    schema=schema,
                )
            except Exception as exc:
                result = {
                    "conditions": {
                        c: {"ok": False, "error": type(exc).__name__}
                        for c in CONDITIONS
                    },
                    "view_storage": {},
                }
            concurrent = max_concurrency > 1
            result["remote_inference_attempts"] = [
                {"client_role": role, **record}
                for role, model, offset in clients.values()
                for record in model.records[offset:]
                if not concurrent or record.get("case_id") in (None, request.case_id)
            ]
            return result
        finally:
            CURRENT_CASE_ID.reset(case_token)
            gate.release()

    return app
