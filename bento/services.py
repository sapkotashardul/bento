"""Separate ASGI service factories. Local tests do not provide TEE attestation."""

from __future__ import annotations

import hmac
import json
import threading
from urllib.parse import urlparse

from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from bento.batching import wire_json
from bento.protocol import ProtocolError
from bento.ranker import extract_candidate_features


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class FetchRequest(StrictRequest):
    user: str
    app: str
    grant: str


class IngestRequest(StrictRequest):
    user: str
    observations: list[dict] = Field(max_length=40)
    as_of: int


class Candidate(StrictRequest):
    id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=1400)


class RankRequest(StrictRequest):
    user: str
    grant: str
    candidates: list[Candidate] = Field(min_length=5, max_length=20)
    task: str = Field(max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


def identity(authorization, tokens):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "authentication required")
    supplied = authorization[7:]
    for token, subject in tokens.items():
        if hmac.compare_digest(supplied, token):
            return subject
    raise HTTPException(401, "authentication required")


def create_builder_app(builder, *, device_tokens, ranker_token, frame_sender):
    capacities = [
        len(record["addresses"]) * builder.store.chunk_bytes
        for (_, view), record in builder.store.records.items()
        if view == f"{builder.target}:{builder.condition}"
    ]
    if (
        not capacities
        or max(capacities) > frame_sender.frames * frame_sender.codec.max_payload
    ):
        raise ValueError("view_transport_capacity")
    app = FastAPI(
        title="Bento Builder", docs_url=None, redoc_url=None, openapi_url=None
    )

    @app.post("/ingest")
    def ingest(
        request: IngestRequest, authorization: str | None = Header(default=None)
    ):
        user = identity(authorization, device_tokens)
        if user != request.user:
            raise HTTPException(403, "unauthorized")
        if any(
            type(o.get("timestamp")) is not int or o["timestamp"] >= request.as_of
            for o in request.observations
        ):
            raise HTTPException(422, "invalid observation timeline")
        return builder.ingest(user, request.observations, as_of=request.as_of)

    @app.post("/view")
    def view(request: FetchRequest, authorization: str | None = Header(default=None)):
        identity(authorization, {ranker_token: "ranker"})
        try:
            value = builder.fetch(
                user=request.user, app=request.app, grant=request.grant
            )
            return Response(
                content=frame_sender.seal(wire_json(value).encode()),
                media_type="application/octet-stream",
            )
        except (ProtocolError, KeyError):
            raise HTTPException(403, "view unavailable")

    return app


class RemoteViewFetcher:
    def __init__(self, url, token, frame_receiver, client=None):
        import httpx

        parsed = urlparse(url)
        if parsed.scheme != "https" and not (
            parsed.scheme == "http"
            and parsed.hostname in {"localhost", "127.0.0.1", "testserver"}
        ):
            raise ValueError("builder_transport")
        self.url, self.token, self.receiver = url.rstrip("/"), token, frame_receiver
        self.client = client or httpx.Client(timeout=60)
        self.lock = threading.Lock()

    def __call__(self, **request):
        with self.lock:
            response = self.client.post(
                self.url + "/view",
                json=request,
                headers={"Authorization": f"Bearer {self.token}"},
            )
            response.raise_for_status()
            return json.loads(self.receiver.open(response.content))


def create_ranker_app(ranker, *, app_tokens, schema, target="Food"):
    app = FastAPI(title="Bento Ranker", docs_url=None, redoc_url=None, openapi_url=None)

    @app.post("/rank")
    def rank(request: RankRequest, authorization: str | None = Header(default=None)):
        app_id = identity(authorization, app_tokens)
        try:
            context = ranker.fetch_view(
                user=request.user, app=app_id, grant=request.grant
            )
            candidates = [c.model_dump() for c in request.candidates]
            features = extract_candidate_features(
                candidates, schema, target, ranker.model
            )
            result = ranker.rank_context(
                context, candidates, request.task, request.top_k, features
            )
            return {"ids": result["top_ids"]}
        except (ProtocolError, KeyError, ValueError):
            raise HTTPException(422, "ranking unavailable")

    return app
