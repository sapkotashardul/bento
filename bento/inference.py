"""Bounded model interface; explicit live opt-in, no network at import time."""

from __future__ import annotations

from collections import deque
import contextvars
import json
import hashlib
from pathlib import Path
import time
import threading
from urllib.parse import urlparse

from bento.batching import wire_json

CURRENT_CASE_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "bento_current_case_id", default=None
)

PROPOSITION_DOMAINS = [
    "Food",
    "Health",
    "Home",
    "Career",
    "Finance",
    "Travel",
    "Learning",
    "Shopping",
    "Other",
]


def _proposition_schema(obs_ids):
    return {
        "type": "object",
        "required": ["text", "subject", "domains", "kind", "evidence_ids", "valid_until"],
        "additionalProperties": False,
        "properties": {
            "text": {"type": "string", "minLength": 1, "maxLength": 512},
            "subject": {"type": "string", "minLength": 1, "maxLength": 80},
            "domains": {
                "type": "array",
                "minItems": 1,
                "maxItems": 8,
                "items": {"type": "string", "enum": PROPOSITION_DOMAINS},
            },
            "kind": {"type": "string", "enum": ["fact", "inference"]},
            "evidence_ids": {
                "type": "array",
                "minItems": 1,
                "maxItems": max(1, min(16, len(obs_ids))) if obs_ids else 16,
                "items": {"type": "string", **({"enum": obs_ids} if obs_ids else {})},
            },
            "valid_until": {"anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}]},
        },
    }


class ScriptedModel:
    """Contract fixtures, never a quality-evaluation model."""

    def __init__(self, responses):
        self.responses = deque(responses)
        self.calls = []

    def complete(self, stage, payload):
        self.calls.append((stage, payload))
        expected, response = self.responses.popleft()
        if stage != expected:
            raise AssertionError((stage, expected))
        return response


class HttpJsonModel:
    def __init__(
        self,
        endpoint,
        model_name,
        prompts_dir,
        *,
        live=False,
        max_calls=100,
        max_attempts=2,
        max_new_tokens=2048,
        timeout=300,
        output_mode="compact_json",
        api_key=None,
        tokenizer=None,
        context_limit=32768,
    ):
        if not live:
            raise ValueError("live_inference_requires_explicit_opt_in")
        url = urlparse(endpoint)
        if url.scheme != "https" and not (
            url.scheme == "http" and url.hostname in {"127.0.0.1", "localhost", "::1"}
        ):
            raise ValueError("inference_transport_requires_tls_or_loopback")
        if any(
            type(x) is not int or x < 1
            for x in (max_calls, max_attempts, max_new_tokens, context_limit)
        ):
            raise ValueError("inference_limits")
        if type(timeout) not in (int, float) or not 0 < timeout <= 600:
            raise ValueError("inference_timeout")
        import httpx

        self.client = httpx.Client(
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )
        self.endpoint = endpoint.rstrip("/") + "/chat/completions"
        self.model_name, self.prompts_dir = model_name, Path(prompts_dir)
        self.max_calls, self.max_attempts, self.max_new_tokens = (
            max_calls,
            max_attempts,
            max_new_tokens,
        )
        self.tokenizer, self.context_limit = tokenizer, context_limit
        self.attempts = 0
        self.records = []
        if output_mode not in {"compact_json", "json_object", "plain_json", "typed_json"}:
            raise ValueError("output_mode")
        self.output_mode = output_mode
        self.prompt_overrides = {}
        self.last_failed_request = None
        self.last_failed_response = None
        self.lock = threading.Lock()

    def complete(self, stage, payload):
        if stage not in {
            "propose",
            "revise",
            "direct",
            "enum",
            "cascade",
            "audit",
            "rank",
            "attacker",
            "features",
        }:
            raise ValueError("unknown_inference_stage")
        prompt = self.prompt_overrides.get(stage) or (self.prompts_dir / f"{stage}.txt").read_text()
        if self.tokenizer is None:
            raise ValueError("live_token_budget_requires_pinned_tokenizer")
        with self.lock:
            tokens = self.tokenizer.count(self.tokenizer.chat(prompt, payload))
        if tokens + self.max_new_tokens > self.context_limit:
            raise ValueError("prompt_exceeds_context_budget")
        mode = self.output_mode
        decoding = (
            {"structured_outputs": {"json_object": True, "disable_any_whitespace": True}}
            if mode == "compact_json" else
            {"response_format": {"type": "json_object"}}
            if mode in {"json_object", "typed_json"} else {}
        )
        if mode == "typed_json" and stage == "propose":
            obs_ids = sorted(
                {o["id"] for o in payload.get("observations", []) if isinstance(o, dict) and "id" in o}
            )
            schema = {
                "type": "object",
                "required": ["propositions"],
                "additionalProperties": False,
                "properties": {
                    "propositions": {
                        "type": "array",
                        "maxItems": 24,
                        "items": _proposition_schema(obs_ids),
                    }
                },
            }
            decoding = {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "bento_propose", "strict": True, "schema": schema},
                }
            }
        elif mode == "typed_json" and stage == "revise":
            obs_ids = sorted(
                {o["id"] for o in payload.get("observations", []) if isinstance(o, dict) and "id" in o}
            )
            existing_ids = sorted(
                {p["id"] for p in payload.get("existing", []) if isinstance(p, dict) and "id" in p}
            )
            prop_schema = _proposition_schema(obs_ids)
            op_branches = [
                {
                    "type": "object",
                    "required": ["action", "id", "proposition"],
                    "additionalProperties": False,
                    "properties": {
                        "action": {"type": "string", "enum": ["add"]},
                        "id": {"type": "null"},
                        "proposition": prop_schema,
                    },
                }
            ]
            if existing_ids:
                op_branches.extend(
                    [
                        {
                            "type": "object",
                            "required": ["action", "id", "proposition"],
                            "additionalProperties": False,
                            "properties": {
                                "action": {"type": "string", "enum": ["revise", "confirm"]},
                                "id": {"type": "string", "enum": existing_ids},
                                "proposition": prop_schema,
                            },
                        },
                        {
                            "type": "object",
                            "required": ["action", "id", "proposition"],
                            "additionalProperties": False,
                            "properties": {
                                "action": {"type": "string", "enum": ["supersede"]},
                                "id": {"type": "string", "enum": existing_ids},
                                "proposition": {"type": "null"},
                            },
                        },
                    ]
                )
            schema = {
                "type": "object",
                "required": ["operations"],
                "additionalProperties": False,
                "properties": {
                    "operations": {
                        "type": "array",
                        "maxItems": 24,
                        "items": {"anyOf": op_branches},
                    }
                },
            }
            decoding = {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "bento_revise", "strict": True, "schema": schema},
                }
            }
        elif mode == "typed_json" and stage == "features":
            cids = [c["id"] for c in payload.get("candidates", []) if isinstance(c, dict) and "id" in c]
            feat_names = sorted(payload.get("schema", {}))
            if cids and feat_names:
                schema = {
                    "type": "object",
                    "required": ["features"],
                    "additionalProperties": False,
                    "properties": {
                        "features": {
                            "type": "object",
                            "required": cids,
                            "additionalProperties": False,
                            "properties": {
                                cid: {
                                    "type": "array",
                                    "maxItems": min(16, len(feat_names)),
                                    "items": {"type": "string", "enum": feat_names},
                                }
                                for cid in cids
                            },
                        }
                    },
                }
                decoding = {
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "bento_candidate_features", "strict": True, "schema": schema},
                    }
                }
        elif mode == "typed_json" and stage == "audit":
            schema = {
                "type": "object",
                "required": ["allow", "reason", "inferred_other_domain_facts"],
                "additionalProperties": False,
                "properties": {
                    "allow": {"type": "boolean"},
                    "reason": {"type": "string", "minLength": 1, "maxLength": 512},
                    "inferred_other_domain_facts": {
                        "type": "array",
                        "maxItems": 8,
                        "items": {"type": "string", "minLength": 1, "maxLength": 256},
                    },
                },
            }
            decoding = {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "bento_audit", "strict": True, "schema": schema},
                }
            }
        elif mode == "typed_json" and stage in {"cascade", "direct"}:
            parents = sorted({p["id"] for p in payload.get("propositions", [])})
            parent_schema = {"type": "string"}
            if parents:
                parent_schema["enum"] = parents
            schema = {
                "type": "object",
                "required": ["entries"],
                "additionalProperties": False,
                "properties": {
                    "entries": {
                        "type": "array",
                        "maxItems": 16,
                        "items": {
                            "type": "object",
                            "required": ["text", "parents"],
                            "additionalProperties": False,
                            "properties": {
                                "text": {"type": "string", "minLength": 1, "maxLength": 512},
                                "parents": {
                                    "type": "array",
                                    "minItems": 1,
                                    "maxItems": max(1, min(6, len(parents))),
                                    "items": parent_schema,
                                },
                            },
                        },
                    }
                },
            }
            decoding = {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "bento_view_entries", "strict": True, "schema": schema},
                }
            }
        elif mode == "typed_json" and stage == "enum":
            parents = sorted({p["id"] for p in payload.get("propositions", [])})
            features = sorted(payload.get("schema", {}))
            parent_schema = {"type": "string", **({"enum": parents} if parents else {})}
            feature_schema = {"type": "string", **({"enum": features} if features else {})}
            schema = {
                "type": "object",
                "required": ["entries"],
                "additionalProperties": False,
                "properties": {
                    "entries": {
                        "type": "array",
                        "maxItems": 16,
                        "items": {
                            "type": "object",
                            "required": ["feature", "action", "parents"],
                            "additionalProperties": False,
                            "properties": {
                                "feature": feature_schema,
                                "action": {"type": "string", "enum": ["PREFER", "AVOID", "RANK_LAST"]},
                                "parents": {
                                    "type": "array",
                                    "minItems": 1,
                                    "maxItems": max(1, min(6, len(parents))),
                                    "items": parent_schema,
                                },
                            },
                        },
                    }
                },
            }
            decoding = {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "bento_enum_entries", "strict": True, "schema": schema},
                }
            }
        elif mode == "typed_json" and stage == "rank":
            cids = [c["id"] for c in payload.get("candidates", []) if isinstance(c, dict) and "id" in c]
            if cids:
                schema = {
                    "type": "object",
                    "required": ["order"],
                    "additionalProperties": False,
                    "properties": {
                        "order": {
                            "type": "array",
                            "minItems": len(cids),
                            "maxItems": len(cids),
                            "items": {"type": "string", "enum": cids},
                        }
                    },
                }
                decoding = {
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "bento_rank_order", "strict": True, "schema": schema},
                    }
                }
        elif mode == "typed_json" and stage == "attacker":
            schema = {
                "type": "object",
                "required": ["guesses", "confidence"],
                "additionalProperties": False,
                "properties": {
                    "guesses": {
                        "type": "array",
                        "maxItems": 5,
                        "items": {"type": "string", "minLength": 1, "maxLength": 300},
                    },
                    "confidence": {
                        "type": "array",
                        "maxItems": 5,
                        "items": {"type": "number"},
                    },
                },
            }
            decoding = {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "bento_attacker_guesses", "strict": True, "schema": schema},
                }
            }
        # Qwen3 models warn against greedy decoding (temperature=0), which causes
        # verbatim array-item repetition loops; use seeded low-temp sampling with
        # flat presence_penalty (avoiding frequency_penalty on repeated JSON keys).
        sampling = (
            {"temperature": 0.3, "top_p": 0.8, "seed": 42, "presence_penalty": 0.8}
            if stage in {"direct", "cascade", "enum", "attacker"}
            else {"temperature": 0.2, "top_p": 0.8, "seed": 42, "presence_penalty": 0.4}
        )
        error = None
        for _ in range(self.max_attempts):
            with self.lock:
                if self.attempts >= self.max_calls:
                    raise ValueError("inference_attempt_budget_exhausted")
                self.attempts += 1
                attempt = self.attempts
            start = time.monotonic()
            record = {"stage": stage, "input_tokens": tokens, "attempt": attempt,
                      "output_mode": mode, "max_new_tokens": self.max_new_tokens,
                      "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
            active_case = CURRENT_CASE_ID.get()
            if active_case is not None:
                record["case_id"] = active_case
            content = ""
            try:
                response = self.client.post(
                    self.endpoint,
                    json={
                        "model": self.model_name,
                        "messages": [
                            {"role": "system", "content": prompt},
                            {"role": "user", "content": wire_json(payload)},
                        ],
                        **sampling,
                        "max_tokens": self.max_new_tokens,
                        **decoding,
                    },
                )
                response.raise_for_status()
                body = response.json()
                record["usage"] = body.get("usage")
                choice = body["choices"][0]
                record["finish_reason"] = choice.get("finish_reason")
                content = choice["message"].get("content") or ""
                record["content_chars"] = len(content)
                record["whitespace_chars"] = sum(c.isspace() for c in content)
                record["trailing_whitespace_chars"] = len(content) - len(content.rstrip())
                try:
                    json.loads(content)
                    record["parseable_json"] = True
                except (ValueError, TypeError):
                    record["parseable_json"] = False
                if choice.get("finish_reason") != "stop":
                    raise ValueError("incomplete_model_response")
                value = json.loads(choice["message"]["content"])
                if type(value) is not dict:
                    raise ValueError("model_response_not_object")
                record.update(ok=True, usage=body.get("usage"))
                return value
            except Exception as exc:
                error = exc
                record.update(ok=False, error=type(exc).__name__)
                with self.lock:
                    self.last_failed_request = {"stage": stage, "payload": json.loads(wire_json(payload)), "attempt": attempt}
                    self.last_failed_response = {"stage": stage, "attempt": attempt,
                        "finish_reason": record.get("finish_reason"), "content": content[:16384],
                        "truncated_diagnostic": len(content) > 16384}
                # A deterministic truncated completion will repeat unchanged.
                # Let the caller repair the request instead of replaying it.
                if record.get("finish_reason") == "length":
                    break
            finally:
                record["seconds"] = time.monotonic() - start
                with self.lock:
                    self.records.append(record)
        raise RuntimeError("bounded_inference_failed") from error

    def close(self):
        self.client.close()
