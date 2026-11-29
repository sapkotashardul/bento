"""Payload-free, trusted-controller telemetry. Never publish per-user timings to hosts."""

import math
import statistics
import threading
from collections import defaultdict
from copy import deepcopy


def distribution(values):
    values = sorted(values)
    if not values:
        return {"n": 0, "total": 0, "median": None, "p95": None}
    return {
        "n": len(values),
        "total": sum(values),
        "median": statistics.median(values),
        "p95": values[math.ceil(0.95 * len(values)) - 1],
    }


def inference_summary(records):
    groups = defaultdict(list)
    for record in records:
        groups[record["stage"]].append(record)
    result = {}
    for stage, rows in sorted(groups.items()):
        usage = [r["usage"] for r in rows if isinstance(r.get("usage"), dict)]
        result[stage] = {
            "attempts": len(rows),
            "failed_attempts": sum(not r.get("ok", False) for r in rows),
            "request_seconds": distribution(
                [r["seconds"] for r in rows if "seconds" in r]
            ),
            "submitted_input_tokens": sum(r.get("input_tokens", 0) for r in rows),
            "attempts_with_input_token_count": sum("input_tokens" in r for r in rows),
            "reported_completion_tokens": sum(
                u.get("completion_tokens", 0) for u in usage
            ),
            "attempts_with_completion_usage": sum(
                "completion_tokens" in u for u in usage
            ),
            "evaluation_only": stage == "attacker",
        }
    return result


class RpcMeasurements:
    """Count outgoing HTTP bodies once, at their sender, without retaining contents.

    Submitted bytes are not an assertion that a failed network request arrived.
    Response bytes include outer encryption/base64 framing, not HTTP/TLS/TCP.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.phases = {}

    def add(self, phase, sent, response, seconds):
        with self.lock:
            row = self.phases.setdefault(
                phase,
                {
                    "requests": 0,
                    "request_body_bytes": 0,
                    "response_body_bytes": 0,
                    "missing_responses": 0,
                    "http_errors": 0,
                    "request_seconds": 0.0,
                },
            )
            row["requests"] += 1
            row["request_body_bytes"] += sent
            row["request_seconds"] += seconds
            if response is None:
                row["missing_responses"] += 1
            else:
                row["response_body_bytes"] += len(response.content)
                row["http_errors"] += int(response.status_code >= 400)

    def snapshot(self):
        with self.lock:
            return {
                "phases": deepcopy(self.phases),
                "scope": "HTTP body bytes submitted/received, counted once at outbound client; excludes HTTP headers, TCP/TLS, retransmissions, model downloads, and attestation-provider traffic. No fixed-size/timing privacy claim.",
            }
