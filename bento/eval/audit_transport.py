"""Audit fixed transport capacities on development inputs; no model calls."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from bento.batching import PinnedTokenizer, chronological_batches
from bento.eval.audit_inputs import distribution
from bento.eval.runtime import experiment_layout
from bento.ingress import UploadBody
from bento.multipart import ChunkedMailbox
from bento.scheduling import PaddedMailbox
from bento.storage import DEFAULT_PAYLOAD_BYTES
from bento.transport import DEFAULT_PROFILE, TransportProfile


def audit(inputs, count_tokens, profile, *, max_reviews=8, max_tokens=4096):
    cases = [c for c in inputs["cases"] if c["split"] == "dev"]
    if not cases:
        raise ValueError("development_cases_required")
    sizes = []
    for case in cases:
        for batch in chronological_batches(
            case["source_observations"],
            count_tokens,
            max_reviews=max_reviews,
            max_tokens=max_tokens,
            cutoff=case["cutoff"],
        ):
            body = (
                UploadBody(observations=batch, as_of=case["cutoff"])
                .checked()
                .model_dump()
            )
            # Account for the longest permitted ID, not just today's short IDs.
            sizes.append(len(PaddedMailbox.encode_message("x" * 80, body)))
    if not sizes:
        raise ValueError("development_observations_required")
    channels = {role: profile.capacity(role) for role in ("upload", "ack", "view")}
    view_limit = max(
        n * (DEFAULT_PAYLOAD_BYTES - 28) - 8
        for (_, name), n in experiment_layout(["audit"]).items()
        if name.startswith("Food:")
    )
    ack_size = max(
        len(PaddedMailbox.encode_message("x" * 80, {"status": status}))
        for status in ("committed", "rejected")
    )
    slot_payload = channels["upload"]["payload_bytes"] - (
        ChunkedMailbox.header.size if profile.version == 2 else 0
    )
    message_limit = profile.max_message_bytes if profile.version == 2 else slot_payload
    overflow = sum(size > message_limit for size in sizes)
    required_slots = [math.ceil(size / slot_payload) for size in sizes]
    return {
        "scope": "Development inputs only. No inference, labels, cloud calls, or generated-view size estimates.",
        "profile_sha256": profile.digest,
        "users": len(cases),
        "batches": len(sizes),
        "batch_policy": {"max_reviews": max_reviews, "max_tokens": max_tokens},
        "channels": channels,
        "upload_envelope_bytes": distribution(sizes),
        "upload_overflow_batches": overflow,
        "discarded_batches": 0,
        "upload_fragment_bytes": slot_payload,
        "maximum_reassembled_message_bytes": message_limit,
        "batches_requiring_multiple_slots": sum(n > 1 for n in required_slots),
        "upload_slots_required": distribution(required_slots),
        "minimum_single_slot_headroom_bytes": slot_payload - max(sizes),
        "allocated_view_json_limit_bytes": view_limit,
        "view_transport_headroom_bytes": channels["view"]["payload_bytes"] - view_limit,
        "maximum_ack_envelope_bytes": ack_size,
        "all_fit": overflow == 0
        and view_limit <= channels["view"]["payload_bytes"]
        and ack_size
        <= min(
            message_limit,
            channels["ack"]["payload_bytes"]
            - (ChunkedMailbox.header.size if profile.version == 2 else 0),
        ),
        "limitations": "No batch is filtered or truncated by this audit. Version 2 splits messages over fixed-size scheduled slots up to its explicit reassembly limit. Model context and private-store capacity remain separate limits. Slot counts are controller-only statistics, not a rule for choosing a secret-dependent session duration.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = PinnedTokenizer(args.tokenizer)
    report = audit(
        json.loads(args.inputs.read_text()),
        tokenizer.count,
        TransportProfile.load(args.profile),
    )
    report["input_sha256"] = hashlib.sha256(args.inputs.read_bytes()).hexdigest()
    report["tokenizer"] = tokenizer.manifest
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "users",
                    "batches",
                    "upload_envelope_bytes",
                    "channels",
                    "all_fit",
                )
            },
            indent=2,
        )
    )
    if not report["all_fit"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
