"""Chronological micro-batches shared by planning and actual memory updates."""

from __future__ import annotations

import json


def wire_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def chronological_batches(
    observations, count_tokens, *, max_reviews=4, max_tokens=4096, cutoff=None
):
    if (
        type(max_reviews) is not int
        or max_reviews < 1
        or type(max_tokens) is not int
        or max_tokens < 1
    ):
        raise ValueError("batch_limits")
    observations = list(observations)
    ids = [o["id"] for o in observations]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate_observation")
    dates = [o["timestamp"] for o in observations]
    if dates != sorted(dates) or (
        cutoff is not None and any(t >= cutoff for t in dates)
    ):
        raise ValueError("observation_timeline")
    batches, current = [], []
    for observation in observations:
        if count_tokens(wire_json([observation])) > max_tokens:
            raise ValueError(f"oversized_observation:{observation['id']}")
        proposal = current + [observation]
        if current and (
            len(proposal) > max_reviews
            or count_tokens(wire_json(proposal)) > max_tokens
        ):
            batches.append(current)
            current = []
        current.append(observation)
    if current:
        batches.append(current)
    return batches


class PinnedTokenizer:
    """Loads only local tokenizer files with checked hashes, never model weights."""

    def __init__(self, directory):
        import hashlib
        from pathlib import Path
        from tokenizers import Tokenizer
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from jinja2 import StrictUndefined, TemplateError

        path = Path(directory)
        self.manifest = json.loads((path / "manifest.json").read_text())
        for name, expected in self.manifest["files"].items():
            if name not in {
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.json",
            }:
                raise ValueError("unexpected_tokenizer_file")
            if hashlib.sha256((path / name).read_bytes()).hexdigest() != expected:
                raise ValueError("tokenizer_hash_mismatch")
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        template = json.loads((path / "chat_template.json").read_text())[
            "chat_template"
        ]
        env = ImmutableSandboxedEnvironment(undefined=StrictUndefined)

        def raise_exception(message):
            raise TemplateError(message)

        env.globals["raise_exception"] = raise_exception
        self.template = env.from_string(template)

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def chat(self, system, payload):
        return self.template.render(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": wire_json(payload)},
            ],
            add_generation_prompt=True,
            tools=None,
            add_vision_id=False,
        )
