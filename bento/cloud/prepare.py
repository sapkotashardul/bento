"""Prepare minimal local Docker contexts; never invoke Docker or any cloud API."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from bento.batching import PinnedTokenizer
from bento.cloud.model import load_lock


def prepare(root, tokenizer_dir, out):
    root, tokenizer_dir, out = Path(root), Path(tokenizer_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    key_path = out / "controller.key"
    if key_path.exists():
        if key_path.stat().st_mode & 0o077:
            raise ValueError("controller_key_permissions")
        key = Ed25519PrivateKey.from_private_bytes(key_path.read_bytes())
    else:
        key = Ed25519PrivateKey.generate()
        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(
                key.private_bytes(
                    serialization.Encoding.Raw,
                    serialization.PrivateFormat.Raw,
                    serialization.NoEncryption(),
                )
            )
    public = (
        key.public_key()
        .public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        .hex()
    )
    tokenizer = PinnedTokenizer(tokenizer_dir)
    lock = load_lock(root / "deploy/model-lock.json")
    manifest = {f["name"]: f["sha256"] for f in lock["files"]}
    for name, digest in tokenizer.manifest["files"].items():
        if manifest[name] != digest:
            raise ValueError("tokenizer_model_manifest_mismatch")
    contexts = {}
    for role in ("builder", "ranker"):
        context = out / role
        if context.exists():
            raise ValueError("build_context_already_exists")
        context.mkdir()
        for folder in ("bento", "prompts", "schemas", "config"):
            shutil.copytree(
                root / folder,
                context / folder,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        for name in ("pyproject.toml", "requirements.lock.txt"):
            shutil.copyfile(root / name, context / name)
        (context / "deploy").mkdir()
        for name in ("Dockerfile", "model-lock.json", "inference.json"):
            shutil.copyfile(root / "deploy" / name, context / "deploy" / name)
        (context / "deploy/service-spec.json").write_text(
            json.dumps({"role": role, "controller_public": public}) + "\n"
        )
        (context / "tokenizer").mkdir()
        for name in [*tokenizer.manifest["files"], "manifest.json"]:
            shutil.copyfile(tokenizer_dir / name, context / "tokenizer" / name)
        files = {
            p.relative_to(context).as_posix(): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in sorted(context.rglob("*"))
            if p.is_file()
        }
        (out / f"{role}-context-manifest.json").write_text(
            json.dumps(files, indent=2) + "\n"
        )
        contexts[role] = {"path": str(context), "files": len(files)}
    report = {
        "contexts": contexts,
        "base_image": json.loads((root / "deploy/base-image.json").read_text()),
        "controller_public": public,
        "model_bytes": lock["total_bytes"],
        "scope": "Public code, pinned manifests/tokenizer and controller public key only. No review data, labels, cloud credentials, or signing private key enter either context.",
    }
    (out / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(Path.cwd(), args.tokenizer, args.out), indent=2))


if __name__ == "__main__":
    main()
