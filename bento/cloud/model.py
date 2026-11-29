"""Load only hash-pinned model files from trusted-memory scratch storage."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import urllib.request


def load_lock(path):
    value = json.loads(Path(path).read_text())
    if not re.fullmatch(
        r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+", value["repository"]
    ) or not re.fullmatch(r"[a-f0-9]{40}", value["revision"]):
        raise ValueError("model_identity")
    names = []
    for f in value["files"]:
        if (
            not re.fullmatch(r"[A-Za-z0-9_.-]+", f["name"])
            or f["name"] in {".", ".."}
            or not re.fullmatch(r"[a-f0-9]{64}", f["sha256"])
            or type(f["bytes"]) is not int
            or f["bytes"] < 1
        ):
            raise ValueError("model_file")
        names.append(f["name"])
    if (
        len(names) != len(set(names))
        or sum(f["bytes"] for f in value["files"]) != value["total_bytes"]
    ):
        raise ValueError("model_manifest")
    return value


def require_tmpfs(path):
    path = Path(path).resolve()
    matches = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        before, after = line.split(" - ", 1)
        mount = Path(before.split()[4])
        if path == mount or mount in path.parents:
            matches.append((len(str(mount)), after.split()[0]))
    if not matches or max(matches)[1] != "tmpfs":
        raise ValueError("trusted_memory_scratch_required")
    # Confidential Space disables swap. Refuse a misconfigured ordinary runtime.
    if len(Path("/proc/swaps").read_text().splitlines()) > 1:
        raise ValueError("swap_must_be_disabled")


def verify_file(path, entry):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == entry["sha256"]


def download_file(root, lock, entry):
    path = root / entry["name"]
    if path.exists():
        if verify_file(path, entry):
            return
        raise ValueError("existing_model_file_mismatch")
    partial = root / (entry["name"] + ".partial")
    url = f"https://huggingface.co/{lock['repository']}/resolve/{lock['revision']}/{entry['name']}"
    digest, count = hashlib.sha256(), 0
    try:
        with (
            urllib.request.urlopen(url, timeout=120) as response,
            partial.open("xb") as out,
        ):
            while block := response.read(8 * 1024 * 1024):
                count += len(block)
                if count > entry["bytes"]:
                    raise ValueError("model_download_size")
                digest.update(block)
                out.write(block)
        if count != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
            raise ValueError("model_download_integrity")
        partial.rename(path)
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def prepare_model(lock_path, root):
    lock, root = load_lock(lock_path), Path(root)
    require_tmpfs(root.parent)
    root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda entry: download_file(root, lock, entry), lock["files"]))
    return lock
