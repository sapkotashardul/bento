"""Local storage scaling microbenchmark: Direct vs. FullScan vs. Path ORAM."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics
import tempfile
import time

from bento.storage import DirectPaddedStore, FullScanStore, PathORAMStore


def run(
    capacities: tuple[int, ...] = (16, 128, 512),
    operations: int = 30,
    payload_bytes: int = 4096,
) -> dict:
    results = []
    with tempfile.TemporaryDirectory(prefix="bento-bench-") as tmp_dir:
        base = Path(tmp_dir)
        for capacity in capacities:
            rng = random.Random(20261128 + capacity)
            workload = [
                (rng.randrange(capacity), rng.randbytes(200) if step % 2 == 0 else None)
                for step in range(operations)
            ]
            for store_cls in (DirectPaddedStore, FullScanStore, PathORAMStore):
                start = time.perf_counter()
                store = store_cls(base / f"{store_cls.__name__}-{capacity}", capacity=capacity, payload_bytes=payload_bytes)
                init_sec = time.perf_counter() - start

                # Populate every logical block before timing steady-state operations.
                start = time.perf_counter()
                for address in range(capacity):
                    store.access(address, bytes([address % 256]) * payload_bytes)
                preload_sec = time.perf_counter() - start
                store.disk.trace.clear()

                latencies = []
                for address, value in workload:
                    start = time.perf_counter()
                    store.access(address, value)
                    latencies.append(time.perf_counter() - start)

                latencies.sort()
                results.append(
                    {
                        "store": store_cls.__name__,
                        "logical_data_blocks": capacity,
                        "reserved_dummy_blocks": 1,
                        "payload_bytes": payload_bytes,
                        "operations": operations,
                        "initialization_seconds": init_sec,
                        "preload_seconds": preload_sec,
                        "occupied_data_blocks": capacity,
                        "median_ms": statistics.median(latencies) * 1000,
                        "p95_ms": latencies[int(0.95 * (len(latencies) - 1))] * 1000,
                        "disk_bytes": store.disk.path.stat().st_size,
                        "bytes_per_access": sum(item[2] for item in store.disk.trace) / operations,
                        "physical_bucket_operations_per_access": len(store.disk.trace) / operations,
                        "max_stash_blocks": getattr(store, "max_stash", None),
                    }
                )
                store.close()

    return {
        "environment": "local buffered OS I/O (no fsync per access, non-TEE)",
        "seed": 20261128,
        "comparison": "fully populated stores under identical logical capacity and workload",
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/storage-local.json"))
    args = parser.parse_args()

    report = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
