"""Local I/O benchmark. OS caches and Python overhead are included; no TEE claim."""
import argparse
import json
from pathlib import Path
import random
import statistics
import tempfile
import time

from bento.storage import PathORAMStore,DirectPaddedStore,FullScanStore


def run(capacities=(16,128,512),operations=30,payload_bytes=4096):
    results=[]
    with tempfile.TemporaryDirectory(prefix="bento-bench-") as d:
        for n in capacities:
            rng=random.Random(20261128+n)
            workload=[(rng.randrange(n),rng.randbytes(200) if j%2==0 else None) for j in range(operations)]
            for kind in (DirectPaddedStore,FullScanStore,PathORAMStore):
                start=time.perf_counter()
                store=kind(Path(d)/f"{kind.__name__}-{n}",capacity=n,payload_bytes=payload_bytes)
                init=time.perf_counter()-start
                # Compare occupied stores, not an almost-empty ORAM tree.
                start=time.perf_counter()
                for address in range(n):
                    store.access(address, bytes([address % 256]) * payload_bytes)
                preload=time.perf_counter()-start
                store.disk.trace.clear()
                times=[]
                for address,value in workload:
                    start=time.perf_counter()
                    store.access(address,value)
                    times.append(time.perf_counter()-start)
                results.append({"store":kind.__name__,"logical_data_blocks":n,"reserved_dummy_blocks":1,
                    "payload_bytes":payload_bytes,"operations":operations,"initialization_seconds":init,
                    "preload_seconds":preload,"occupied_data_blocks":n,
                    "median_ms":statistics.median(times)*1000,"p95_ms":sorted(times)[int(.95*(len(times)-1))]*1000,
                    "disk_bytes":store.disk.path.stat().st_size,
                    "bytes_per_access":sum(t[2] for t in store.disk.trace)/operations,
                    "physical_bucket_operations_per_access":len(store.disk.trace)/operations,
                    "max_stash_blocks":getattr(store,"max_stash",None)})
                store.close()
    return {"environment":"local Mac; buffered OS I/O; NO TEE; no fsync per access", "seed":20261128,
            "comparison":"fully populated stores; same logical capacity, payload and deterministic read/write workload",
            "limitations":["No network, confidential-computing overhead, durable per-write latency or LLM calls.",
                "Path ORAM retains a position map and stash in RAM; baselines retain constant record data.",
                "Small software benchmark, not a production throughput claim."],"results":results}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,default=Path("results/storage-local.json"))
    args=p.parse_args();r=run();args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))

