"""E5: durable commit cost floor on this machine: write+fsync+rename+dir-fsync.

Run: python3 -I research/experiments/e5_commit_cost.py <scratch-dir>
"""
import os, sys, time, statistics

d = sys.argv[1]
os.makedirs(d, exist_ok=True)


def commit(name, payload):
    tmp = os.path.join(d, name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(payload); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, os.path.join(d, name))
    fd = os.open(d, os.O_RDONLY); os.fsync(fd); os.close(fd)


for label, size, n in (("manifest 4 KiB", 4096, 200), ("shard 64 MiB", 64 << 20, 5)):
    buf = os.urandom(size)
    ts = []
    for i in range(n):
        t = time.perf_counter(); commit(f"obj{i % 2}", buf); ts.append(time.perf_counter() - t)
    print(f"{label}: median {statistics.median(ts) * 1e3:.2f} ms, p90 {sorted(ts)[int(0.9 * n) - 1] * 1e3:.2f} ms, "
          f"throughput {size / statistics.median(ts) / 1e6:.0f} MB/s")
