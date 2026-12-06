"""
Benchmarks for the data-locality prototype.  Writes one CSV per experiment to results/.

Experiments
    containers  traversal (sum) of pointer-based vs. contiguous containers, in-order vs. scattered
    memory      bytes per element of each container (each measured in its own process)
    particles   drift step for AoS objects, SoA lists, AoS NumPy (structured), SoA NumPy
    gather      sequential vs. random access over arrays from 32 KB to 256 MB
    matrix      row-wise vs. column-wise traversal of a row-major (C-order) matrix

Usage
    py benchmarks/run_benchmarks.py            # everything (about 5-8 minutes)
    py benchmarks/run_benchmarks.py --quick    # small sizes, for a smoke test
    py benchmarks/run_benchmarks.py gather     # one experiment

Timing rules learned in earlier projects: time only the operation (never the build), take the
best of N repeats, pause the garbage collector while timing, and write each CSV as soon as its
experiment finishes.
"""

import csv
import gc
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import numpy as np                                    # noqa: E402

from bench_util import stabilize_timing              # noqa: E402
from locality import access, containers, particles   # noqa: E402

QUICK = "--quick" in sys.argv


def best_of(fn, repeats):
    """Best wall-clock time of ``repeats`` calls, with the garbage collector paused."""
    gc.collect()
    gc.disable()
    try:
        best = float("inf")
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - t0)
        return best
    finally:
        gc.enable()


def write_csv(name, header, rows):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote {path}")


# ------------------------------------------------------------------------------------------------
# 1. Containers: std::list vs std::vector, in Python
# ------------------------------------------------------------------------------------------------

CONTAINER_KINDS = [
    # name,                 builder,                                               kernel
    ("linked list (in order)", lambda v: containers.LinkedList.from_values(v), containers.sum_linked),
    ("linked list (scattered)", lambda v: containers.LinkedList.from_values(v, scatter=True),
     containers.sum_linked),
    ("list (in order)", lambda v: containers.build_pylist(v), containers.sum_sequence),
    ("list (scattered)", lambda v: containers.build_pylist(v, scatter=True), containers.sum_sequence),
    ("array('d')", containers.build_array, containers.sum_sequence),
    ("NumPy array", containers.build_numpy, containers.sum_numpy),
]


def bench_containers():
    sizes = [1_000, 10_000, 100_000] if QUICK else [1_000, 10_000, 100_000, 1_000_000, 4_000_000]
    rows = []
    for n in sizes:
        values = containers.make_values(n)
        repeats = 7 if n <= 100_000 else 5
        for name, build, kernel in CONTAINER_KINDS:
            obj = build(values)
            if name.startswith("linked"):
                gap, near = containers.locality_summary(containers.linked_nodes(obj))
            elif name.startswith("list"):
                gap, near = containers.locality_summary(obj)
            else:
                gap, near = 8, 1.0                            # raw doubles, 8 bytes apart by definition
            t = best_of(lambda: kernel(obj), repeats)
            rows.append([n, name, f"{t:.6f}", f"{t / n * 1e9:.3f}", gap, f"{near:.4f}"])
            print(f"  containers n={n:>9,} {name:<24} {t / n * 1e9:8.2f} ns/elem  gap={gap}")
            del obj
        gc.collect()
    write_csv("containers.csv", ["n", "container", "seconds", "ns_per_element",
                                 "median_neighbor_gap_bytes", "share_within_64_bytes"], rows)


# ------------------------------------------------------------------------------------------------
# 2. Memory per element (fresh process per container so earlier allocations do not distort it)
# ------------------------------------------------------------------------------------------------

def _memory_child(kind, n):
    import tracemalloc
    values = containers.make_values(n)
    build = dict((k, b) for k, b, _ in CONTAINER_KINDS)[kind]
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    obj = build(values)
    after = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    print((after - before) / n)
    del obj


def bench_memory():
    n = 100_000 if QUICK else 1_000_000
    rows = []
    for kind, _, _ in CONTAINER_KINDS:
        out = subprocess.run([sys.executable, __file__, "_memory_child", kind, str(n)],
                             capture_output=True, text=True, check=True)
        per = float(out.stdout.strip().splitlines()[-1])
        rows.append([n, kind, f"{per:.1f}"])
        print(f"  memory {kind:<24} {per:7.1f} B/element")
    write_csv("memory.csv", ["n", "container", "bytes_per_element"], rows)


# ------------------------------------------------------------------------------------------------
# 3. Particles: Array of Structures vs. Structure of Arrays
# ------------------------------------------------------------------------------------------------

PARTICLE_KINDS = [
    ("AoS objects (Python loop)", particles.make_aos_objects, particles.step_aos_objects),
    ("SoA lists (Python loop)", particles.ParticlesSoALists, particles.step_soa_lists),
    ("AoS structured array (NumPy)", particles.make_aos_numpy, particles.step_aos_numpy),
    ("SoA arrays (NumPy)", particles.ParticlesSoA, particles.step_soa_numpy),
]


def bench_particles():
    sizes = [1_000, 10_000, 100_000] if QUICK else [1_000, 10_000, 100_000, 1_000_000, 4_000_000]
    rows = []
    for n in sizes:
        state = particles.random_state(n)
        for name, build, step in PARTICLE_KINDS:
            if n > 1_000_000 and "Python loop" in name:
                continue                                       # minutes per run; trend is clear by 1M
            obj = build(state)
            repeats = 7 if n <= 100_000 else 5
            t = best_of(lambda: step(obj, 0.001), repeats)
            rows.append([n, name, f"{t:.6f}", f"{t / n * 1e9:.3f}"])
            print(f"  particles n={n:>9,} {name:<30} {t / n * 1e9:8.2f} ns/particle")
            del obj
        del state
        gc.collect()
    write_csv("particles.csv", ["n", "layout", "seconds", "ns_per_particle"], rows)


# ------------------------------------------------------------------------------------------------
# 4. Access order: sequential vs. random over one contiguous array
# ------------------------------------------------------------------------------------------------

def bench_gather():
    exps = range(12, 21, 2) if QUICK else range(12, 26)
    rows = []
    rng = np.random.default_rng(0)
    for e in exps:
        n = 1 << e
        data = rng.random(n)
        buf = np.empty(n)
        for pattern in ("sequential", "random"):
            idx = access.make_indices(n, pattern)
            repeats = 25 if n <= 1 << 18 else 7
            t = best_of(lambda: access.gather_sum(data, idx, buf), repeats)
            rows.append([n, n * 8, pattern, f"{t:.6f}", f"{t / n * 1e9:.3f}"])
            print(f"  gather {n * 8 / 1024:>10,.0f} KB {pattern:<10} {t / n * 1e9:7.2f} ns/elem")
            del idx
        del data, buf
    write_csv("gather.csv", ["n", "data_bytes", "pattern", "seconds", "ns_per_element"], rows)


# ------------------------------------------------------------------------------------------------
# 5. Row-major matrix walked along rows vs. down columns
# ------------------------------------------------------------------------------------------------

def bench_matrix():
    sizes = [250, 500, 1000] if QUICK else [250, 500, 1000, 2000, 4000, 8000]
    rows = []
    rng = np.random.default_rng(1)
    for n in sizes:
        mat = rng.random((n, n))                                  # C order: rows are contiguous
        repeats = 5 if n <= 2000 else 3
        for order, fn in (("row-wise", access.row_sums), ("column-wise", access.column_sums)):
            t = best_of(lambda: fn(mat), repeats)
            rows.append([n, order, f"{t:.6f}", f"{t / (n * n) * 1e9:.3f}"])
            print(f"  matrix {n:>5}x{n:<5} {order:<12} {t / (n * n) * 1e9:7.3f} ns/elem")
        del mat
    write_csv("matrix.csv", ["n", "order", "seconds", "ns_per_element"], rows)


def write_environment():
    os.makedirs(RESULTS, exist_ok=True)
    lines = [f"python {platform.python_version()} ({platform.python_implementation()})",
             f"numpy {np.__version__}", f"platform {platform.platform()}",
             f"processor {platform.processor()}"]
    if sys.platform == "win32":
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "Get-CimInstance Win32_Processor | ForEach-Object { $_.Name + '; L2 KB ' + "
                                  "$_.L2CacheSize + '; L3 KB ' + $_.L3CacheSize }"],
                                 capture_output=True, text=True, timeout=60)
            lines.append("cpu " + out.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass
    with open(os.path.join(RESULTS, "environment.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


EXPERIMENTS = {"containers": bench_containers, "memory": bench_memory, "particles": bench_particles,
               "gather": bench_gather, "matrix": bench_matrix}


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "_memory_child":
        _memory_child(sys.argv[2], int(sys.argv[3]))
        return
    print("power throttling disabled:", stabilize_timing())
    chosen = [a for a in sys.argv[1:] if a in EXPERIMENTS] or list(EXPERIMENTS)
    write_environment()
    for name in chosen:
        print(f"[{name}]")
        t0 = time.perf_counter()
        EXPERIMENTS[name]()
        print(f"  ({time.perf_counter() - t0:.1f} s)")


if __name__ == "__main__":
    main()
