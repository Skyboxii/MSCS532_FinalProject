"""
Short demonstration of data-structure optimization for data locality.

    py demo.py            (n = 1,000,000; about 10 seconds)
    py demo.py 200000     (smaller n)

Prints three before/after comparisons, each pairing a layout the HPC study flagged as a
performance bug with the fix the study recorded for it:

    1. linked nodes scattered in memory  ->  contiguous array    (std::list -> std::vector)
    2. Array of Structures               ->  Structure of Arrays (data structure transformation)
    3. random access order               ->  sequential order    (reorder memory references)
"""

import sys
import time

import numpy as np

sys.path.insert(0, "benchmarks")
from bench_util import stabilize_timing                  # noqa: E402
from locality import access, containers, particles       # noqa: E402


def best_of(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def row(label, seconds, n, baseline):
    print(f"  {label:<42} {seconds * 1e3:9.2f} ms  {seconds / n * 1e9:8.2f} ns/item"
          f"  {baseline / seconds:7.1f}x")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    stabilize_timing()
    print(f"Data-locality demo, n = {n:,}  (Python {sys.version.split()[0]}, NumPy {np.__version__})")
    print(f"  {'layout':<42} {'time':>12}  {'per item':>13}  {'speedup':>7}")

    print("\n1. Pointer chasing vs. contiguous storage (sum of n floats)")
    values = containers.make_values(n)
    scattered = containers.LinkedList.from_values(values, scatter=True)
    ordered = containers.LinkedList.from_values(values)
    arr = containers.build_numpy(values)
    gap_s, _ = containers.locality_summary(containers.linked_nodes(scattered))
    gap_o, _ = containers.locality_summary(containers.linked_nodes(ordered))
    base = best_of(lambda: containers.sum_linked(scattered))
    row(f"linked list, scattered (gap {gap_s / 1e6:.0f} MB)", base, n, base)
    row(f"linked list, in order (gap {gap_o} B)", best_of(lambda: containers.sum_linked(ordered)), n, base)
    row("NumPy contiguous array (gap 8 B)", best_of(lambda: containers.sum_numpy(arr)), n, base)
    del scattered, ordered, arr

    print("\n2. Array of Structures vs. Structure of Arrays (one drift step)")
    state = particles.random_state(n)
    aos_obj = particles.make_aos_objects(state)
    aos_np = particles.make_aos_numpy(state)
    soa_np = particles.ParticlesSoA(state)
    base = best_of(lambda: particles.step_aos_objects(aos_obj, 1e-3), 3)
    row("AoS: list of Python objects", base, n, base)
    row("AoS: NumPy structured array (72 B stride)", best_of(lambda: particles.step_aos_numpy(aos_np, 1e-3)),
        n, base)
    row("SoA: one NumPy array per field", best_of(lambda: particles.step_soa_numpy(soa_np, 1e-3)), n, base)
    del aos_obj, aos_np, soa_np, state

    print("\n3. Access order over the same 256 MB array (gather + sum)")
    m = 1 << 25
    data = np.random.default_rng(0).random(m)
    buf = np.empty(m)
    rnd, seq = access.make_indices(m, "random"), access.make_indices(m, "sequential")
    base = best_of(lambda: access.gather_sum(data, rnd, buf), 3)
    row("random order", base, m, base)
    row("sequential order", best_of(lambda: access.gather_sum(data, seq, buf), 3), m, base)

    print("\nAll layouts return the same answers (see tests/test_locality.py).")


if __name__ == "__main__":
    main()
