"""
Access order: the same data, read sequentially or in a scattered order.

These kernels keep the data structure fixed (a contiguous NumPy float64 array) and change only the
order of the memory references.  That is the "reorder memory reference to improve spatial
locality" fix type from the HPC study.  Because NumPy runs the loop in C, the interpreter cost is
small and the cost of cache and TLB misses shows up directly.

    gather_sum(data, idx)       sum(data[idx]) where idx is sorted (sequential) or permuted (random)
    row_sums / column_sums      walk a C-ordered (row-major) matrix along rows or down columns
"""

import numpy as np


def make_indices(n, pattern, seed=3):
    """Index array that visits every element of an n-element array exactly once.

    pattern = "sequential": 0, 1, 2, ...  (each cache line is used fully, prefetcher helps)
    pattern = "random":     a random permutation (almost every access touches a new line)
    """
    if pattern == "sequential":
        return np.arange(n, dtype=np.intp)
    if pattern == "random":
        return np.random.default_rng(seed).permutation(n).astype(np.intp)
    raise ValueError("pattern must be 'sequential' or 'random'")


def gather_sum(data, idx, buf=None):
    """Gather ``data[idx]`` into a reusable buffer and sum it (same work for both patterns)."""
    if buf is None:
        buf = np.empty(len(idx), dtype=data.dtype)
    np.take(data, idx, out=buf)
    return float(buf.sum())


def row_sums(mat):
    """Sum each row with one call per row: every call reads a contiguous run of memory."""
    return [float(mat[i, :].sum()) for i in range(mat.shape[0])]


def column_sums(mat):
    """Sum each column with one call per column: every element is ``ncols * 8`` bytes from the last."""
    return [float(mat[:, j].sum()) for j in range(mat.shape[1])]
