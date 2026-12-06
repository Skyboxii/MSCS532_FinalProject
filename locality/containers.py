"""
Pointer-based vs. contiguous containers (data-structure optimization for data locality).

The HPC performance-bug study (Azad et al., 2023) found fixes such as "Using std::vector instead of
std::list" and "Replaced forward_list with std::vector": a linked structure was replaced by a
contiguous array so the CPU could stream through memory instead of chasing pointers.  This module
builds the same comparison in Python:

    LinkedList      one Node object per value; each node points to the next one (std::list)
    list of float   a contiguous array of *pointers* to separately allocated float objects
    array('d')      a contiguous array of raw 8-byte doubles (std::vector<double>)
    numpy.ndarray   a contiguous array of raw doubles plus compiled (vectorized) loops

Every builder takes an optional ``scatter`` flag.  With scatter=True the Python objects are
allocated in a shuffled order, so neighbours in the container are far apart in memory.  The
container's logical order is unchanged, which isolates the cost of poor locality from everything
else (same values, same number of objects, same loop).
"""

import random
from array import array

import numpy as np


class Node:
    """One linked-list cell: a value and a reference to the next cell."""

    __slots__ = ("value", "next")

    def __init__(self, value, next_node=None):
        self.value = value
        self.next = next_node


class LinkedList:
    """Minimal singly linked list (the Python analogue of std::list / std::forward_list)."""

    __slots__ = ("head", "size")

    def __init__(self):
        self.head = None
        self.size = 0

    @classmethod
    def from_values(cls, values, scatter=False, seed=0):
        """Build a list holding ``values`` in order.

        scatter=False allocates the nodes in list order, so consecutive nodes usually sit next to
        each other in memory (the best case for a linked list).  scatter=True allocates the nodes
        in a random order and then links them in list order, so following ``next`` jumps around
        the heap, which is what a long-lived linked list looks like after many inserts and deletes.
        """
        values = list(values)
        n = len(values)
        order = list(range(n))
        if scatter:
            random.Random(seed).shuffle(order)
        nodes = [None] * n
        for i in order:                      # allocation order decides the memory layout
            nodes[i] = Node(_fresh_float(values[i]))
        for i in range(n - 1):               # link order is always the logical order
            nodes[i].next = nodes[i + 1]
        lst = cls()
        lst.head = nodes[0] if n else None
        lst.size = n
        return lst

    def __iter__(self):
        node = self.head
        while node is not None:
            yield node.value
            node = node.next

    def __len__(self):
        return self.size


def _fresh_float(x):
    """Return a newly allocated float equal to ``x`` (so each element is its own heap object).

    ``float(x)`` would hand back the same object when x is already a float; adding 0.0 forces
    CPython to allocate a new one, and the allocation order is what sets the memory layout.
    """
    return float(x) + 0.0


def make_values(n, seed=1):
    """n reproducible floats in [0, 1)."""
    rng = random.Random(seed)
    return [rng.random() for _ in range(n)]


def build_pylist(values, scatter=False, seed=0):
    """A Python list whose float objects are allocated in order or in a shuffled order."""
    n = len(values)
    order = list(range(n))
    if scatter:
        random.Random(seed).shuffle(order)
    out = [None] * n
    for i in order:
        out[i] = _fresh_float(values[i])
    return out


def build_array(values):
    """array('d'): the values are stored inline as raw doubles, one contiguous block."""
    return array("d", values)


def build_numpy(values):
    """numpy float64 array: contiguous raw doubles with compiled loops."""
    return np.array(values, dtype=np.float64)


# ---------------------------------------------------------------------------------------------
# Traversal kernels.  All of them compute the same sum, so tests can check they agree.
# ---------------------------------------------------------------------------------------------

def sum_linked(lst):
    """Pointer chasing: every step loads node.next before it knows where the next value lives."""
    total = 0.0
    node = lst.head
    while node is not None:
        total += node.value
        node = node.next
    return total


def sum_sequence(seq):
    """Interpreted loop over any indexable sequence (list or array('d'))."""
    total = 0.0
    for x in seq:
        total += x
    return total


def sum_numpy(arr):
    """Vectorized: one call, the loop runs in C over contiguous memory."""
    return float(arr.sum())


# ---------------------------------------------------------------------------------------------
# Layout inspection.  In CPython id(obj) is the object's memory address, so the distance between
# neighbouring elements shows whether a traversal walks through memory or jumps around it.
# ---------------------------------------------------------------------------------------------

def neighbor_gaps(objects):
    """Absolute address distance (bytes) between each pair of consecutive objects."""
    addrs = [id(o) for o in objects]
    return [abs(b - a) for a, b in zip(addrs, addrs[1:])]


def linked_nodes(lst):
    """The Node objects of a LinkedList in traversal order (for layout inspection)."""
    out = []
    node = lst.head
    while node is not None:
        out.append(node)
        node = node.next
    return out


def locality_summary(objects, near=64):
    """(median gap in bytes, share of neighbours within ``near`` bytes = same or next cache line)."""
    gaps = sorted(neighbor_gaps(objects))
    if not gaps:
        return 0, 1.0
    return gaps[len(gaps) // 2], sum(g <= near for g in gaps) / len(gaps)
