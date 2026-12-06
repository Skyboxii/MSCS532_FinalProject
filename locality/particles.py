"""
Array of Structures (AoS) vs. Structure of Arrays (SoA) for a particle update.

Particle codes such as molecular dynamics (OpenMM and LAMMPS are among the projects in the HPC study)
keep several fields per particle: position, velocity, mass, charge, an id.  A time step usually
touches only some of them, for example ``x += vx * dt``.  The layout decides how much of every
cache line fetched from memory is useful:

    AoS  [x y z vx vy vz m q id | x y z vx vy vz m q id | ...]   one record per particle
    SoA  x:[x x x ...]  vx:[vx vx vx ...]  ...                    one array per field

With AoS the update reads 6 of every 9 fields it pulls in; with SoA each array is read from start
to end with nothing wasted, which is also what SIMD units need.  This module builds four versions
of the same drift step so the benchmark can separate the effect of the *layout* from the effect of
*vectorization*:

    ParticleAoS + step_aos_objects      list of objects, interpreted loop (typical Python)
    ParticlesSoALists + step_soa_lists  one Python list per field, interpreted loop
    make_aos_numpy + step_aos_numpy     NumPy structured array (AoS in raw memory), vectorized
    ParticlesSoA + step_soa_numpy       one NumPy array per field (SoA), vectorized
"""

import random

import numpy as np

FIELDS = ("x", "y", "z", "vx", "vy", "vz", "mass", "charge", "pid")

# Record layout for the structured (AoS) NumPy array: 8 x float64 + int64 = 72 bytes per particle.
AOS_DTYPE = np.dtype([("x", "f8"), ("y", "f8"), ("z", "f8"),
                      ("vx", "f8"), ("vy", "f8"), ("vz", "f8"),
                      ("mass", "f8"), ("charge", "f8"), ("pid", "i8")])


def random_state(n, seed=7):
    """Reproducible initial state as a dict of plain Python lists (one per field)."""
    rng = random.Random(seed)
    state = {f: [rng.uniform(-1.0, 1.0) for _ in range(n)] for f in FIELDS[:-1]}
    state["mass"] = [rng.uniform(1.0, 2.0) for _ in range(n)]
    state["pid"] = list(range(n))
    return state


# --- 1. AoS with Python objects -------------------------------------------------------------

class ParticleAoS:
    """One particle as one object (the usual object-oriented model)."""

    __slots__ = FIELDS

    def __init__(self, x, y, z, vx, vy, vz, mass, charge, pid):
        self.x, self.y, self.z = x, y, z
        self.vx, self.vy, self.vz = vx, vy, vz
        self.mass, self.charge, self.pid = mass, charge, pid


def make_aos_objects(state):
    n = len(state["x"])
    return [ParticleAoS(*(state[f][i] for f in FIELDS)) for i in range(n)]


def step_aos_objects(particles, dt):
    """Drift every particle: position += velocity * dt (interpreted, one object at a time)."""
    for p in particles:
        p.x += p.vx * dt
        p.y += p.vy * dt
        p.z += p.vz * dt


# --- 2. SoA with Python lists -----------------------------------------------------------------

class ParticlesSoALists:
    """One Python list per field. Same layout idea as SoA, still an interpreted loop."""

    def __init__(self, state):
        for f in FIELDS:
            setattr(self, f, list(state[f]))

    def __len__(self):
        return len(self.x)


def step_soa_lists(ps, dt):
    x, y, z, vx, vy, vz = ps.x, ps.y, ps.z, ps.vx, ps.vy, ps.vz
    for i in range(len(x)):
        x[i] += vx[i] * dt
        y[i] += vy[i] * dt
        z[i] += vz[i] * dt


# --- 3. AoS in raw memory: NumPy structured array ------------------------------------------------

def make_aos_numpy(state):
    n = len(state["x"])
    arr = np.empty(n, dtype=AOS_DTYPE)
    for f in FIELDS:
        arr[f] = state[f]
    return arr


def step_aos_numpy(arr, dt):
    """Vectorized, but each field is a strided view (stride = 72 bytes, 8 of them useful)."""
    arr["x"] += arr["vx"] * dt
    arr["y"] += arr["vy"] * dt
    arr["z"] += arr["vz"] * dt


# --- 4. SoA in raw memory: one contiguous NumPy array per field -----------------------------------

class ParticlesSoA:
    """Structure of Arrays: every field is its own contiguous float64/int64 array."""

    def __init__(self, state):
        for f in FIELDS:
            setattr(self, f, np.array(state[f], dtype=np.int64 if f == "pid" else np.float64))
        self._tmp = np.empty_like(self.x)   # scratch buffer reused every step (no allocation)

    def __len__(self):
        return len(self.x)


def step_soa_numpy(ps, dt):
    """Vectorized over contiguous arrays; ``out=`` keeps the step allocation-free."""
    tmp = ps._tmp
    np.multiply(ps.vx, dt, out=tmp); ps.x += tmp
    np.multiply(ps.vy, dt, out=tmp); ps.y += tmp
    np.multiply(ps.vz, dt, out=tmp); ps.z += tmp


# --- helpers for tests -----------------------------------------------------------------------------

def positions(obj):
    """Return (x, y, z) as three Python lists for any of the four layouts."""
    if isinstance(obj, list):
        return ([p.x for p in obj], [p.y for p in obj], [p.z for p in obj])
    if isinstance(obj, np.ndarray):
        return (obj["x"].tolist(), obj["y"].tolist(), obj["z"].tolist())
    return (list(map(float, obj.x)), list(map(float, obj.y)), list(map(float, obj.z)))
