# MSCS532 Final Project, Part 1: Data-Structure Optimization for Data Locality

Python prototype for *Optimization in High-Performance Computing* (MSCS-532, University of the Cumberlands).
The technique comes from the empirical study of 186 performance bugs in 23 HPC projects by Azad et al.
(MSR 2023). In that study, **inefficient coding for the target micro-architecture** caused 58 bugs (31.2%), and
**memory/data locality** alone caused 36 (19.4%). The recorded fixes include "Using std::vector instead of
std::list", "Replaced forward_list with std::vector" and other *data structure optimization for data locality*.
This repository rebuilds those fixes in Python and measures them.

## What is in the prototype

| Module | Before (poor locality) | After (good locality) | Study fix it mirrors |
|---|---|---|---|
| `locality/containers.py` | linked list whose nodes are scattered across the heap | contiguous array (`array('d')`, NumPy) | std::list -> std::vector |
| `locality/particles.py` | Array of Structures (objects, or a NumPy structured array) | Structure of Arrays (one NumPy array per field) | data structure transformation |
| `locality/access.py` | random access order; column-wise walk of a row-major matrix | sequential order; row-wise walk | reorder memory references for spatial locality |

Every "scattered" container holds the same values in the same logical order as its "in order" twin. Only the
memory addresses differ, so the timing gap is the cost of locality and nothing else.
`containers.locality_summary()` measures this through `id()` (the object address in CPython): the median gap
between neighbours is 48 bytes when nodes are allocated in order and about 24 MB when they are scattered (n = 1M).

## Results (Intel i7-14700F, L3 33 MB; Python 3.13.9; NumPy 2.3.5)

| Experiment (n) | Before | After | Speedup |
|---|---|---|---|
| Sum, linked list scattered -> in order (1M) | 104.9 ns/elem | 15.4 ns/elem | 6.8x |
| Sum, linked list scattered -> in order (4M) | 123.6 ns/elem | 15.7 ns/elem | 7.9x |
| Sum, Python list -> NumPy array (1M) | 11.0 ns/elem | 0.20 ns/elem | 56x |
| Drift step, AoS structured array -> SoA arrays, both NumPy (1M) | 20.1 ns | 2.36 ns | 8.5x |
| Drift step, AoS Python objects -> SoA NumPy (1M) | 53.8 ns | 2.36 ns | 22.8x |
| Gather + sum, random -> sequential (256 MB) | 14.0 ns/elem | 3.6 ns/elem | 3.9x |
| Matrix walk, column-wise -> row-wise (8000 x 8000) | 6.5 ns/elem | 0.70 ns/elem | 9.4x |

Three results go against the textbook expectation, and they are the most useful part of the project:

* **`array('d')` is slower than a plain list (14.2 vs 11.0 ns/elem).** The doubles are contiguous, but an
  interpreted loop must box every one into a new float object. Contiguity pays off only when the loop also
  leaves the interpreter (NumPy).
* **Structure of Arrays with Python lists is slower than Array of Structures with objects (79 vs 54 ns).**
  Three extra list index operations per particle cost more than the cache misses they avoid. SoA wins only
  when the update is vectorized.
* **Locality effects appear only once the data outgrows the cache.** Random and sequential gathers run at the
  same speed up to 512 KB. The gap opens past L2 (2 MB) and reaches 3.9x past L3. A scattered linked list
  costs nothing extra at 10K nodes and 6.8x extra at 1M.

Memory per stored float (tracemalloc, n = 1M): linked list 72 B, Python list 32 B, `array('d')` and NumPy 8 B.

![Containers](results/fig_containers.png)
![Particles](results/fig_particles.png)
![Gather](results/fig_gather.png)

## Usage

Python 3.8+ with NumPy (and matplotlib for the charts).

```
py -m pip install numpy matplotlib
py -m unittest -v                          # 12 correctness tests
py demo.py                                 # 10-second before/after demonstration (n = 1M)
py benchmarks/run_benchmarks.py            # full benchmark (about 1 minute), writes results/*.csv
py benchmarks/run_benchmarks.py --quick    # small sizes
py benchmarks/plot_results.py              # charts in results/, diagrams in docs/
```

`benchmarks/bench_util.stabilize_timing()` turns off Windows power throttling for the benchmark process.
Without it, timings on this hybrid P/E-core laptop vary by about 2x between runs.

## Layout

```
locality/       containers.py, particles.py, access.py   (the prototype)
tests/          test_locality.py                         (all layouts give identical answers)
benchmarks/     run_benchmarks.py, plot_results.py, bench_util.py
results/        CSVs, charts, environment.txt, benchmark_log.txt
docs/           memory-layout diagrams
study/          counts taken from the study's replication package (Zenodo 7731544)
demo.py         short before/after demonstration
```

## Reference

Azad, M. A. K., Iqbal, N., Hassan, F., & Roy, P. (2023). An empirical study of high performance computing (HPC)
performance bugs. *2023 IEEE/ACM 20th International Conference on Mining Software Repositories (MSR)*,
194–206. https://doi.org/10.1109/MSR59073.2023.00037
