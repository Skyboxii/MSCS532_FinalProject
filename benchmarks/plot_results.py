"""
Charts and layout diagrams for the report.  Reads results/*.csv and study/*.csv, writes PNGs.

    py benchmarks/plot_results.py

Output
    docs/diagram_layouts.png      linked list vs. Python list vs. contiguous array in memory
    docs/diagram_aos_soa.png      Array of Structures vs. Structure of Arrays and the cache lines they use
    results/fig_study_root_causes.png
    results/fig_containers.png, fig_memory.png, fig_particles.png, fig_gather.png, fig_matrix.png
"""

import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle    # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
DOCS = os.path.join(ROOT, "docs")
STUDY = os.path.join(ROOT, "study")

# Categorical slots in fixed order (validated default palette), text inks, recessive grid.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MARKERS = ["o", "s", "^", "D", "v", "P"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False, "savefig.dpi": 200,
})


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save(fig, folder, name):
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", os.path.join(folder, name))


def human(n):
    n = int(n)
    return f"{n // 1_000_000}M" if n >= 1_000_000 else (f"{n // 1000}K" if n >= 1000 else str(n))


def line_chart(series, xlabel, ylabel, title, logy=True, xticks=None, label_last=True):
    """series: list of (name, xs, ys).  Lines 2px, markers >= 8px, legend + direct end labels."""
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for i, (name, xs, ys) in enumerate(series):
        ax.plot(xs, ys, color=C[i], lw=2, marker=MARKERS[i % len(MARKERS)], ms=6, label=name,
                markeredgecolor="white", markeredgewidth=1)
    ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    if xticks:
        ax.set_xticks(xticks[0])
        ax.set_xticklabels(xticks[1])
        ax.minorticks_off()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=INK)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    return fig, ax


# ------------------------------------------------------------------------------------------------
# Diagrams
# ------------------------------------------------------------------------------------------------

def _cells(ax, x0, y, labels, w=0.9, h=0.6, colors=None, text_color=INK, fs=8):
    for i, lab in enumerate(labels):
        col = colors[i] if colors else "#ffffff"
        ax.add_patch(Rectangle((x0 + i * w, y), w, h, facecolor=col, edgecolor="#555555", lw=0.8))
        ax.text(x0 + i * w + w / 2, y + h / 2, lab, ha="center", va="center", fontsize=fs,
                color=text_color)


def diagram_layouts():
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10.2)
    ax.axis("off")
    arrow = dict(arrowstyle="-|>", color=INK2, lw=1, mutation_scale=9)

    # 1. Contiguous array of doubles (array('d') / NumPy / std::vector)
    ax.text(0, 9.7, "A. Contiguous array of doubles: NumPy, array('d'), std::vector",
            fontsize=10, fontweight="bold", color=INK)
    _cells(ax, 0.3, 8.7, ["1.5", "0.2", "3.1", "0.7", "2.4", "0.9", "1.1", "4.0"],
           colors=[C[0] + "40"] * 8)
    for k in range(2):
        ax.add_patch(Rectangle((0.3 + k * 7.2, 8.55), 7.2, 0.9, fill=False, ls="--", ec=C[0], lw=1.2))
    ax.text(7.6, 8.95, "one 64-byte cache line = 8 values\nnext address = +8 bytes",
            fontsize=8.5, color=INK2, va="center")

    # 2. Python list: contiguous pointers to boxed floats
    ax.text(0, 7.6, "B. Python list: contiguous pointers to separate 24-byte float objects",
            fontsize=10, fontweight="bold", color=INK)
    _cells(ax, 0.3, 6.6, ["ptr"] * 6, colors=["#eeeeee"] * 6)
    ax.text(0.3, 5.4, "in order:", fontsize=8.5, color=INK2, va="center")
    _cells(ax, 1.6, 5.1, ["1.5", "0.2", "3.1", "0.7", "2.4", "0.9"], colors=[C[2] + "40"] * 6)
    for i in range(6):
        ax.add_patch(FancyArrowPatch((0.75 + i * 0.9, 6.6), (2.05 + i * 0.9, 5.7), **arrow))
    ax.text(7.6, 5.4, "objects allocated in order sit\n~32 bytes apart: still cache friendly",
            fontsize=8.5, color=INK2, va="center")

    # 3. Linked list scattered across the heap
    ax.text(0, 4.3, "C. Linked list after churn: every node somewhere else in the heap (std::list)",
            fontsize=10, fontweight="bold", color=INK)
    spots = [(0.4, 3.0), (9.8, 2.0), (3.6, 1.0), (11.6, 0.2), (6.4, 3.0), (6.6, 0.2)]
    for i, (x, y) in enumerate(spots):
        _cells(ax, x, y, [["1.5", "0.2", "3.1", "0.7", "2.4", "0.9"][i], "next"],
               colors=[C[1] + "40", "#eeeeee"])
        if i + 1 < len(spots):
            nx, ny = spots[i + 1]
            ax.add_patch(FancyArrowPatch((x + 1.6, y + 0.3), (nx, ny + 0.3),
                                         connectionstyle="arc3,rad=0.04", **arrow))
    ax.text(13.9, 3.2, "each hop = a likely cache miss\n(median gap measured: megabytes)",
            fontsize=8.5, color=INK2, ha="right")
    save(fig, DOCS, "diagram_layouts.png")


def diagram_aos_soa():
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 8.4)
    ax.axis("off")
    fields = ["x", "y", "z", "vx", "vy", "vz", "m", "q", "id"]
    used = {"x", "y", "z", "vx", "vy", "vz"}

    def col(f):
        return C[0] + "55" if f in ("x", "y", "z") else (C[2] + "55" if f in used else "#eeeeee")

    ax.text(0, 7.9, "Array of Structures (AoS): one 72-byte record per particle",
            fontsize=10, fontweight="bold", color=INK)
    rec = fields * 2
    _cells(ax, 0.3, 6.8, rec[:15], w=0.88, colors=[col(f) for f in rec[:15]])
    ax.text(0.3, 6.45, "particle 0" + " " * 52 + "particle 1", fontsize=8, color=INK2)
    ax.text(0.3, 5.35, "drift step x += vx*dt reads 6 of 9 fields; m, q and id ride along in every cache line\n"
            "(33% of the bandwidth is wasted). In NumPy each field is a strided view with a 72-byte step.",
            fontsize=8.5, color=INK2)

    ax.text(0, 4.7, "Structure of Arrays (SoA): one contiguous array per field",
            fontsize=10, fontweight="bold", color=INK)
    for r, f in enumerate(["x", "vx", "m"]):
        y = 3.6 - r * 0.85
        ax.text(0.3, y + 0.3, f"{f}:", fontsize=9, color=INK, va="center")
        _cells(ax, 1.0, y, [f"{f}{i}" for i in range(8)], w=0.88, colors=[col(f)] * 8)
        ax.text(8.2, y + 0.3, "read every step" if f in used else "never touched by drift step",
                fontsize=8.5, color=INK2, va="center")
    ax.text(0.3, 0.3, "every byte fetched is used, accesses are unit-stride, and SIMD can process "
            "4-8 values per instruction", fontsize=8.5, color=INK2)
    save(fig, DOCS, "diagram_aos_soa.png")


# ------------------------------------------------------------------------------------------------
# Study and benchmark charts
# ------------------------------------------------------------------------------------------------

def fig_study():
    rows = read(os.path.join(STUDY, "root_causes.csv"))[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    names = [r["root_cause"] for r in rows]
    vals = [int(r["bugs"]) for r in rows]
    colors = [C[0] if "micro-architecture" in n or "algorithm/data" in n else "#b8c7da" for n in names]
    ax.barh(names, vals, color=colors, height=0.7)
    for i, (v, r) in enumerate(zip(vals, rows)):
        ax.text(v + 1, i, f"{v} ({r['percent']}%)", va="center", fontsize=8.5, color=INK)
    ax.set_xlabel("Performance bugs (of 186)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 88)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_title("Root causes of HPC performance bugs", loc="left", color=INK)
    save(fig, RES, "fig_study_root_causes.png")


def fig_containers():
    rows = read(os.path.join(RES, "containers.csv"))
    by = defaultdict(list)
    for r in rows:
        by[r["container"]].append((int(r["n"]), float(r["ns_per_element"])))
    order = ["linked list (scattered)", "linked list (in order)", "list (scattered)", "array('d')",
             "list (in order)", "NumPy array"]
    series = [(k, [x for x, _ in by[k]], [y for _, y in by[k]]) for k in order if k in by]
    ns = sorted({int(r["n"]) for r in rows})
    fig, ax = line_chart(series, "Elements in container (log scale)", "ns per element (log scale)",
                         "Summing n floats: traversal cost by container", xticks=(ns, [human(n) for n in ns]))
    save(fig, RES, "fig_containers.png")


def fig_memory():
    rows = read(os.path.join(RES, "memory.csv"))
    keep = ["linked list (in order)", "list (in order)", "array('d')", "NumPy array"]
    rows = [r for r in rows if r["container"] in keep]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    names = [r["container"].replace(" (in order)", "") for r in rows][::-1]
    vals = [float(r["bytes_per_element"]) for r in rows][::-1]
    ax.barh(names, vals, color=C[0], height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 1, i, f"{v:.0f} B", va="center", fontsize=9, color=INK)
    ax.set_xlabel(f"Bytes per element (n = {human(rows[0]['n'])}, tracemalloc)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_title("Memory footprint per stored float", loc="left", color=INK)
    save(fig, RES, "fig_memory.png")


def fig_particles():
    rows = read(os.path.join(RES, "particles.csv"))
    by = defaultdict(list)
    for r in rows:
        by[r["layout"]].append((int(r["n"]), float(r["ns_per_particle"])))
    order = ["SoA lists (Python loop)", "AoS objects (Python loop)", "AoS structured array (NumPy)",
             "SoA arrays (NumPy)"]
    series = [(k, [x for x, _ in by[k]], [y for _, y in by[k]]) for k in order if k in by]
    ns = sorted({int(r["n"]) for r in rows})
    fig, ax = line_chart(series, "Particles (log scale)", "ns per particle per step (log scale)",
                         "Particle drift step: AoS vs. SoA", xticks=(ns, [human(n) for n in ns]))
    save(fig, RES, "fig_particles.png")


def fig_gather():
    rows = read(os.path.join(RES, "gather.csv"))
    by = defaultdict(list)
    for r in rows:
        by[r["pattern"]].append((int(r["data_bytes"]), float(r["ns_per_element"])))
    series = [(f"{k} access", [x for x, _ in by[k]], [y for _, y in by[k]]) for k in ("random", "sequential")]
    sizes = sorted({int(r["data_bytes"]) for r in rows})
    ticks = [s for s in sizes if s in (32 << 10, 256 << 10, 2 << 20, 16 << 20, 128 << 20)] or sizes
    labels = [f"{s >> 20} MB" if s >= 1 << 20 else f"{s >> 10} KB" for s in ticks]
    fig, ax = line_chart(series, "Array size (log scale)", "ns per element", "Same array, two access orders",
                         logy=False, xticks=(ticks, labels))
    for size, name in ((48 << 10, "L1d 48 KB"), (2 << 20, "L2 2 MB"), (33 << 20, "L3 33 MB")):
        if sizes[0] <= size <= sizes[-1]:
            ax.axvline(size, color="#9e9e9e", ls=":", lw=1)
            ax.text(size * 1.08, ax.get_ylim()[1] * 0.97, name, fontsize=8, color=INK2, va="top")
    save(fig, RES, "fig_gather.png")


def fig_matrix():
    rows = read(os.path.join(RES, "matrix.csv"))
    by = defaultdict(list)
    for r in rows:
        by[r["order"]].append((int(r["n"]), float(r["ns_per_element"])))
    series = [(k, [x for x, _ in by[k]], [y for _, y in by[k]]) for k in ("column-wise", "row-wise")]
    ns = sorted({int(r["n"]) for r in rows})
    fig, ax = line_chart(series, "Matrix dimension n (n x n float64, row-major)", "ns per element",
                         "Walking a row-major matrix", logy=False,
                         xticks=(ns, [f"{n:,}" for n in ns]))
    save(fig, RES, "fig_matrix.png")


if __name__ == "__main__":
    diagram_layouts()
    diagram_aos_soa()
    fig_study()
    for f in (fig_containers, fig_memory, fig_particles, fig_gather, fig_matrix):
        try:
            f()
        except FileNotFoundError as exc:
            print("skipped", f.__name__, "-", exc)
