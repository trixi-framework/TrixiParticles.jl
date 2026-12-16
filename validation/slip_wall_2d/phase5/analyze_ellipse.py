"""Validate and plot the independent mesh, SDF sample, and particle refinements."""

import argparse
import math
from itertools import pairwise, product
from pathlib import Path

from analyze import read, write

MODES = ("ordinary", "analytic", "mesh48", "mesh96", "mesh192", "raw192")
GRIDS = (24, 32, 48)
METRICS = ("divergence", "velocity", "normal", "pressure")


def load(root):
    queries = read(root / "queries.csv")
    if len(queries) != 85 or len({tuple(r.values())[:5] for r in queries}) != 85:
        raise ValueError("incomplete geometry query matrix")
    rows, histories = [], []
    for mode in MODES:
        entries = read(root / f"{mode}.csv")
        history = read(root / f"{mode}_history.csv")
        keys = {(int(r["n"]), r["tight"] == "true") for r in entries}
        expected = set(product(GRIDS, (False,)))
        if mode in ("analytic", "mesh192"):
            expected.update(product(GRIDS[1:], (True,)))
        if keys != expected or len(entries) != len(expected):
            raise ValueError(f"incorrect refinement matrix for {mode}")
        for r in entries:
            selected = [s for s in history if (s["n"], s["tight"]) == (r["n"], r["tight"])]
            times = [float(s["t"]) for s in selected]
            if len(times) != 11 or times[0] != 0 or times[-1] != 0.1:
                raise ValueError(f"incomplete history: {r}")
            if float(r["clearance"]) < 0 or not all(math.isfinite(float(r[m])) for m in METRICS):
                raise ValueError(f"invalid run: {r}")
        rows.extend(entries)
        histories.extend(history)
    return queries, rows, histories


def orders(rows):
    r = {(x["mode"], int(x["n"]), x["tight"] == "true"): x for x in rows}
    result = []
    for mode, metric in product(MODES, METRICS):
        for n, m in pairwise(GRIDS):
            a, b = [float(r[mode, j, False][metric]) for j in (n, m)]
            gate = "not_applicable" if metric == "divergence" else "unchecked"
            if metric != "divergence" and all((mode, j, True) in r for j in (n, m)):
                passed = all(
                    int(r[mode, j, True]["steps"]) > int(r[mode, j, False]["steps"])
                    and abs(float(r[mode, j, True][metric]) - e) < min(0.05 * e, 0.1 * abs(a - b))
                    for j, e in ((n, a), (m, b))
                )
                gate = "passed" if passed else "unresolved"
            result.append(
                {
                    "mode": mode,
                    "metric": metric,
                    "n": n,
                    "next_n": m,
                    "error": a,
                    "next_error": b,
                    "order": math.log(a / b) / math.log(m / n),
                    "time_check": gate,
                }
            )
    return result


def plot(queries, rows, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import NullLocator

    def page(title, subtitle):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.subplots_adjust(left=0.10, right=0.95, top=0.80, bottom=0.16, hspace=0.45, wspace=0.34)
        fig.text(0.055, 0.92, title, size=20, weight="bold")
        fig.text(0.055, 0.867, subtitle, size=11, color="#526879")
        for ax in axes.flat:
            ax.grid(axis="y", alpha=0.25)
        return fig, axes

    with PdfPages(dest / "ellipse.pdf", metadata={"CreationDate": None}) as pdf:
        fig, axes = page(
            "Ellipse wall-query accuracy",
            "Analytical surface points; mesh facets and SDF sampling grid are refined separately.",
        )
        for i, route in enumerate(("facets", "samples")):
            for j, metric in enumerate(("distance_rms", "normal_rms")):
                ax = axes[i, j]
                for smooth, color, label in (
                    ("false", "#ba481b", "Facet normals"),
                    ("true", "#1465a5", "Interpolated vertex normals"),
                ):
                    pts = sorted(
                        (
                            float(r["facets"]) if i == 0 else 1 / float(r["spacing"]),
                            float(r[metric]),
                        )
                        for r in queries
                        if (r["path"], r["smooth"], float(r["offset"])) == (route, smooth, 0)
                    )
                    ax.loglog(*zip(*pts), "o-", label=label, color=color, lw=2)
                    ax.set_xticks([x for x, _ in pts], [f"{x:g}" for x, _ in pts])
                    ax.xaxis.set_minor_locator(NullLocator())
                ax.set(
                    xlabel="Polygon facets" if i == 0 else "SDF samples per unit length",
                    ylabel="Signed-distance RMS" if j == 0 else "Unit-normal vector RMS",
                )
        fig.legend(
            *axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = page(
            "Sampled geometry in the manufactured ellipse flow",
            "EDAC, inviscid, t = 0.1. The particle cloud is identical within each grid.",
        )
        styles = zip(
            MODES,
            ("Ordinary", "Analytic", "48 smooth", "96 smooth", "192 smooth", "192 raw"),
            ("#667482", "#1c865f", "#96b6da", "#477caa", "#0c416f", "#ba481b"),
        )
        for mode, label, color in styles:
            for ax, metric in zip(axes.flat, METRICS):
                pts = sorted(
                    (int(r["n"]), float(r[metric]))
                    for r in rows
                    if r["mode"] == mode and r["tight"] == "false"
                )
                ax.semilogy(*zip(*pts), "o-", label=label, color=color, lw=1.6)
                ax.set_xticks(GRIDS)
                ax.set(
                    xlabel="Particles per major radius",
                    ylabel={
                        "divergence": "Initial wall density-rate RMS",
                        "velocity": "Relative velocity time-RMS",
                        "normal": "Peak relative normal-velocity error",
                        "pressure": "Peak wall pressure RMS / Ω²",
                    }[metric],
                )
        fig.legend(
            *axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
        )
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, default=Path(__file__).parent / "sampled_results")
    p.add_argument("--plots", action="store_true")
    args = p.parse_args()
    queries, runs, histories = load(args.root)
    adjacent = orders(runs)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("queries", queries),
        ("runs", runs),
        ("histories", histories),
        ("orders", adjacent),
    ):
        write(args.output / f"{name}.csv", data)
    if args.plots:
        plot(queries, runs, args.output)
    print(
        f"Validated {len(queries)} geometry rows and {len(runs)} trajectories; "
        f"{sum(r['time_check'] == 'passed' for r in adjacent)} timestep checks passed."
    )
