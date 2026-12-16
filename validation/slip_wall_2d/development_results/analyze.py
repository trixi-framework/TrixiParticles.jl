"""Reduce the slip-wall development batches. Replot the saved CSVs with --plots."""

import argparse
import csv
import math
import statistics as stats
from collections import defaultdict
from itertools import product
from pathlib import Path

HERE = Path(__file__).parent
SOLVERS = ("edac", "wcsph")
GRIDS = (32, 40, 44, 48, 64, 96)
RATIOS = (1.3, 1.6, 2.0, 2.5)
GRADIENTS = ("none", "gradient", "mixed")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def key(r):
    return r["solver"], r["gradient"], float(r["ratio"]), int(r["n"])


def reduce_batches(root, dest):
    operators = read(root / "slip_dev_operators.csv")
    if len(operators) != 24:
        raise ValueError("incomplete operator measurements")
    measurements = []
    for phase, count in (
        ("wall", 54),
        ("mass", 12),
        ("support", 144),
        ("tight", 12),
        ("diffusion", 33),
        ("transfer", 11),
        ("stress", 11),
    ):
        paths = sorted(root.glob(f"slip_dev_{phase}_*.csv"))
        if phase == "support":
            paths.extend(sorted(root.glob("slip_dev_extra_*.csv")))
        records = [r for p in paths for r in read(p)]
        unique = {
            (
                key(r),
                r["wall_gradient"],
                r["wall_depth"],
                r["reflect"],
                r["dynamic"],
                r["diffusion"],
            )
            for r in records
        }
        if len(records) != count or len(unique) != count:
            raise ValueError(f"expected {count} distinct {phase} cases; found {len(records)}")
        for r in records:
            if not float(r["clearance"]) >= 0 or not all(
                math.isfinite(float(r[f])) for f in ("velocity", "pressure", "normal", "noise")
            ):
                raise ValueError(f"invalid case {r}")
            measurements.append(dict(phase=phase, **r))
    core = {key(r): r for r in measurements if r["phase"] == "support"}
    if set(core) != set(product(SOLVERS, GRADIENTS, RATIOS, GRIDS)):
        raise ValueError("unexpected support matrix")
    samples = read(root / "slip_dev_timing.csv")
    blocks = defaultdict(list)
    for r in samples:
        a = core[key(r)]
        if any(
            r[k] != a[k]
            for k in (
                "mode",
                "wall_gradient",
                "wall_depth",
                "reflect",
                "dynamic",
                "alpha",
                "delta",
                "seed",
                "t_end",
                "tight",
            )
        ):
            raise ValueError("mismatched timing controls")
        if any(
            not math.isclose(float(r[k]), float(a[k]), rel_tol=1e-10)
            for k in ("normal", "pressure", "clearance")
        ):
            raise ValueError(f"unreproduced accuracy: {key(r)}")
        blocks[key(r)].append(r)
    performance = []
    for k, row in sorted(core.items()):
        samples_k = blocks[k]
        if sorted(int(r["rep"]) for r in samples_k) != [1, 2, 3, 4, 5]:
            raise ValueError(f"incomplete repetitions: {k}")
        t = [float(r["seconds"]) for r in samples_k]
        q1, med, q3 = stats.quantiles(t, method="inclusive")
        performance.append({**row, "q25": q1, "median": med, "q75": q3})
    targets = []
    for region, p_limit in (("wall", None), ("strip", None), ("wall", 0.2), ("wall", 0.1)):
        prefix = "strip_" if region == "strip" else ""
        for solver, g in product(SOLVERS, GRADIENTS):
            eligible = [
                r
                for r in performance
                if (r["solver"], r["gradient"]) == (solver, g)
                and float(r[prefix + "force"]) <= 0.05
                and float(r[prefix + "normal"]) <= 0.02
                and (p_limit is None or float(r["pressure"]) <= p_limit)
            ]
            best = min(eligible, key=lambda r: r["median"], default={})
            targets.append(
                {
                    "region": region,
                    "pressure_limit": p_limit,
                    "solver": solver,
                    "gradient": g,
                    "status": "met" if best else "unmet",
                    **{
                        k: best.get(k)
                        for k in (
                            "n",
                            "ratio",
                            "median",
                            "force",
                            "normal",
                            "strip_force",
                            "strip_normal",
                            "velocity",
                            "pressure",
                            "noise",
                        )
                    },
                }
            )
    for name, rows in (
        ("operators", operators),
        ("measurements", measurements),
        ("performance", performance),
        ("targets", targets),
    ):
        write(dest / f"{name}.csv", rows)
    print(
        f"Verified {len(operators)} frozen probes, {len(measurements)} moving cases and {len(samples)} timings."
    )


def plots(dest):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import (
        LogLocator,
        MaxNLocator,
        NullLocator,
        StrMethodFormatter,
    )

    operators = read(dest / "operators.csv")
    runs = read(dest / "measurements.csv")
    costs = read(dest / "performance.csv")
    blue, teal, red, gray, purple = "#1657a5", "#007b6b", "#c9481a", "#516675", "#854f99"

    def page(title, caption):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.subplots_adjust(
            left=0.095, right=0.955, top=0.81, bottom=0.15, hspace=0.46, wspace=0.265
        )
        fig.text(0.05, 0.926, title, fontsize=20, weight="bold")
        fig.text(0.05, 0.87, caption, color=gray, fontsize=11)
        for ax in axes.flat:
            ax.grid(axis="y", color="#dbe4eb", lw=0.8)
            ax.set_axisbelow(True)
        return fig, axes

    def curve(ax, rows, metric, color, name):
        xy = sorted((int(r["n"]), 100 * float(r[metric])) for r in rows)
        x, y = zip(*xy)
        ax.loglog(x, y, "o-", lw=2, color=color, label=name)
        ax.set_xticks(x, labels=x)
        ax.minorticks_off()
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))

    def finish(fig, ax):
        for panel in fig.axes:
            if panel.get_yscale() == "log":
                lo, hi = panel.get_ylim()
                if hi / lo < 8:
                    panel.yaxis.set_major_locator(MaxNLocator(5))
                elif hi / lo < 1000:
                    panel.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
                panel.yaxis.set_minor_locator(NullLocator())
                panel.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        fig.legend(
            *ax.get_legend_handles_labels(),
            loc="lower center",
            bbox_to_anchor=(0.5, 0.015),
            ncol=6,
            frameon=False,
        )
        pdf.savefig(fig)
        plt.close(fig)

    with (
        mpl.rc_context(
            {
                "axes.spines.right": False,
                "axes.spines.top": False,
                "pdf.fonttype": 42,
                "font.size": 11,
            }
        ),
        PdfPages(dest / "development.pdf", metadata={"CreationDate": None}) as pdf,
    ):
        fig, axs = page(
            "Planar free slip: operator and flow errors",
            "Adami pressure extrapolation in all cases. Frozen operators above; EDAC continuity with fluid-only gradient correction below.",
        )
        for j, (field, title) in enumerate(
            (("vortex", "Vortex viscosity"), ("shear", "Shear viscosity"))
        ):
            a, b = axs[:, j]
            for enabled, c, name in (
                ("false", red, "No viscous images"),
                ("true", teal, "Reflected velocity"),
            ):
                curve(
                    a,
                    [r for r in operators if r["field"] == field and r["enabled"] == enabled],
                    "error",
                    c,
                    name,
                )
                curve(
                    b,
                    [
                        r
                        for r in runs
                        if r["phase"] == "wall"
                        and r["solver"] == "edac"
                        and r["wall_gradient"] == "none"
                        and r["gradient"] == "gradient"
                        and r["reflect"] == enabled
                    ],
                    ("normal", "pressure")[j],
                    c,
                    name,
                )
            a.set(title=title, ylabel="Wall error (%)")
            b.set(
                title=("Peak normal velocity", "Peak wall pressure")[j],
                ylabel="Wall error (%)",
                xlabel="Particles per axis",
            )
        finish(fig, axs[0, 0])
        fig, axs = page(
            "Dynamic mass prediction in WCSPH summation",
            "Reference volumes stay fixed. The predictor uses current particle positions and masses, with no analytical solution inputs.",
        )
        for ax, (field, title) in zip(
            axs.flat,
            (
                ("force", "Initial wall force"),
                ("normal", "Peak normal velocity"),
                ("velocity", "Whole-domain velocity RMS"),
                ("pressure", "Peak wall pressure"),
            ),
        ):
            ax.set(title=title, ylabel="Error (%)", xlabel="Particles per axis")
            for dyn, refl, col, name in (
                ("false", "false", gray, "Original"),
                ("true", "false", blue, "Mass only"),
                ("false", "true", red, "Viscosity only"),
                ("true", "true", teal, "Both"),
            ):
                subset = [
                    r
                    for r in runs
                    if r["phase"] == "mass" and r["dynamic"] == dyn and r["reflect"] == refl
                ]
                curve(ax, subset, field, col, name)
        finish(fig, axs[0, 0])
        fig, axs = page(
            "Support and gradient correction at matched accuracy",
            "Each point is a five-run median. Curves connect 32² to 96²; color denotes h/Δx, marker denotes the fluid correction.",
        )
        for col, s in enumerate(SOLVERS):
            for i, field in enumerate(("velocity", "pressure")):
                ax = axs[i, col]
                for ratio, c in zip(RATIOS, (red, purple, blue, teal)):
                    for g, m in zip(GRADIENTS, ("x", "o", "^")):
                        data = sorted(
                            (float(r["median"]), 100 * float(r[field]))
                            for r in costs
                            if key(r)[:3] == (s, g, ratio)
                        )
                        ax.loglog(
                            *zip(*data),
                            marker=m,
                            color=c,
                            lw=1.35,
                            ms=5,
                            label=str(ratio) if g == "gradient" else None,
                        )
                ax.set(
                    title=s.upper(),
                    ylabel=("Velocity RMS (%)", "Peak wall pressure (%)")[i],
                    xlabel="Median solve time (s)",
                )
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
                ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
                ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        fig.text(0.5, 0.079, "×  Uncorrected       ●  Gradient       ▲  Mixed", ha="center")
        finish(fig, axs[0, 0])
        fig, axs = page(
            "Diffusion strength and pressure stability",
            "48² perturbed lattice through t = 0.3. Noise is the peak local pressure-error residual relative to the analytical pressure RMS.",
        )
        for col, s in enumerate(SOLVERS):
            for i, phase in enumerate(("stress", "diffusion")):
                ax = axs[i, col]
                for d, c in (
                    ("standard", blue),
                    ("half", teal),
                    ("quarter", purple),
                    ("scaled", gray),
                    ("off", red),
                    ("antuono", "#a18720"),
                ):
                    data = [
                        r
                        for r in runs
                        if r["phase"] == phase and r["solver"] == s and r["diffusion"] == d
                    ]
                    if not data:
                        continue
                    if i:
                        curve(ax, data, "velocity", c, d.capitalize())
                    else:
                        r = data[0]
                        ax.scatter(
                            100 * float(r["velocity"]),
                            100 * float(r["noise"]),
                            s=64,
                            color=c,
                            label=d.capitalize(),
                        )
                ax.set(
                    title=s.upper(),
                    ylabel="Pressure noise (%)" if not i else "Velocity RMS (%)",
                    xlabel="Velocity RMS (%)" if not i else "Regular grid: particles per axis",
                )
        finish(fig, axs[0, 1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--output", type=Path, default=HERE)
    p.add_argument("--plots", action="store_true")
    args = p.parse_args()
    if args.source:
        args.output.mkdir(parents=True, exist_ok=True)
        reduce_batches(args.source, args.output)
    if args.plots:
        plots(args.output)
