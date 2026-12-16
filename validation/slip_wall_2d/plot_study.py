"""Render the published slip-wall study from its compact CSVs, without running Julia."""

import argparse
import csv
from itertools import product
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, StrMethodFormatter

RESULTS = Path(__file__).with_name("study_results")
GRIDS = (16, 32, 64, 128)
GRADIENTS = ("gradient", "none")
INK, MUTED, GRID = "#142c42", "#496277", "#dbe4eb"
BLUE, TEAL, VIOLET, RED = "#155ab6", "#007f75", "#8450a3", "#ca4d20"
# Keep the same colour, marker and ordering across pages.
METHODS = {
    ("wcsph", "continuity"): (BLUE, "o"),
    ("edac", "continuity"): (TEAL, "s"),
    ("edac", "summation"): (VIOLET, "D"),
    ("wcsph", "summation"): (RED, "^"),
}


def label(method):
    return f"{method[0].upper()} {method[1]}"


def curve_style(method):
    # A dashed line and nested markers keep the two nearly coincident EDAC series visible.
    color, marker = METHODS[method]
    return {
        "color": color,
        "marker": marker,
        "ms": 8 if marker == "s" else 6,
        "ls": "--" if marker == "D" else "-",
        "lw": 2,
        "mec": "white",
        "mew": 0.8,
    }


def read_table(path, *keys):
    table = {}
    with path.open(newline="") as source:
        for r in csv.DictReader(source):
            if r.get("status") in ("failed", "missing"):
                continue
            method = r["solver"], r["density_mode"]
            key = (
                method,
                r["gradient"],
                *(int(r[k]) if k in ("n", "seed") else r[k] for k in keys),
            )
            if key in table:
                raise ValueError(f"duplicate {key} in {path}")
            table[key] = r
    return table


def page(title, subtitle, note, *, legend=False):
    fig = plt.figure(figsize=(13.2, 8.2))
    fig.text(
        0.05,
        0.943,
        "TRIXIPARTICLES     /     FREE-SLIP VORTEX     •     2D",
        color=TEAL,
        fontsize=10,
        weight="bold",
    )
    fig.text(0.05, 0.875, title, size=24, weight="bold")
    fig.text(0.05, 0.829, subtitle, color=MUTED, size=12)
    if legend:
        handles = [Line2D([], [], **curve_style(k), label=label(k)) for k in METHODS]
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.797),
            ncol=4,
            handlelength=2.2,
            columnspacing=2.5,
        )
    fig.add_artist(Line2D([0.05, 0.95], [0.079, 0.079], transform=fig.transFigure, color=GRID))
    fig.text(0.05, 0.034, note, size=10.5, color=MUTED)
    return fig


def log_axis(ax, axis, ticks, limits):
    if axis == "x":
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.set_xlim(limits)
        target = ax.xaxis
    else:
        ax.set_yscale("log")
        ax.set_yticks(ticks)
        ax.set_ylim(limits)
        target = ax.yaxis
    target.set_major_formatter(StrMethodFormatter("{x:g}"))
    target.set_minor_locator(NullLocator())


def cost_at_target(targets, perf):
    fig = page(
        "Solve time at matched wall accuracy",
        "Both limits must hold: initial wall-force error ≤ 5% and peak wall-normal velocity error ≤ 2%.",
        "Bars show the fastest qualifying grid for each method. Whiskers span the middle 50% of five solves. Pressure has no cutoff.",
    )
    ax = fig.add_axes([0.267, 0.17, 0.36, 0.55])
    ax.set(
        xlim=(0, 175),
        ylim=(7.85, -0.85),
        yticks=[],
        xticks=range(0, 151, 30),
        xlabel="Median solve time (s)",
    )
    ax.grid(axis="x")
    trans = ax.get_yaxis_transform()
    xcols = [1.09, 1.28, 1.51, 1.76]
    for x, name in zip(
        [-0.60, -0.125, *xcols], ["Method", "Gradient", "Grid", "Force", "Normal", "Pressure"]
    ):
        ax.text(
            x,
            -1.05,
            name,
            transform=trans,
            ha="left" if name == "Method" else "center",
            weight="bold",
            color=MUTED,
            fontsize=11,
        )
    for i, (method, (color, _)) in enumerate(METHODS.items()):
        y = 2.2 * i
        ax.text(
            -0.60,
            y + 0.36,
            label(method),
            transform=trans,
            va="center",
            color=color,
            weight="bold",
            size=11,
        )
        if i:
            ax.add_line(
                Line2D(
                    [-0.60, 1.90],
                    [y - 0.74] * 2,
                    transform=trans,
                    color=GRID,
                    lw=0.8,
                    clip_on=False,
                )
            )
        for j, g in enumerate(GRADIENTS):
            r = targets[method, g]
            pos = y + 0.72 * j
            ax.text(-0.125, pos, ("On", "Off")[j], transform=trans, va="center", ha="center")
            if r["status"] != "met":
                ax.text(
                    4, pos, "No qualifying grid", va="center", color=MUTED, backgroundcolor="white"
                )
                continue
            t = float(r["seconds"])
            run = perf[method, g, int(r["n"])]
            ax.barh(
                pos,
                t,
                height=0.50,
                color=color if not j else mpl.colors.to_rgba(color, 0.20),
                edgecolor=color,
                xerr=[[t - float(run["q25"])], [float(run["q75"]) - t]],
                error_kw={"color": INK, "capsize": 3, "elinewidth": 1.2},
            )
            ax.text(t + 3, pos, f"{t:.2f}", va="center", weight="bold", size=10)
            vals = [
                r["n"] + "²",
                *(
                    f"{float(r[k]):.2%}"
                    for k in ("wall_force", "peak_normal", "peak_wall_pressure")
                ),
            ]
            for x, val in zip(xcols, vals):
                ax.text(x, pos, val, va="center", ha="center", transform=trans, size=11)
    return fig


def comparisons(accuracy, cases, perf, kind):
    # Each column fixes correction so that nearly coincident curves are still comparable.
    work = kind == "work"
    if kind == "force":
        title = "Initial pressure force under refinement"
        note = "At 256² the wall panels show all eight frozen probes; the interior panels show the two corrected summation runs."
        metrics = (
            ("wall_force_error", "Wall force", 5),
            ("interior_force_error", "Interior force", None),
        )
    elif kind == "flow":
        title = "Moving vortex: velocity and pressure near the walls"
        note = "Peaks use 11 samples through t = 0.1. Only the two corrected summation methods were advanced on the 256² grid."
        metrics = (
            ("max_normal", "Peak normal velocity", 2),
            ("max_wall_pressure", "Peak pressure", None),
        )
    else:
        title = "Wall accuracy versus solve time"
        note = "Each curve connects the four timed grids from 16² to 128². Horizontal whiskers show the interquartile range of five solves."
        metrics = (
            ("wall_force", "Initial wall force", 5),
            ("peak_normal", "Peak normal velocity", 2),
        )
    subtitle = "Mass-weighted relative L₂ errors. Shading marks the target range. The two EDAC curves often overlap."
    fig = page(title, subtitle, note, legend=True)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.095, right=0.959, bottom=0.16, top=0.69, wspace=0.18, hspace=0.23)
    for col, g in enumerate(GRADIENTS):
        axes[0, col].set_title(f"Gradient correction {'on' if col == 0 else 'off'}", pad=10)
        for row, (field, name, limit) in enumerate(metrics):
            ax = axes[row, col]
            if work:
                log_axis(ax, "x", [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200], (0.14, 260))
            else:
                log_axis(ax, "x", [*GRIDS, 256], (14, 295))
            if not row:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Median solve time (s)" if work else "Particles per axis, N")
            if limit == 2:
                ax.set(ylim=(0.42, 4.7), yticks=[0.5, 1, 2, 3, 4])
            elif name == "Peak pressure":
                ax.set(ylim=(5, 97), yticks=[10, 30, 50, 70, 90])
            elif limit == 5:
                log_axis(ax, "y", [0.5, 1, 2, 5, 10, 20, 50, 100], (0.38, 210))
            else:
                log_axis(ax, "y", [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50], (0.085, 95))
                for power, start in ((1, 82), (2, 9)):
                    ax.plot(
                        GRIDS, start * (16 / np.array(GRIDS)) ** power, ":", lw=1.6, color=MUTED
                    )
                    ax.text(
                        141,
                        start / 8**power,
                        f"1/N{'²' if power == 2 else ''}",
                        va="center",
                        color=MUTED,
                        size=10,
                    )
            if limit:
                ax.axhspan(ax.get_ylim()[0], limit, color="#e9f6f1", zorder=-1)
                ax.axhline(limit, color="#4c8977", ls="--", lw=1.2)
            if col == 0:
                ax.set_ylabel(name + "\nerror (%)")
            ax.grid(axis="y")
            for method in METHODS:
                data = perf if work else accuracy
                ns = [n for n in (*GRIDS, 256) if (method, g, n) in data]
                series = [data[method, g, n] for n in ns]
                y = [100 * float(r[field]) for r in series]
                x, xerr = ns, None
                if work:
                    x = np.array([float(r["seconds"]) for r in series])
                    xerr = [
                        x - [float(r["q25"]) for r in series],
                        [float(r["q75"]) for r in series] - x,
                    ]
                elif field == "wall_force_error" and 256 not in ns:
                    x.append(256)
                    y.append(100 * float(cases[method, g, "frozen", 256, 0]["force_wall"]))
                ax.errorbar(
                    x,
                    y,
                    xerr=xerr,
                    **curve_style(method),
                    capsize=3,
                    elinewidth=1.4,
                )
    return fig


def orders(accuracy):
    fig = page(
        "Observed order for each grid doubling",
        "p = log₂(error on coarser grid / error on finer grid). A value of 2 means the error fell by a factor of four.",
        "Each column compares two adjacent grids. Negative values indicate increasing error; the intervals are not formal orders.",
    )
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.266, right=0.95, top=0.69, bottom=0.225, wspace=0.085)
    colors = LinearSegmentedColormap.from_list(
        "order", ["#a63e23", "#f4b390", "#f6f7f5", "#88ccc1", "#006358"]
    )
    norm = TwoSlopeNorm(0, -1.2, 2.1)
    for j, (field, title) in enumerate(
        (
            ("wall_force_error", "Wall force"),
            ("interior_force_error", "Interior force"),
            ("max_normal", "Peak normal velocity"),
        )
    ):
        ax = axes[j]
        data = np.array(
            [
                [float(accuracy[m, g, n][field]) for n in GRIDS]
                for m, g in product(METHODS, GRADIENTS)
            ]
        )
        p = np.log2(data[:, :-1] / data[:, 1:])
        image = ax.pcolormesh(
            np.arange(4) - 0.5,
            np.arange(9) - 0.5,
            p,
            cmap=colors,
            norm=norm,
            edgecolors="white",
            linewidth=0.8,
        )
        ax.set_ylim(7.5, -0.5)
        ax.set_title(title, pad=12)
        ax.set_xticks(range(3), ["16 → 32", "32 → 64", "64 → 128"], fontsize=10)
        ax.set_yticks([])
        for i, (method, g) in enumerate(product(METHODS, GRADIENTS)):
            if not j:
                if not i % 2:
                    ax.text(
                        -0.94,
                        i + 0.5,
                        label(method),
                        transform=ax.get_yaxis_transform(),
                        va="center",
                        weight="bold",
                        size=11,
                        color=METHODS[method][0],
                    )
                ax.text(
                    -0.07,
                    i,
                    "On" if g == "gradient" else "Off",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    color=MUTED,
                )
            for k, v in enumerate(p[i]):
                ax.text(
                    k,
                    i,
                    f"{v:.2f}".replace("-", "−"),
                    va="center",
                    ha="center",
                    weight="bold",
                    color="white" if v > 1.49 or v < -0.82 else INK,
                )
            ax.axhline(i + 0.5, lw=3 if i % 2 else 0.8, color="white")
    fig.text(0.055, 0.719, "Method", weight="bold", color=MUTED)
    fig.text(0.198, 0.719, "Gradient", weight="bold", color=MUTED)
    bar = fig.colorbar(
        image,
        cax=fig.add_axes([0.35, 0.138, 0.51, 0.018]),
        orientation="horizontal",
        ticks=[-1, 0, 1, 2],
    )
    bar.outline.set_visible(False)
    return fig


def replay(cases):
    fig = page(
        "How pressure inputs affect the wall force",
        "WCSPH summation with gradient correction. The replay holds particle volumes, neighbors and gradient matrices fixed.",
        "The periodic comparison uses the same sampling band without dummy walls. The fixed strip extends 1/8 of the channel height.",
    )
    a, b = fig.subplots(1, 2, gridspec_kw={"width_ratios": [0.85, 1.3]})
    fig.subplots_adjust(left=0.17, right=0.95, top=0.706, bottom=0.20, wspace=0.32)

    def value(p, n, key):
        return 100 * float(cases[("wcsph", "summation"), "gradient", p, n, 0][key])

    a.set_title("Pressure replay at 128²", pad=16)
    a.set_yticks(range(4), ["Production", "Exact fluid only", "Exact dummy only", "Both exact"])
    for i, key in enumerate(
        ("force_wall", "force_exact_fluid", "force_exact_dummy", "force_exact_both")
    ):
        v = value("core", 128, key)
        a.barh(i, v, 0.53, color=[RED, "#7991a4", "#7991a4", TEAL][i])
        a.text(v + 2, i, f"{v:.2f}%", weight="bold", va="center")
    a.set(xlim=(0, 94), ylim=(3.65, -0.65), xlabel="Wall-force error (%)")
    a.grid(axis="x")
    b.set_title("Wall treatment and sampling region", pad=16)
    log_axis(b, "x", [32, 64, 128, 256], (28, 289))
    log_axis(b, "y", [1, 2, 5, 10, 20, 50, 100, 200], (0.85, 220))
    b.set(xlabel="Particles per axis, N", ylabel="Initial force error (%)")
    b.grid(axis="y")
    for protocol, key, name, c, marker in (
        ("core", "force_wall", "Production", RED, "o"),
        ("core", "force_exact_both", "Both exact", TEAL, "s"),
        ("core", "force_fixed_strip", "Fixed strip", VIOLET, "D"),
        ("periodic", "force_wall", "Periodic", BLUE, "^"),
    ):
        ns = [
            n
            for n in (32, 64, 128, 256)
            if (("wcsph", "summation"), "gradient", protocol, n, 0) in cases
        ]
        b.plot(
            ns,
            [value(protocol, n, key) for n in ns],
            marker=marker,
            lw=2.4,
            color=c,
            ms=8,
            label=name,
        )
    b.legend(ncol=2, loc="upper left", bbox_to_anchor=(0, 1.04), fontsize=10)
    return fig


def controls(cases):
    fig = page(
        "Independent validation checks",
        "The first three panels compare near-wall errors. The last measures the drag on the fluid in a no-slip Stokes flow.",
        "Layout whiskers span three seeds. In the sound-speed test, halving α at c = 20 restores the original pressure diffusivity.",
    )
    (a, b), (c, d) = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.098, right=0.95, top=0.722, bottom=0.16, hspace=0.60, wspace=0.26)
    for ax in (a, b, c, d):
        ax.grid(axis="y")
    a.set_title("Growing support  ·  WCSPH summation, gradient on")
    ns = [32, 64, 128, 256]
    runs = [cases[("wcsph", "summation"), "gradient", "quadrature", n, 0] for n in ns]
    log_axis(a, "x", ns, (28, 293))
    log_axis(a, "y", [0.3, 1, 3, 10, 30, 100], (0.23, 145))
    for field, name, color in (
        ("force_wall", "Force", RED),
        ("gradient_wall", "Local gradient", TEAL),
    ):
        a.plot(ns, [100 * float(r[field]) for r in runs], "o-", lw=2, color=color, label=name)
    a.legend(loc="lower left", fontsize=9, facecolor="white", edgecolor="none", frameon=True)
    a.set(xlabel="Particles per axis, N", ylabel="Initial error (%)")

    b.set_title("Particle layout  ·  WCSPH continuity, 64²")
    for i, g in enumerate(GRADIENTS):
        for j, (protocol, seeds) in enumerate((("core", [0]), ("jitter", [1234, 5678, 9012]))):
            v = np.array(
                [
                    100 * float(cases[("wcsph", "continuity"), g, protocol, 64, s]["force_wall"])
                    for s in seeds
                ]
            )
            x = i + (j - 0.5) * 0.37
            b.bar(
                x,
                v.mean(),
                0.33,
                color=(BLUE, VIOLET)[j],
                label=("Lattice", "Perturbed")[j] if i == 0 else None,
            )
            if j:
                b.errorbar(
                    x,
                    v.mean(),
                    yerr=[[v.mean() - min(v)], [max(v) - v.mean()]],
                    color=INK,
                    capsize=4,
                )
            b.text(x, max(v) + 1, f"{v.mean():.2f}", ha="center", size=10)
    b.set(
        xticks=[0, 1],
        xticklabels=["Gradient on", "Gradient off"],
        ylabel="Wall-force error (%)",
        ylim=(0, 35),
    )
    b.legend(loc="upper left", fontsize=9)

    c.set_title("Sound speed  ·  EDAC summation, gradient on, 128²")
    for i, protocol in enumerate(("core", "mach", "mach_fixed_diffusion")):
        r = cases[("edac", "summation"), "gradient", protocol, 128, 0]
        for j, field in enumerate(("peak_normal", "peak_wall_pressure")):
            v = 100 * float(r[field])
            x = i + (j - 0.5) * 0.33
            c.bar(
                x,
                v,
                0.29,
                color=(TEAL, BLUE)[j],
                label=("Normal velocity", "Pressure")[j] if i == 0 else None,
            )
            c.text(x, v + 0.8, f"{v:.2f}", ha="center", size=10)
    c.set(
        ylabel="Peak error (%)",
        ylim=(0, 32),
        xticks=[0, 1, 2],
        xticklabels=["c = 10", "c = 20", "c = 20, α halved"],
    )
    c.legend(loc="upper left", ncol=2, fontsize=9)

    d.set_title("No-slip shear  ·  all eight methods")
    log_axis(d, "x", GRIDS, (13, 157))
    for n in GRIDS:
        deficit = [
            100 * (1 - float(cases[m, g, "stokes", n, 0]["drag_ratio"]))
            for m, g in product(METHODS, GRADIENTS)
        ]
        d.bar(n, np.mean(deficit), width=0.30 * n, color=MUTED)
        d.text(
            n, max(deficit) + 0.07, f"{min(deficit):.2f}–{max(deficit):.2f}", ha="center", size=10
        )
    d.set(xlabel="Particles per axis, N", ylabel="Mean drag deficit (%)", ylim=(0, 2.6))
    return fig


def timing(perf):
    fig = page(
        "Runtime by resolution and gradient correction",
        "Median seconds to t = 0.1, with separate scales for each grid. Whiskers show the middle 50% of five warmed solves.",
        "Serial CPU, Intel Core Ultra 9 285, Julia 1.11.9. Only the moving solve is timed; setup, file output and diagnostics are excluded.",
    )
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.176, right=0.954, top=0.699, bottom=0.14, wspace=0.55, hspace=0.48)
    for ax, n in zip(axes.flat, GRIDS):
        ax.set_title(f"{n} × {n} fluid particles", pad=7)
        ax.set_yticks(range(4), [label(m) for m in METHODS], size=10)
        ax.set_ylim(3.55, -0.55)
        ax.grid(axis="x")
        top = max(float(perf[m, g, n]["q75"]) for m, g in product(METHODS, GRADIENTS))
        ax.set_xlim(0, top * 1.25)
        for i, (m, (color, _)) in enumerate(METHODS.items()):
            for j, g in enumerate(GRADIENTS):
                r = perf[m, g, n]
                t = float(r["seconds"])
                y = i - 0.19 + 0.38 * j
                ax.barh(
                    y,
                    t,
                    0.3,
                    facecolor=color if not j else "white",
                    edgecolor=color,
                    xerr=[[t - float(r["q25"])], [float(r["q75"]) - t]],
                    error_kw={"ecolor": INK, "capsize": 2.5, "elinewidth": 1.1},
                )
                ax.text(float(r["q75"]) + 0.022 * top, y, f"{t:.2f}", size=9.5, va="center")
    fig.legend(
        handles=[
            mpl.patches.Patch(facecolor=c, edgecolor=MUTED, label=txt)
            for c, txt in ((MUTED, "Gradient on"), ("white", "Gradient off"))
        ],
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.80),
    )
    return fig


def render(source, dest):
    accuracy = read_table(source / "accuracy.csv", "n")
    cases = read_table(source / "cases.csv", "protocol", "n", "seed")
    perf = read_table(source / "performance.csv", "n")
    targets = read_table(source / "cost_at_target.csv")
    dest.mkdir(parents=True, exist_ok=True)
    figures = [
        ("cost_at_target", cost_at_target, (targets, perf)),
        ("force_convergence", comparisons, (accuracy, cases, perf, "force")),
        ("flow_convergence", comparisons, (accuracy, cases, perf, "flow")),
        ("observed_orders", orders, (accuracy,)),
        ("pressure_replay", replay, (cases,)),
        ("runtime", timing, (perf,)),
        ("work_accuracy", comparisons, (accuracy, cases, perf, "work")),
        ("controls", controls, (cases,)),
    ]
    style = {
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titleweight": "bold",
        "axes.axisbelow": True,
        "axes.labelpad": 8,
        "axes.titlepad": 10,
        "legend.frameon": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "pdf.fonttype": 42,
        "svg.hashsalt": "slip-wall-study",
        **{f"axes.spines.{s}": False for s in ("top", "bottom", "left", "right")},
    }
    with (
        mpl.rc_context(style),
        PdfPages(
            dest / "slip_wall_study.pdf",
            metadata={"Title": "Slip-wall accuracy and performance", "CreationDate": None},
        ) as pdf,
    ):
        for i, (name, func, args) in enumerate(figures, 1):
            fig = func(*args)
            fig.text(
                0.95, 0.943, f"{i:02}   /   {len(figures):02}", ha="right", color=MUTED, size=10
            )
            pdf.savefig(fig)
            fig.savefig(dest / f"{name}.png", dpi=180)
            fig.savefig(dest / f"{name}.svg", metadata={"Date": None})
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=RESULTS / "plots")
    args = parser.parse_args()
    render(args.source, args.output)
