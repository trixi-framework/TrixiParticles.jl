"""Regenerate the four follow-up figures directly from the measured tables."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from analyze import read
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import NullLocator, StrMethodFormatter

DATA = Path(__file__).parent / "results"
BLUE, TEAL, RED, PURPLE, GRAY = "#155ab6", "#007f75", "#ca4d20", "#8450a3", "#496277"


def page(title, note, cols=2, rows=2):
    fig, axes = plt.subplots(rows, cols, figsize=(12.8, 8), squeeze=False)
    fig.subplots_adjust(left=0.10, right=0.96, bottom=0.155, top=0.79, wspace=0.28, hspace=0.45)
    fig.text(0.055, 0.923, title, weight="bold", size=21)
    fig.text(0.055, 0.872, note, size=11, color=GRAY)
    for ax in axes.flat:
        ax.grid(axis="y", color="#dbe4eb")
        ax.set_axisbelow(True)
    return fig, axes


def grid(ax, title, ylabel, ns=(32, 64, 128), log=True):
    if log:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(title=title, ylabel=ylabel, xticks=ns, xticklabels=ns)


def line(ax, rows, field, text, color, marker):
    data = sorted((int(r["n"]), 100 * float(r[field])) for r in rows)
    x, y = zip(*data)
    ax.plot(x, y, marker, color=color, label=text, lw=2, ms=6)


def operators():
    rows = read(DATA / "operators.csv")
    fig, axes = page(
        "Density-rate accuracy depends on particle layout and support",
        "Periodic compression test  •  relative L₂ error in Dρ/Dt  •  three-seed mean for perturbed layouts",
    )
    for i, layout in enumerate(("regular", "jitter")):
        for j, h in enumerate(("1.3", "2.5")):
            ax = axes[i, j]
            name = "Lattice" if i == 0 else "Perturbed"
            grid(ax, f"{name}   /   h/Δx = {h}", "Density-rate error (%)")
            for g, color, m in (
                ("none", RED, "o-"),
                ("kernel", GRAY, "x--"),
                ("blended", PURPLE, "^:"),
                ("gradient", BLUE, "s-"),
                ("mixed", TEAL, "d--"),
            ):
                subset = [
                    r
                    for r in rows
                    if (
                        r["solver"],
                        r["geometry"],
                        r["region"],
                        r["layout"],
                        r["ratio"],
                        r["gradient"],
                    )
                    == ("edac", "periodic", "whole", layout, h, g)
                ]
                line(ax, subset, "compression", g.capitalize(), color, m)
            ax.set(ylim=(0.032, 10))
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=5,
    )
    fig.text(
        0.5,
        0.086,
        "Particles per axis, N   •   EDAC and WCSPH agree to roundoff on this test",
        ha="center",
    )
    return fig


def wall():
    p = read(DATA / "pressure.csv")
    d = read(DATA / "density.csv")
    fig, axes = page(
        "Two different sources of near-wall pressure-force error",
        "Frozen vortex  •  EDAC continuity on the left, gradient-corrected WCSPH summation on the right",
    )
    for ax, title in zip(
        axes.flat,
        (
            "EDAC: reconstructed pressures",
            "WCSPH: first-row density",
            "EDAC: exact pressures",
            "WCSPH: reconstructed pressures",
        ),
    ):
        grid(
            ax,
            title,
            "Relative force error (%)" if ax != axes[0, 1] else "Density RMS × 100",
            (32, 64, 128, 256),
        )
    for fluid, wall, depth, name, color, m in (
        ("none", "none", 1, "Neither", GRAY, "x--"),
        ("gradient", "none", 1, "Fluid only", BLUE, "s-"),
        ("gradient", "gradient", 1, "Both, 5 layers", RED, "o-"),
        ("gradient", "gradient", 2, "Both, 10 layers", TEAL, "d--"),
    ):
        rows = [
            r
            for r in p
            if (r["solver"], r["gradient"], r["wall_gradient"], int(r["depth"]))
            == ("edac", fluid, wall, depth)
        ]
        for ax, field in zip(axes[:, 0], ("native", "exact")):
            line(ax, rows, field, name, color, m)
    for test, name, color, m in (
        ("baseline", "Original mass", RED, "o-"),
        ("force_only", "Force only", GRAY, "x--"),
        ("reconstruction_only", "Reconstruction only", BLUE, "s-"),
        ("mirror_mass", "Both stages", TEAL, "d--"),
    ):
        for ax, field in zip(axes[:, 1], ("density_rms", "force_wall")):
            line(ax, [r for r in d if r["control"] == test], field, name, color, m)
    for ax in axes[1]:
        ax.set_xlabel("Particles per axis, N")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=9)
    return fig


def transport():
    data = read(DATA / "moving.csv")
    fig, axes = page(
        "Viscosity and diffusion affect different observables",
        "Continuity density with gradient correction  •  exact viscous acceleration uses the same decaying vortex reference",
    )
    for j, s in enumerate(("wcsph", "edac")):
        for i, (field, ylabel) in enumerate(
            (("velocity", "Whole velocity, time RMS (%)"), ("pressure", "Peak wall pressure (%)"))
        ):
            ax = axes[i, j]
            grid(ax, s.upper(), ylabel)
            for variant, name, color, m in (
                ("both", "Baseline", BLUE, "o-"),
                ("no_diffusion", "No diffusion", RED, "s--"),
                ("exact_viscosity", "Exact viscosity", TEAL, "d-"),
                ("exact_viscosity_no_diffusion", "Exact viscosity, no diffusion", PURPLE, "^-"),
                ("periodic", "Periodic", GRAY, "x:"),
            ):
                line(
                    ax,
                    [
                        r
                        for r in data
                        if (r["solver"], r["variant"], r["tight"]) == (s, variant, "false")
                    ],
                    field,
                    name,
                    color,
                    m,
                )
            ax.set(ylim=(0.06, 2.1) if i == 0 else (1.8, 65))
            ax.set_yticks([0.1, 0.2, 0.5, 1, 2] if i == 0 else [2, 5, 10, 20, 50])
            if i == 1:
                ax.set_xlabel("Particles per axis, N")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=5,
        fontsize=10,
    )
    return fig


def costs():
    data = read(DATA / "performance.csv")
    fig, axes = page(
        "How strongly does the choice of grid affect the winner?",
        "Continuity density  •  lines connect measured grids from 40² to 112²  •  filled symbols meet both error limits",
    )
    for j, s in enumerate(("wcsph", "edac")):
        for i, (field, limit) in enumerate((("wall_force", 5), ("peak_normal", 2))):
            ax = axes[i, j]
            grid(
                ax,
                s.upper(),
                ("Initial wall force (%)", "Peak normal velocity (%)")[i],
                (40, 48, 56, 64, 72, 80, 96, 112),
                False,
            )
            if i == 1:
                ax.set_xlabel("Particles per axis, N")
            ax.axhline(limit, color=GRAY, ls=":")
            for g, col, m in (("gradient", BLUE, "o"), ("none", RED, "s")):
                rows = [
                    r
                    for r in data
                    if (r["solver"], r["density_mode"], r["gradient"], r["new_timings"])
                    == (s, "continuity", g, "True")
                ]
                x = [int(r["n"]) for r in rows]
                y = [100 * float(r[field]) for r in rows]
                ax.plot(
                    x,
                    y,
                    ls="-",
                    lw=1.6,
                    color=col,
                    label="Gradient on" if g == "gradient" else "Gradient off",
                )
                passed = [
                    float(r["wall_force"]) <= 0.05 and float(r["peak_normal"]) <= 0.02 for r in rows
                ]
                ax.scatter(
                    x,
                    y,
                    edgecolors=col,
                    c=[col if v else "white" for v in passed],
                    marker=m,
                    zorder=3,
                )
                if i == 1:
                    idx = min(
                        (k for k, v in enumerate(passed) if v),
                        key=lambda k: float(rows[k]["seconds"]),
                    )
                    ax.annotate(
                        f"{x[idx]}² · {float(rows[idx]['seconds']):.2f} s",
                        (x[idx], y[idx]),
                        xytext=(3, -33 if g == "gradient" else 14),
                        textcoords="offset points",
                        color=col,
                        weight="bold",
                    )
            ax.set_ylim((0.8, 6.3) if i == 0 else (1, 2.95))
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
    )
    return fig


if __name__ == "__main__":
    with (
        mpl.rc_context(
            {
                "font.size": 11,
                "axes.spines.right": False,
                "axes.spines.top": False,
                "legend.frameon": False,
                "axes.titleweight": "bold",
                "pdf.fonttype": 42,
            }
        ),
        PdfPages(DATA / "follow_up.pdf", metadata={"CreationDate": None}) as pdf,
    ):
        for draw in (operators, wall, transport, costs):
            figure = draw()
            pdf.savefig(figure)
            plt.close(figure)
