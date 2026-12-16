"""Check the matched pressure-reconstruction batches and render the comparison."""

import argparse
import math
from itertools import pairwise, product
from pathlib import Path

from analyze import checked, read, write

HERE = Path(__file__).parent
DENSITIES = ("fixed_sum", "reflected_sum", "continuity")
METHODS = ("adami", "affine", "marrone")
GRIDS = (32, 64, 128)
INPUTS = ("native", "shared_eos", "exact")
METRICS = ("normal", "pressure", "velocity", "pressure_rms", "strip_pressure", "strip_normal")


def collect(source, dest):
    layers = checked(
        source / "phase3_ghost_layers.csv",
        ("n", "density", "method", "input", "layer"),
        product((*GRIDS, 256), DENSITIES, METHODS, INPUTS, range(1, 6)),
    )
    forces = checked(
        source / "phase3_ghost_layers_force.csv",
        ("n", "density", "method", "input", "region"),
        product(
            (*GRIDS, 256),
            DENSITIES,
            METHODS,
            INPUTS,
            ("wall", "interior", "whole", "strip", "core"),
        ),
    )
    for r in layers:
        count = int(r["count"])
        if count != 2 * int(r["n"]) or not math.isfinite(float(r["pressure_rms"])):
            raise ValueError(f"bad pressure layer: {r}")
        if (
            r["method"] != "adami"
            and sum(int(r[f]) for f in ("affine", "fallback", "unsupported")) != count
        ):
            raise ValueError(f"inconsistent stencil counts: {r}")
    if not all(math.isfinite(float(r["force"])) for r in forces):
        raise ValueError("nonfinite frozen force errors")

    moving = []
    for density, (phase, ns, seed, end) in product(
        DENSITIES,
        (
            ("moving", GRIDS, 0, 0.1),
            ("tight", GRIDS[1:], 0, 0.1),
            ("stress", (48,), 1234, 0.3),
        ),
    ):
        runs = checked(
            source / f"phase3_ghost_{phase}_{density}.csv",
            ("n", "density", "mode"),
            product(ns, (density,), METHODS),
        )
        for r in runs:
            if (
                r["tight"] != str(phase == "tight").lower()
                or int(r["seed"]) != seed
                or float(r["t_end"]) != end
            ):
                raise ValueError(f"wrong run controls: {r}")
            if (
                not float(r["minrho"]) > 0
                or not float(r["clearance"]) >= 0
                or not all(
                    math.isfinite(float(r[k])) for k in (*METRICS, "pressure_drift", "max_volume")
                )
            ):
                raise ValueError(f"invalid trajectory: {r}")
            moving.append({"phase": phase, **r})

    # Confirm that overlap with Phase 3 is the same experiment, not just similar labels.
    refs = {(r["phase"], int(r["n"]), r["mode"]): r for r in read(HERE / "moving.csv")}
    overlap = {
        ("fixed_sum", "adami"): "fixed",
        ("fixed_sum", "affine"): "affine",
        ("reflected_sum", "adami"): "mirrored",
        ("reflected_sum", "affine"): "mirrored_affine",
        ("continuity", "adami"): "continuity",
    }
    for r in moving:
        old_mode = overlap.get((r["density"], r["mode"]))
        if old_mode and not all(
            math.isclose(
                float(r[k]),
                float(refs[r["phase"], int(r["n"]), old_mode][k]),
                rel_tol=1e-8,
                abs_tol=1e-10,
            )
            for k in (*METRICS, "clearance", "pressure_drift")
        ):
            raise ValueError(f"Phase 3 baseline mismatch: {r}")

    series = {(r["phase"], r["density"], r["mode"], int(r["n"])): r for r in moving}
    orders = []
    for density, method, field in product(DENSITIES, METHODS, METRICS):
        cases = [series["moving", density, method, n] for n in GRIDS]
        errors = [float(r[field]) for r in cases]
        tight = [series["tight", density, method, n] for n in GRIDS[1:]]
        changes = [abs(float(r[field]) - e) for r, e in zip(tight, errors[1:])]
        time_ok = all(
            int(t["steps"]) > int(r["steps"])
            and d < min(0.05 * e, 0.1 * abs(errors[2] - errors[1]))
            for d, e, t, r in zip(changes, errors[1:], tight, cases[1:])
        )
        p, q = (math.log2(a / b) for a, b in pairwise(errors))
        orders.append(
            {
                "density": density,
                "method": method,
                "metric": field,
                "p32_64": p,
                "p64_128": q,
                "time_ok": time_ok,
                "resolved_fit": (p + q) / 2
                if time_ok and min(p, q) > 0 and abs(p - q) <= 0.3
                else None,
            }
        )

    for name, rows in (
        ("layers", layers),
        ("force", forces),
        ("moving", moving),
        ("orders", orders),
    ):
        write(dest / f"{name}.csv", rows)
    print(
        f"Validated {len(layers)} layer rows, {len(forces)} force errors, {len(moving)} trajectories. "
        f"Time checks: {sum(r['time_ok'] for r in orders)}/{len(orders)}."
    )


def plot(dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import LogLocator, StrMethodFormatter

    colors = dict(zip(METHODS, ("#c24c30", "#76539a", "#00786e")))
    labels = dict(zip(METHODS, ("Adami", "Direct affine", "Marrone")))
    title = dict(
        zip(DENSITIES, ("Fixed-mass summation", "Reflected summation", "Continuity density"))
    )
    layers, moving = (read(dest / f"{n}.csv") for n in ("layers", "moving"))

    def page(heading, caption):
        fig, axs = plt.subplots(2, 3, figsize=(13.2, 7.5))
        fig.subplots_adjust(
            left=0.085, right=0.965, top=0.793, bottom=0.16, hspace=0.45, wspace=0.34
        )
        fig.text(0.055, 0.923, heading, size=20, weight="bold")
        fig.text(0.055, 0.867, caption, size=11, color="#496277")
        for ax in axs.flat:
            ax.grid(axis="y", color="#dbe4eb")
            ax.set_axisbelow(True)
        return fig, axs

    def draw(ax, rows, key, field, factor):
        for method in METHODS:
            pts = sorted(
                (int(r[key]), factor * float(r[field]))
                for r in rows
                if r.get("method", r.get("mode")) == method
            )
            ax.semilogy(
                *zip(*pts),
                {"adami": "o-", "affine": "s--", "marrone": "^:"}[method],
                lw=1.8,
                markerfacecolor="none" if method == "marrone" else colors[method],
                color=colors[method],
                label=labels[method],
            )
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.minorticks_off()

    with PdfPages(dest / "extrapolation.pdf", metadata={"CreationDate": None}) as pdf:
        fig, axs = page(
            "Pressure reconstruction on identical samples",
            "128² regular lattice. Inputs and fluid volumes are shared across methods; RMS is absolute.",
        )
        for row, inp in enumerate(("exact", "shared_eos")):
            for col, density in enumerate(DENSITIES):
                ax = axs[row, col]
                data = [
                    r for r in layers if (r["n"], r["input"], r["density"]) == ("128", inp, density)
                ]
                draw(ax, data, "layer", "pressure_rms", 1)
                ax.set(title=title[density], xticks=range(1, 6), ylim=(0.0007, 0.55))
                if col == 0:
                    ax.set_ylabel(
                        ("Exact input" if row == 0 else "Shared EOS input") + "\nDummy pressure RMS"
                    )
                if row:
                    ax.set_xlabel("Dummy layer (1 is nearest)")
        fig.legend(
            *axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig, axs = page(
            "Moving-vortex refinement by pressure reconstruction",
            "Each run uses its own pressure reconstruction in the complete RHS. All use reflected viscosity.",
        )
        for row, field in enumerate(("normal", "pressure")):
            for col, density in enumerate(DENSITIES):
                ax = axs[row, col]
                data = [r for r in moving if r["phase"] == "moving" and r["density"] == density]
                draw(ax, data, "n", field, 100)
                ax.set_xscale("log", base=2)
                ax.set(
                    title=title[density],
                    xticks=GRIDS,
                    xticklabels=GRIDS,
                    ylim=(0.055, 5.2) if row == 0 else (2.1, 50),
                )
                if col == 0:
                    ax.set_ylabel(("Peak normal" if row == 0 else "Peak pressure") + " error (%)")
                if row:
                    ax.set_xlabel("Particles per axis")
        fig.legend(
            *axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
        )
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "extrapolation")
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    if args.source:
        args.output.mkdir(parents=True, exist_ok=True)
        collect(args.source, args.output)
    if args.plots:
        plot(args.output)
