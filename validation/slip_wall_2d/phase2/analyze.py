"""Validate the Phase 2 batches and summarize the matched refinement study."""

import argparse
import csv
import math
import statistics as stats
from itertools import product
from pathlib import Path

HERE = Path(__file__).parent
SOLVERS = ("edac", "wcsph")
PRIMARY = ("baseline", "compression", "compression_diffusion", "all")
SEEDS = (1234, 5678, 9012)
GRIDS = (32, 64, 128)
FIELDS = (
    "velocity",
    "pressure_rms",
    "normal",
    "pressure",
    "strip_normal",
    "strip_pressure",
    "interior",
)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def campaign(root, phase, solver, grids, variants, seeds=(0,)):
    path = root / f"phase2_{solver}_{phase}.csv"
    rows = read(path)
    expected = set(product(grids, variants, seeds))
    for r in rows:
        k = int(r["n"]), r["variant"], int(r["seed"])
        if r["solver"] != solver or k not in expected:
            raise ValueError(f"unexpected or duplicate case {k} in {path}")
        expected.remove(k)
        if "tight" in r and (
            r["tight"] != str(phase.endswith("tight")).lower() or float(r["clearance"]) < 0
        ):
            raise ValueError(f"invalid trajectory {k} in {path}")
        for field, value in r.items():
            if field in ("solver", "variant", "tight"):
                continue
            if field in ("pressure", "coupling") and phase == "affine" and solver == "wcsph":
                continue
            if not math.isfinite(float(value)):
                raise ValueError(f"invalid {field} in {path}")
    if expected:
        raise ValueError(f"missing cases in {path}: {expected}")
    return rows


def refinement(series, solver, variant, field):
    runs = [series[solver, variant, n, False] for n in GRIDS]
    tight = [series[solver, variant, n, True] for n in GRIDS[1:]]
    e = [float(r[field]) for r in runs]
    p, q = math.log2(e[0] / e[1]), math.log2(e[1] / e[2])
    changes = [abs(float(b[field]) - float(a[field])) for a, b in zip(runs[1:], tight)]
    time_ok = all(
        int(b["steps"]) > int(a["steps"])
        and d < min(0.05 * float(a[field]), 0.1 * abs(e[1] - e[2]))
        for a, b, d in zip(runs[1:], tight, changes)
    )
    resolved = time_ok and min(p, q) > 0 and abs(p - q) <= 0.3
    return {
        "solver": solver,
        "variant": variant,
        "metric": field,
        "e32": e[0],
        "e64": e[1],
        "e128": e[2],
        "p32_64": p,
        "p64_128": q,
        "time_ok": time_ok,
        "max_relative_time_change": max(d / a for d, a in zip(changes, e[1:])),
        "resolved_fit": (p + q) / 2 if resolved else None,
    }


def summarize(root, dest):
    operators, diffusion, moving = [], [], []
    for s in SOLVERS:
        single = ("density_only", "edac_only") if s == "edac" else ()
        operators.extend(
            campaign(
                root,
                "affine",
                s,
                (*GRIDS, 256),
                ("baseline", "compression", "periodic", *single),
                (0, *SEEDS),
            )
        )
        diffusion.extend(
            campaign(root, "diffusion", s, (*GRIDS, 256), ("baseline", "periodic", "diffusion"))
        )
        controls = ("periodic", "shift", "diffusion", *single)
        for phase, ns, variants, seeds in (
            ("core", GRIDS, PRIMARY, (0,)),
            ("controls", GRIDS, controls, (0,)),
            ("tight", GRIDS[1:], PRIMARY, (0,)),
            ("controls_tight", GRIDS[1:], controls, (0,)),
            ("jitter", GRIDS[:2], PRIMARY, SEEDS),
            ("stress", (48,), PRIMARY, (1234,)),
        ):
            for r in campaign(root, phase, s, ns, variants, seeds):
                moving.append(dict(phase=phase, t_end=0.3 if phase == "stress" else 0.1, **r))
    for table, name in ((operators, "compression"), (diffusion, "diffusion")):
        regular = {
            (r["solver"], r["variant"], r["n"]): float(r["wall"]) for r in table if r["seed"] == "0"
        }
        for s, n in product(SOLVERS, (*GRIDS, 256)):
            if not math.isclose(
                regular[s, name, str(n)], regular[s, "periodic", str(n)], abs_tol=1e-12
            ):
                raise ValueError(f"periodic mismatch in {name} for {s} N={n}")
    series = {
        (r["solver"], r["variant"], int(r["n"]), r["tight"] == "true"): r
        for r in moving
        if r["seed"] == "0"
    }
    rates = [
        refinement(series, s, v, f) for s, v in sorted({k[:2] for k in series}) for f in FIELDS
    ]
    timings = read(root / "phase2_serial.csv")
    perf = []
    for s, v in product(SOLVERS, PRIMARY):
        group = [r for r in timings if (r["solver"], r["variant"]) == (s, v)]
        if sorted(int(r["rep"]) for r in group) != [1, 2, 3, 4, 5]:
            raise ValueError(f"incomplete timing block for {s}/{v}")
        for row in group:
            ref = series[s, v, 64, False]
            if not math.isfinite(float(row["seconds"])) or float(row["seconds"]) <= 0:
                raise ValueError(f"invalid timing for {s}/{v}")
            if int(row["n"]) != 64 or any(
                not math.isclose(float(row[k]), float(ref[k]), rel_tol=1e-9)
                for k in ("normal", "pressure", "clearance")
            ):
                raise ValueError(f"benchmark did not reproduce accuracy run: {row}")
        q1, med, q3 = stats.quantiles([float(r["seconds"]) for r in group], method="inclusive")
        perf.append({"solver": s, "variant": v, "n": 64, "median": med, "q25": q1, "q75": q3})
    if len(timings) != 40:
        raise ValueError("unexpected timing rows")
    for name, data in (
        ("operators", operators),
        ("diffusion", diffusion),
        ("moving", moving),
        ("orders", rates),
        ("timings", timings),
        ("performance", perf),
    ):
        write(dest / f"{name}.csv", data)
    print(
        f"{len(operators)} compression, {len(diffusion)} diffusion, {len(moving)} trajectories, "
        f"{len(timings)} timings. Time checks: {sum(r['time_ok'] for r in rates)}/{len(rates)}."
    )


def plots(dest):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import LogLocator, StrMethodFormatter

    operators, diffusion, moving = [
        read(dest / f"{name}.csv") for name in ("operators", "diffusion", "moving")
    ]
    blue, red, teal, gray = "#145da9", "#bc4a23", "#027567", "#516475"

    def page(title, subtitle):
        fig, ax = plt.subplots(2, 2, figsize=(12, 8))
        fig.subplots_adjust(left=0.1, right=0.95, top=0.8, bottom=0.15, wspace=0.26, hspace=0.48)
        fig.text(0.055, 0.923, title, weight="bold", size=21)
        fig.text(0.055, 0.866, subtitle, color=gray, size=11)
        for a in ax.flat:
            a.grid(axis="y", color="#dbe4eb")
            a.set_axisbelow(True)
        return fig, ax

    def curve(ax, data, solver, variant, metric, name, color, marker):
        xy = sorted(
            (int(r["n"]), float(r[metric]) * 100)
            for r in data
            if r["solver"] == solver
            and r["variant"] == variant
            and r["seed"] == "0"
            and r.get("tight", "false") == "false"
        )
        xs, ys = zip(*xy)
        ax.loglog(xs, ys, marker, color=color, lw=2, label=name, ms=6)
        ax.set_xticks(xs, labels=xs)
        ax.minorticks_off()
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))

    with (
        mpl.rc_context(
            {
                "font.size": 11,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "pdf.fonttype": 42,
                "legend.frameon": False,
            }
        ),
        PdfPages(dest / "phase2.pdf", metadata={"CreationDate": None}) as pdf,
    ):
        fig, axs = page(
            "Compression and diffusion near a free-slip wall",
            "Regular lattice, h/Δx = 2.5. Reflected and fully periodic curves coincide to roundoff.",
        )
        for col, s in enumerate(SOLVERS):
            for row, (data, variant) in enumerate(
                ((operators, "compression"), (diffusion, "diffusion"))
            ):
                a = axs[row, col]
                for v, label, color, marker in (
                    ("baseline", "Stationary dummies", red, "o-"),
                    (variant, "Reflected", blue, "s-"),
                    ("periodic", "Periodic", teal, "x--"),
                ):
                    curve(a, data, s, v, "wall", label, color, marker)
                a.set(
                    title=s.upper(), ylabel=("Density-rate error (%)", "Diffusion error (%)")[row]
                )
                if row:
                    a.set_xlabel("Particles per axis")
        fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3)
        pdf.savefig(fig)
        plt.close(fig)
        fig, axs = page(
            "Moving vortex: effect of reflected compression",
            "The wall runs include viscous images. EDAC compression reflects both density and pressure rates.",
        )
        for col, s in enumerate(SOLVERS):
            for row, field in enumerate(("normal", "pressure")):
                a = axs[row, col]
                for v, label, color, marker in (
                    ("baseline", "Viscosity only", red, "o-"),
                    ("compression", "+ Compression", blue, "s-"),
                    ("all", "+ Diffusion and shift taper", teal, "^--"),
                    ("periodic", "Periodic", gray, "x:"),
                ):
                    curve(a, moving, s, v, field, label, color, marker)
                a.set(
                    title=s.upper(),
                    ylabel=("Peak normal error (%)", "Peak pressure error (%)")[row],
                )
                if row:
                    a.set_xlabel("Particles per axis")
        fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4)
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    if args.source:
        args.output.mkdir(parents=True, exist_ok=True)
        summarize(args.source, args.output)
    if args.plots:
        plots(args.output)
