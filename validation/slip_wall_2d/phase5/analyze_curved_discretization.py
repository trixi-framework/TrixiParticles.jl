"""Summarize the curved-wall pressure and viscosity corrections."""

import argparse
import math
from itertools import pairwise, product
from pathlib import Path

from analyze import read, write

HERE = Path(__file__).parent
SHAPES = {"ellipse": (24, 32, 48), "sphere": (12, 16, 20)}


def collect(root):
    tables = {
        name: read(root / f"phase5_curved_{suffix}.csv")
        for name, suffix in (
            ("pressure", "pressure_matched"),
            ("ellipse", "visc_ellipse"),
            ("sphere", "visc_sphere"),
            ("sphere_joint", "sphere_joint"),
            ("swirl", "swirl_final"),
        )
    }
    sphere = [
        {"operator": "quadratic", **r}
        for kind in ("analytic", "sampled")
        for r in read(root / f"phase5_curved_moving_{kind}.csv")
    ]
    sphere.extend({"operator": "adami", **r} for r in read(HERE / "curvature_results/moving.csv"))
    tables["moving_sphere"] = sphere
    counts = {
        "pressure": 27,
        "ellipse": 12,
        "sphere": 12,
        "sphere_joint": 5,
        "swirl": 18,
        "moving_sphere": 14,
    }
    for name, count in counts.items():
        if len(tables[name]) != count:
            raise ValueError(f"{name}: expected {count} cases, found {len(tables[name])}")
        for r in tables[name]:
            if not all(
                math.isfinite(float(v))
                for k, v in r.items()
                if k
                not in (
                    "shape",
                    "kind",
                    "operator",
                    "replay",
                    "swirl",
                    "tight",
                    "viscous_operator",
                    "curvature_pressure",
                )
            ):
                raise ValueError(f"invalid diagnostic: {r}")
            if "clearance" in r and float(r["clearance"]) < 0:
                raise ValueError(f"negative clearance: {r}")

    orders = []
    for shape, (kind, op) in product(
        SHAPES, product(("analytic", "sampled"), ("adami", "quadratic"))
    ):
        a = {
            int(r["n"]): float(r["residual"])
            for r in tables[shape]
            if (r["kind"], r["viscous_operator"]) == (kind, op)
        }
        for n, m in pairwise(SHAPES[shape]):
            p = None if min(a[n], a[m]) <= 1e-12 else math.log(a[n] / a[m]) / math.log(m / n)
            orders.append(
                {
                    "shape": shape,
                    "kind": kind,
                    "operator": op,
                    "n": n,
                    "next_n": m,
                    "error": a[n],
                    "next_error": a[m],
                    "order": p,
                }
            )
    tables["orders"] = orders
    time = []
    for kind, field in product(("analytic", "sampled"), ("velocity", "normal", "pressure")):
        group = {
            (int(r["n"]), r["tight"]): r
            for r in sphere
            if r["operator"] == "quadratic" and r["kind"] == kind
        }
        a, b, c = (group[k] for k in ((12, "false"), (16, "false"), (16, "true")))
        ea, eb, ec = (float(r[field]) for r in (a, b, c))
        state = (
            "roundoff"
            if max(ea, eb, ec) < 1e-12
            else (
                "passed"
                if int(c["steps"]) > int(b["steps"])
                and abs(ec - eb) < min(0.05 * eb, 0.1 * abs(ea - eb))
                else "unresolved"
            )
        )
        time.append(
            {"kind": kind, "field": field, "n": 16, "normal": eb, "tight": ec, "status": state}
        )
    tables["time_checks"] = time
    return tables


def plots(tables, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8))
    fig.subplots_adjust(left=0.10, right=0.95, top=0.79, bottom=0.16, hspace=0.45, wspace=0.30)
    fig.text(
        0.055,
        0.923,
        "Curved walls: viscous consistency and pressure reconstruction",
        size=19,
        weight="bold",
    )
    fig.text(
        0.055,
        0.87,
        "Matched comparisons resolve the two errors with separate operator changes.",
        size=11,
        color="#496277",
    )
    colors = {"analytic": "#1765a6", "sampled": "#027f71"}
    for ax in axes.flat:
        ax.grid(axis="y", color="#dbe4eb")
        ax.set_axisbelow(True)
    for i, shape in enumerate(SHAPES):
        ax = axes[0, i]
        for kind, op in product(colors, ("adami", "quadratic")):
            rows = [r for r in tables[shape] if (r["kind"], r["viscous_operator"]) == (kind, op)]
            pts = sorted((int(r["n"]), max(1e-15, float(r["residual"]))) for r in rows)
            ax.semilogy(
                *zip(*pts),
                marker="o",
                lw=1.8,
                color=colors[kind],
                ls="--" if op == "adami" else "-",
                label=f"{kind} / {op}",
            )
        ax.set(
            title=shape.capitalize(),
            xticks=SHAPES[shape],
            xlabel="Particles per major radius",
            ylabel="Wall viscous error (RMS)",
        )
    for i, geometry in enumerate(("disk", "annulus")):
        swirl = str(i == 1).lower()
        ax = axes[1, i]
        for replay, c in (
            ("native", "#aa4526"),
            ("exact_wall", "#715193"),
            ("centrifugal", "#007b6b"),
        ):
            pts = sorted(
                (int(r["n"]), 100 * float(r["radial"]))
                for r in tables["pressure"]
                if (r["kind"], r["swirl"], r["replay"]) == ("analytic", swirl, replay)
            )
            ax.semilogy(
                *zip(*pts),
                color=c,
                marker="o" if replay != "centrifugal" else "x",
                lw=1.8,
                label=replay.replace("_", " "),
            )
        if i == 0:
            pts = sorted(
                (int(r["n"]), 100 * float(r["radial"]))
                for r in tables["pressure"]
                if (r["kind"], r["replay"]) == ("sampled", "centrifugal")
            )
            ax.semilogy(*zip(*pts), "s:", color="#007b6b", label="sampled centrifugal")
        ax.set(
            title=geometry.capitalize(),
            xticks=[n for n, _ in pts],
            xlabel="Particles per outer radius",
            ylabel="Radial pressure-force error (%)",
        )
    for j in (0, 1):
        handles, labels = axes[j, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            ncol=4,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.075 - 0.047 * j),
            frameon=False,
        )
    fig.savefig(dest / "curved_discretization.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, default=HERE / "discretization_results")
    p.add_argument("--plots", action="store_true")
    args = p.parse_args()
    tables = collect(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write(args.output / f"{name}.csv", rows)
    if args.plots:
        plots(tables, args.output)
    print({name: len(rows) for name, rows in tables.items()})
