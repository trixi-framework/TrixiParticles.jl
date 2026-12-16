"""Validate Phase 3 batches and generate convergence and work–accuracy tables."""

import argparse
import csv
import math
import statistics as stats
from itertools import product
from pathlib import Path

HERE = Path(__file__).parent
METHODS = ("fixed", "dynamic", "affine", "mirrored", "mirrored_affine", "continuity")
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


def checked(path, fields, expected):
    rows = read(path)
    keys = [tuple(r[k] for k in fields) for r in rows]
    expected = {tuple(map(str, key)) for key in expected}
    if set(keys) != expected or len(keys) != len(expected):
        raise ValueError(f"missing, extra, or duplicate rows in {path}")
    return rows


def collect(root, output):
    regions = ("wall", "interior", "whole", "strip", "core")
    replays = ("native", "exact_fluid", "exact_dummy", "exact_both")
    frozen = checked(
        root / "phase3_stages.csv",
        ("n", "mode", "region", "replay"),
        product((*GRIDS, 256), METHODS, regions, replays),
    )
    balances = checked(
        root / "phase3_stages_balance.csv", ("n", "mode"), product((*GRIDS, 256), METHODS)
    )
    layers = checked(
        root / "phase3_stages_layers.csv",
        ("n", "mode", "region", "layer", "replay"),
        (
            (n, mode, region, row, replay)
            for n, mode, region, row in product(
                (*GRIDS, 256), METHODS, ("fluid", "dummy"), range(1, 6)
            )
            for replay in (replays if region == "fluid" else ("native",))
        ),
    )
    columns = checked(
        root / "phase3_column.csv",
        ("n", "solver", "condition", "order"),
        product(GRIDS, ("edac", "wcsph"), ("affine", "gravity", "accelerating"), (0, 1)),
    )
    moving = []
    for mode in METHODS:
        for phase, grids in (("moving", GRIDS), ("tight", GRIDS[1:]), ("stress", (48,))):
            data = checked(
                root / f"phase3_{phase}_{mode}.csv", ("n", "mode"), product(grids, (mode,))
            )
            for r in data:
                if r["tight"] != str(phase == "tight").lower() or int(r["seed"]) != (
                    1234 if phase == "stress" else 0
                ):
                    raise ValueError(f"wrong run controls: {r}")
                if (
                    float(r["minrho"]) <= 0
                    or float(r["max_volume"]) <= 0
                    or float(r["clearance"]) < 0
                ):
                    raise ValueError(f"invalid trajectory: {r}")
                moving.append({"phase": phase, **r})
    series = {(r["phase"], r["mode"], int(r["n"])): r for r in moving}
    frozen_errors = {
        (r["mode"], r["region"], int(r["n"])): float(r["force"])
        for r in frozen
        if r["replay"] == "native"
    }
    orders = []
    for mode in METHODS:
        for region in regions:
            for n, k in zip(GRIDS, (64, 128, 256)):
                a, b = frozen_errors[mode, region, n], frozen_errors[mode, region, k]
                orders.append(
                    {
                        "mode": mode,
                        "metric": f"force_{region}",
                        "n": n,
                        "next_n": k,
                        "error": a,
                        "next_error": b,
                        "order": math.log2(a / b),
                        "time_check": "not_applicable",
                    }
                )
        for field in FIELDS:
            errors = [float(series["moving", mode, n][field]) for n in GRIDS]
            time_ok = all(
                int(series["tight", mode, n]["steps"]) > int(series["moving", mode, n]["steps"])
                and abs(float(series["tight", mode, n][field]) - e)
                < min(0.05 * e, 0.1 * abs(errors[2] - errors[1]))
                for n, e in zip(GRIDS[1:], errors[1:])
            )
            for n, k, a, b in zip(GRIDS, GRIDS[1:], errors, errors[1:]):
                orders.append(
                    {
                        "mode": mode,
                        "metric": field,
                        "n": n,
                        "next_n": k,
                        "error": a,
                        "next_error": b,
                        "order": math.log2(a / b),
                        "time_check": "passed" if time_ok else "unresolved",
                    }
                )
    timing_path = root / "phase3_serial.csv"
    timings = checked(timing_path, ("n", "mode", "rep"), product(GRIDS[:2], METHODS, range(1, 6)))
    performance = []
    for n, mode in product(GRIDS[:2], METHODS):
        ref = series["moving", mode, n]
        matching = [r for r in timings if (int(r["n"]), r["mode"]) == (n, mode)]
        if not all(
            math.isclose(float(r[k]), float(ref[k]), rel_tol=1e-9)
            for r in matching
            for k in ("normal", "pressure", "clearance")
        ):
            raise ValueError(f"unreproduced timed trajectory {n}/{mode}")
        q1, med, q3 = stats.quantiles([float(r["seconds"]) for r in matching], method="inclusive")
        performance.append(
            {
                "n": n,
                "mode": mode,
                "median": med,
                "q25": q1,
                "q75": q3,
                "force": frozen_errors[mode, "wall", n],
                **{k: ref[k] for k in ("normal", "pressure", "velocity")},
            }
        )
    for name, data in (
        ("force", frozen),
        ("layers", layers),
        ("balance", balances),
        ("columns", columns),
        ("moving", moving),
        ("orders", orders),
        ("timings", timings),
        ("performance", performance),
    ):
        write(output / f"{name}.csv", data)
    print(
        f"{len(balances)} frozen reconstructions, {len(moving)} trajectories, {len(columns)} column cases, {len(timings)} timings."
    )


def plots(root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import LogLocator, StrMethodFormatter

    data = {n: read(root / f"{n}.csv") for n in ("force", "moving", "performance", "layers")}
    colors = dict(zip(METHODS, ("#bd421c", "#714f9b", "#835333", "#0063a6", "#00a0a5", "#267244")))
    labels = dict(
        zip(METHODS, ("Fixed", "Dynamic", "Affine", "Reflected sum", "Sum + affine", "Continuity"))
    )

    def figure(title, subtitle):
        fig, axs = plt.subplots(2, 2, figsize=(12, 8))
        fig.subplots_adjust(left=0.095, right=0.95, top=0.80, bottom=0.15, wspace=0.28, hspace=0.45)
        fig.text(0.055, 0.923, title, weight="bold", size=21)
        fig.text(0.055, 0.866, subtitle, size=11, color="#496277")
        for ax in axs.flat:
            ax.grid(axis="y", color="#dbe4eb")
        return fig, axs

    def curve(ax, method, rows, x, y, logx=True):
        pts = sorted((float(r[x]), 100 * float(r[y])) for r in rows if r["mode"] == method)
        ax.plot(*zip(*pts), "o-", lw=1.8, color=colors[method], label=labels[method])
        if logx:
            ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.minorticks_off()

    with PdfPages(root / "phase3.pdf", metadata={"CreationDate": None}) as pdf:
        fig, axs = figure(
            "Boundary reconstruction: frozen and moving errors",
            "WCSPH Taylor–Green vortex with viscous images. Continuity uses Phase 2 reflected compression.",
        )
        for ax, key, title, region in zip(
            axs.flat,
            ("force", "force", "normal", "pressure"),
            (
                "Initial force: kernel-radius wall band",
                "Initial force: fixed wall strip",
                "Moving vortex: peak normal error",
                "Moving vortex: peak pressure error",
            ),
            ("wall", "strip", None, None),
        ):
            rows = (
                [r for r in data["force"] if r["region"] == region and r["replay"] == "native"]
                if region
                else [r for r in data["moving"] if r["phase"] == "moving"]
            )
            for m in METHODS:
                curve(ax, m, rows, "n", key)
            ns = (*GRIDS, 256) if region else GRIDS
            ax.set(
                title=title,
                ylabel="Error (%)",
                xlabel="Particles per axis",
                xticks=ns,
                xticklabels=ns,
            )
        fig.legend(
            *axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=6, frameon=False
        )
        pdf.savefig(fig)
        plt.close(fig)
        fig, axs = figure(
            "Why the reconstruction controls matter",
            "At left: frozen pressure replays at 128². At right: median integration cost at 32² and 64².",
        )
        for i, region in enumerate(("wall", "strip")):
            a, b = axs[i]
            for m in METHODS:
                rows = [
                    r
                    for r in data["force"]
                    if r["region"] == region and r["n"] == "128" and r["mode"] == m
                ]
                y = {r["replay"]: 100 * float(r["force"]) for r in rows}
                a.semilogy(range(4), list(y.values()), "o-", color=colors[m], label=labels[m])
                curve(b, m, data["performance"], "median", ("normal", "pressure")[i], False)
            a.set(
                xticks=range(4),
                xticklabels=("Native", "Exact fluid", "Exact dummy", "Both exact"),
                title=f"Force replay: {region}",
                ylabel="Error (%)",
            )
            b.set(
                xlabel="Median integration (s)",
                ylabel="Error (%)",
                title=("Peak normal", "Peak pressure")[i],
            )
        fig.legend(
            *axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=6, frameon=False
        )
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
        collect(args.source, args.output)
    if args.plots:
        plots(args.output)
