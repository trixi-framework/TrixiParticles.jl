"""Validate Phase 4 output, calculate adjacent rates and plot the coupled error budget."""

import argparse
import csv
import math
from itertools import pairwise, product
from pathlib import Path

from campaign import GEOMETRIES, PATHS, SOLVERS, case_id

HERE = Path(__file__).parent
REGIONS = ("whole", "wall", "interior", "strip", "core")
METRICS = ("velocity", "pressure", "normal", "tangential")
STATS = ("end_error", "peak", "time_rms")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def load(root):
    cases, outcomes, metrics, histories = {}, [], [], []
    for ledger in sorted(root.glob("*_planned.csv")):
        for job in read(ledger):
            key = (
                int(job["n"]),
                job["solver"],
                job["geometry"],
                job["variant"],
                float(job["end_time"]),
                int(job["seed"]),
                job["tight"] == "True",
            )
            path = root / job["case"]
            if job["case"] != case_id(key) or key in cases:
                raise ValueError(f"invalid or duplicate case: {path.name}")
            outcome = path / "outcome.csv"
            status = read(outcome)[0] if outcome.is_file() else {"status": "pending"}
            settings = read(path / "settings.csv")[0] if (path / "settings.csv").is_file() else {}
            record = {**job, **settings, **status}
            outcomes.append(record)
            cases[key] = (record, {})
            if status["status"] != "ok":
                continue
            data = read(path / "metrics.csv")
            history = read(path / "history.csv")
            if {(r["region"], r["metric"]) for r in data} != set(product(REGIONS, METRICS)) or len(
                data
            ) != 20:
                raise ValueError(f"incomplete metrics: {path.name}")
            if len(history) != 55 or len({(r["time"], r["region"]) for r in history}) != 55:
                raise ValueError(f"incomplete history: {path.name}")
            if min(float(r["clearance"]) for r in history) < 0 or any(
                not math.isfinite(float(r[f])) for r in data for f in (*STATS, "peak_time")
            ):
                raise ValueError(f"invalid diagnostics: {path.name}")
            cases[key] = (record, {(r["region"], r["metric"]): r for r in data})
            metrics.extend({**job, **r} for r in data)
            histories.extend({**job, **r} for r in history)
    if not cases:
        raise ValueError(f"no planned campaigns in {root}")
    fields = list(dict.fromkeys(f for r in outcomes for f in r))
    return cases, [{f: r.get(f) for f in fields} for r in outcomes], metrics, histories


def get(cases, n, s, g, v, t, seed=0, tight=False):
    if n == 32 and v in PATHS and not tight:
        v = "fixed"
    return cases.get((n, s, g, v, t, seed, tight), ({}, {}))


def time_check(cases, s, g, v, t, n, m, key, stat, a, b):
    for level, e in ((n, a), (m, b)):
        baseline, _ = get(cases, level, s, g, v, t)
        refined, refined_metrics = get(cases, level, s, g, v, t, tight=True)
        if key not in refined_metrics:
            return "unchecked"
        if int(refined["steps"]) <= int(baseline["steps"]) or abs(
            float(refined_metrics[key][stat]) - e
        ) >= min(0.05 * e, 0.1 * abs(a - b)):
            return "unresolved"
    return "passed"


def orders(cases):
    series = sorted({(s, g, v, t, seed) for _, s, g, v, t, seed, tight in cases if not tight})
    rates, fits = [], []
    for s, g, v, t, seed in series:
        levels = sorted(
            n
            for n, ss, gg, vv, tt, z, tight in cases
            if (s, g, v, t, seed) == (ss, gg, vv, tt, z) and not tight
        )
        if v in PATHS and 32 not in levels and (32, s, g, "fixed", t, seed, False) in cases:
            levels.insert(0, 32)
        for region, metric, stat in product(REGIONS, METRICS, STATS):
            key = region, metric
            id_ = {
                "solver": s,
                "geometry": g,
                "variant": v,
                "end_time": t,
                "seed": seed,
                "region": region,
                "metric": metric,
                "statistic": stat,
            }
            intervals = []
            for n, m in pairwise(levels):
                p = q = a = b = None
                left, A = get(cases, n, s, g, v, t, seed)
                right, B = get(cases, m, s, g, v, t, seed)
                gate = "missing"
                if key in A and key in B:
                    a, b = float(A[key][stat]), float(B[key][stat])
                    if min(a, b) > 1e-12:
                        p = math.log(a / b) / math.log(m / n)
                        q = math.log(a / b) / math.log(float(left["h"]) / float(right["h"]))
                        gate = (
                            time_check(cases, s, g, v, t, n, m, key, stat, a, b)
                            if seed == 0
                            else "unchecked"
                        )
                    else:
                        gate = "roundoff"
                interval = {
                    **id_,
                    "n": n,
                    "next_n": m,
                    "error": a,
                    "next_error": b,
                    "p_dx": p,
                    "p_h": q,
                    "time_check": gate,
                }
                rates.append(interval)
                intervals.append(interval)
            if len(intervals) < 2:
                continue
            a, b = intervals[-2:]
            x, y = a["p_dx"], b["p_dx"]
            fit = None
            status = "missing_or_roundoff"
            if x is not None and y is not None:
                if min(x, y) <= 0 or abs(x - y) > 0.3:
                    status = "unresolved_spatial"
                elif b["time_check"] == "passed":
                    status = "resolved"
                    fit = math.log(a["error"] / b["next_error"]) / math.log(b["next_n"] / a["n"])
                else:
                    status = "time_" + b["time_check"]
            fits.append(
                {
                    **id_,
                    "n": a["n"],
                    "next_n": a["next_n"],
                    "last_n": b["next_n"],
                    "left": x,
                    "right": y,
                    "time_check": b["time_check"],
                    "fit_dx": fit,
                    "status": status,
                }
            )
    return rates, fits


def budget(cases):
    comparisons = []
    for (n, s, g, v, t, seed, tight), (a, data) in sorted(cases.items()):
        if tight or not data:
            continue
        controls = []
        if v != "fixed":
            controls.append(("vs_fixed", g, "fixed", seed))
        if v == "standard":
            controls.append(("diffusivity_at_equal_c", g, "matched", seed))
        if v == "matched_shift":
            controls.append(("shift_at_equal_c_and_diffusion", g, "matched", seed))
        if v == "growing_matched":
            controls.append(("support_at_equal_c", g, "matched", seed))
        if g == "wall":
            controls.append(("vs_periodic", "periodic", v, seed))
        if seed:
            controls.append(("perturbation", g, v, 0))
        for label, geom, var, refseed in controls:
            b, reference = get(cases, n, s, geom, var, t, refseed)
            for region, metric, stat in (
                ("whole", "velocity", "time_rms"),
                ("wall", "normal", "peak"),
                ("wall", "pressure", "peak"),
                ("strip", "normal", "peak"),
                ("core", "velocity", "time_rms"),
                ("whole", "pressure", "time_rms"),
            ):
                key = region, metric
                if key in reference:
                    e, f = float(data[key][stat]), float(reference[key][stat])
                    comparisons.append(
                        {
                            "case": a["case"],
                            "reference": b["case"],
                            "n": n,
                            "solver": s,
                            "geometry": g,
                            "variant": v,
                            "end_time": t,
                            "seed": seed,
                            "comparison": label,
                            "region": region,
                            "metric": metric,
                            "statistic": stat,
                            "error": e,
                            "ref_error": f,
                            "delta": e - f,
                            "ratio": e / f if f > 1e-12 else None,
                        }
                    )
    return comparisons


def operator_orders(rows):
    keys = ("solver", "geometry", "variant", "seed", "region")
    by_series = {}
    for r in rows:
        series = by_series.setdefault(tuple(r[k] for k in keys), {})
        if int(r["n"]) in series:
            raise ValueError(f"duplicate operator probe: {r}")
        series[int(r["n"])] = r
    result = []
    for series, cells in sorted(by_series.items()):
        if series[2:4] == ("matched", "0"):
            cells = {32: by_series[(*series[:2], "fixed", *series[3:])][32], **cells}
        for n, m in pairwise(sorted(cells)):
            a, b = cells[n], cells[m]
            for metric in (
                "compression",
                "divergence_rms",
                "viscosity",
                "diffusion",
                "force",
                "force_eos",
            ):
                e, f = float(a[metric]), float(b[metric])
                p = math.log(e / f) if min(e, f) > 1e-12 else None
                result.append(
                    {
                        **dict(zip(keys, series)),
                        "metric": metric,
                        "n": n,
                        "next_n": m,
                        "error": e,
                        "next_error": f,
                        "p_dx": p / math.log(m / n) if p is not None else None,
                        "p_h": p / math.log(float(a["h"]) / float(b["h"]))
                        if p is not None
                        else None,
                    }
                )
    return result


def figures(dest, cases):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import FormatStrFormatter, LogLocator

    legends = {
        "fixed": "c = 10",
        "matched": "c increases, matched diffusion",
        "standard": "c increases, standard coefficients",
        "matched_shift": "c increases, D and shift matched",
    }
    colors = {
        "fixed": "#B74421",
        "matched": "#007B6D",
        "standard": "#6754A0",
        "matched_shift": "#1764AC",
    }
    with PdfPages(dest / "phase4.pdf", metadata={"CreationDate": None}) as pdf:
        for t in (0.1, 0.01):
            fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
            fig.subplots_adjust(
                left=0.10, right=0.96, top=0.81, bottom=0.15, hspace=0.30, wspace=0.25
            )
            fig.text(0.055, 0.923, "Mach number and resolution refinement", size=21, weight="bold")
            fig.text(
                0.055,
                0.87,
                f"Shared horizon t = {t:g}  •  solid: free slip; dashed: periodic  •  missing points are omitted",
                size=11,
                color="#496277",
            )
            for j, s in enumerate(SOLVERS):
                for i, (region, metric, stat) in enumerate(
                    (("whole", "velocity", "time_rms"), ("wall", "pressure", "peak"))
                ):
                    ax = axes[i, j]
                    ax.set(
                        title=s.upper(),
                        ylabel=(
                            "Velocity time-RMS (%)" if i == 0 else "Peak wall pressure error (%)"
                        ),
                        xscale="log",
                        yscale="log",
                    )
                    ax.grid(axis="y", color="#dbe4eb")
                    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
                    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
                    ax.minorticks_off()
                    for g, v in product(GEOMETRIES, PATHS):
                        points = []
                        for n in (32, 64, 128, 256):
                            _, data = get(cases, n, s, g, v, t)
                            if (region, metric) in data:
                                points.append((n, 100 * float(data[region, metric][stat])))
                        if points:
                            ax.plot(
                                *zip(*points),
                                marker="o",
                                ms=5,
                                lw=1.6,
                                ls="-" if g == "wall" else "--",
                                color=colors[v],
                                label=legends[v] if g == "wall" else None,
                            )
                    ax.set_xticks((32, 64, 128, 256) if t == 0.01 else (32, 64, 128))
                    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
                    if i:
                        ax.set_xlabel("Particles per axis")
            handles, labels = axes[0, 0].get_legend_handles_labels()
            if handles:
                fig.legend(handles, labels, ncol=2, loc="lower center", frameon=False)
            pdf.savefig(fig)
            plt.close(fig)

        rows = (
            "phase1",
            "exact_viscosity",
            "reduced",
            "no_diffusion",
            "antuono",
            "no_shift",
            "taper",
            "growing",
            "matched",
            "matched_shift",
            "standard",
        )
        selected = (
            ("whole", "velocity", "time_rms"),
            ("strip", "normal", "peak"),
            ("wall", "pressure", "peak"),
        )
        fig, axes = plt.subplots(1, 2, figsize=(11, 7.5))
        fig.subplots_adjust(left=0.18, right=0.93, top=0.78, bottom=0.16, wspace=0.28)
        fig.text(
            0.055, 0.92, "How each control changes the wall-run errors", size=20, weight="bold"
        )
        fig.text(
            0.055,
            0.865,
            "128² regular lattice through t = 0.1  •  error ratios relative to the fixed-c baseline",
            size=11,
            color="#496277",
        )
        for ax, s in zip(axes, SOLVERS):
            data = np.full((len(rows), len(selected)), np.nan)
            _, ref = get(cases, 128, s, "wall", "fixed", 0.1)
            for i, v in enumerate(rows):
                _, run = get(cases, 128, s, "wall", v, 0.1)
                for j, (r, m, t) in enumerate(selected):
                    if (r, m) in run and (r, m) in ref and float(ref[r, m][t]) > 1e-12:
                        data[i, j] = float(run[r, m][t]) / float(ref[r, m][t])
            image = ax.imshow(np.log2(data), cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
            ax.set(
                title=s.upper(),
                xticks=range(3),
                xticklabels=("Velocity\nRMS", "Strip normal\npeak", "Wall pressure\npeak"),
                yticks=range(len(rows)),
                yticklabels=[v.replace("_", " ") for v in rows] if s == "edac" else [],
            )
            for (i, j), f in np.ndenumerate(data):
                ax.text(
                    j,
                    i,
                    f"{f:.3g}×" if np.isfinite(f) else "—",
                    ha="center",
                    va="center",
                    color="white" if np.isfinite(f) and abs(np.log2(f)) > 1.3 else "black",
                )
        fig.colorbar(
            image,
            cax=fig.add_axes([0.32, 0.08, 0.54, 0.018]),
            orientation="horizontal",
            ticks=(-2, -1, 0, 1, 2),
            format=lambda x, _: f"{2.0**x:g}×",
        )
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, default=HERE / "results")
    p.add_argument("--plots", action="store_true")
    p.add_argument("--require-complete", action="store_true")
    args = p.parse_args()
    cases, outcomes, metrics, histories = load(args.source)
    args.output.mkdir(parents=True, exist_ok=True)
    rates, fits = orders(cases)
    for name, rows in (
        ("outcomes", outcomes),
        ("metrics", metrics),
        ("histories", histories),
        ("orders", rates),
        ("fits", fits),
        ("budget", budget(cases)),
    ):
        write(args.output / f"{name}.csv", rows)
    probes = args.source / "operators.csv"
    if probes.is_file():
        table = read(probes)
        write(args.output / "operators.csv", table)
        write(args.output / "operator_orders.csv", operator_orders(table))
    if args.plots:
        figures(args.output, cases)
    counts = {s: sum(r["status"] == s for r in outcomes) for s in ("ok", "failed", "pending")}
    print(f"{counts}; {len(rates)} interval orders. Output: {args.output}")
    if args.require_complete and counts["pending"] + counts["failed"]:
        raise SystemExit("some campaigns are incomplete")
