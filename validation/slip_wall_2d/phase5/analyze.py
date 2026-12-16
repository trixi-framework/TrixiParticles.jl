"""Collect, verify and plot the Phase 5 geometry validation campaigns."""

import argparse
import csv
import math
import statistics as st
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

from campaign import GROUPS, case_id, schedule

HERE = Path(__file__).parent
CASES = ("vortex", "acoustic", "oscillation", "disk", "couette", "couette_noslip")
FIELDS = {
    "vortex": ("velocity", "normal", "tangential", "pressure"),
    "acoustic": ("velocity", "pressure", "leakage", "phase_error", "amplitude_loss"),
    "oscillation": ("velocity", "pressure", "leakage"),
    "disk": ("velocity", "pressure", "radial", "viscous", "viscous_torque"),
    "couette": ("velocity", "pressure", "radial", "viscous", "viscous_torque"),
    "couette_noslip": ("velocity", "pressure", "inner_torque_error", "outer_torque_error"),
}


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def key(row):
    return (
        row["case"],
        int(row["n"]),
        row["solver"],
        row["kind"],
        int(row["dim"]),
        float(row["c"]),
        row["tight"].lower() == "true",
    )


def load(root):
    cases, histories, outcomes = {}, [], []
    for group in GROUPS:
        planned = read(root / f"{group}_planned.csv")
        if {key(r) for r in planned} != set(schedule(group)) or len(planned) != len(
            schedule(group)
        ):
            raise ValueError(f"incorrect plan for {group}")
        for job in planned:
            k = key(job)
            if job["id"] != case_id(k) or k in cases:
                raise ValueError(f"invalid or repeated case: {job}")
            status_path = root / f"{job['id']}.status"
            rc = status_path.read_text() if status_path.exists() else ""
            outcomes.append({**job, "status": "ok" if rc == "0" else "failed" if rc else "pending"})
            if rc != "0":
                continue
            case = job["case"]
            path = root / job["id"]
            (result,) = read(path / "result.csv")
            r = {**job, **result}
            if key(r) != k or float(r["clearance"]) < 0:
                raise ValueError(f"invalid result: {r}")
            for name, value in result.items():
                if name not in (
                    "solver",
                    "kind",
                    "tight",
                    "swirl",
                    "oscillating",
                ) and not math.isfinite(float(value)):
                    raise ValueError(f"nonfinite value: {r}")
            data = read(path / "history.csv")
            times = [float(t["t"]) for t in data]
            if len(times) != (121 if case in ("acoustic", "oscillation") else 11) or times[0] != 0:
                raise ValueError(f"invalid history: {path}")
            if (
                not all(t < u for t, u in pairwise(times))
                or min(float(t["clearance"]) for t in data) < 0
            ):
                raise ValueError(f"invalid history: {path}")
            if case == "acoustic":
                r["amplitude_loss"] = abs(1 - float(r["amplitude"]))
            if case == "couette_noslip":
                ref = float(r["reference_torque"])
                r["inner_torque_error"] = abs(float(r["inner_torque"]) - ref) / ref
                r["outer_torque_error"] = abs(float(r["outer_torque"]) + ref) / ref
            cases[k] = r
            histories.extend({**job, **t} for t in data)
    return cases, histories, outcomes


def rates(cases):
    series = defaultdict(dict)
    for (case, n, solver, kind, dim, c, tight), r in cases.items():
        if tight:
            continue
        path = "fixed_c" if c == 10 else "matched_mach"
        series[case, solver, kind, dim, path][n] = r
    adjacent, fits = [], []
    for (case, solver, kind, dim, path), data in sorted(series.items()):
        if path == "matched_mach" and (case, 32, solver, kind, dim, 10.0, False) in cases:
            data[32] = cases[case, 32, solver, kind, dim, 10.0, False]
        for metric in FIELDS[case]:
            label = {
                "case": case,
                "solver": solver,
                "kind": kind,
                "dim": dim,
                "path": path,
                "metric": metric,
            }
            intervals = []
            for n, m in pairwise(sorted(data)):
                a, b = abs(float(data[n][metric])), abs(float(data[m][metric]))
                p = math.log(a / b) / math.log(m / n) if min(a, b) > 1e-12 else None
                gate = "roundoff" if p is None else "passed"
                maxchange = None
                if p is not None:
                    changes = []
                    for j, e in ((n, a), (m, b)):
                        current = data[j]
                        tighter = cases.get((*key(current)[:-1], True))
                        if tighter is None:
                            gate = "unchecked"
                            break
                        delta = abs(abs(float(tighter[metric])) - e)
                        changes.append(delta / e)
                        if int(tighter["steps"]) <= int(current["steps"]) or delta >= min(
                            0.05 * e, 0.1 * abs(a - b)
                        ):
                            gate = "unresolved"
                    if changes:
                        maxchange = max(changes)
                interval = {
                    **label,
                    "n": n,
                    "next_n": m,
                    "error": a,
                    "next_error": b,
                    "p": p,
                    "time_check": gate,
                    "max_relative_time_change": maxchange,
                }
                adjacent.append(interval)
                intervals.append(interval)
            if len(intervals) >= 2:
                left, right = intervals[-2:]
                a, b = left["p"], right["p"]
                fit = None
                if a is None or b is None:
                    reason = "roundoff"
                elif min(a, b) <= 0 or abs(a - b) > 0.3:
                    reason = "unresolved_spatial"
                elif right["time_check"] != "passed":
                    reason = "time_" + right["time_check"]
                else:
                    reason = "resolved"
                    fit = -st.linear_regression(
                        [math.log(n) for n in (left["n"], left["next_n"], right["next_n"])],
                        [
                            math.log(e)
                            for e in (left["error"], left["next_error"], right["next_error"])
                        ],
                    ).slope
                fits.append(
                    {
                        **label,
                        "first_n": left["n"],
                        "mid_n": left["next_n"],
                        "last_n": right["next_n"],
                        "left": a,
                        "right": b,
                        "fit": fit,
                        "status": reason,
                        "time_check": right["time_check"],
                    }
                )
    return adjacent, fits


def rotation_checks(cases, histories):
    histories_by_case = defaultdict(list)
    for row in histories:
        histories_by_case[row["id"]].append(row)
    comparisons = []
    for (case, n, solver, kind, dim, c, tight), row in sorted(cases.items()):
        if case != "vortex" or kind == "planar":
            continue
        ref_kind = "planar" if kind == "geometry" and not tight and c == 10 else "geometry"
        ref = cases.get((case, n, solver, ref_kind, dim, c, tight))
        if ref is None or ref_kind == kind:
            continue
        a = histories_by_case[row["id"]]
        b = histories_by_case[ref["id"]]
        for field in ("velocity", "normal", "tangential", "pressure", "clearance"):
            delta = max(abs(float(x[field]) - float(y[field])) for x, y in zip(a, b))
            comparisons.append(
                {
                    "solver": solver,
                    "n": n,
                    "dim": dim,
                    "c": c,
                    "tight": tight,
                    "kind": kind,
                    "reference": ref_kind,
                    "metric": field,
                    "max_abs_delta": delta,
                }
            )
    return comparisons


def plot(out, cases, histories, probes):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import FormatStrFormatter, LogLocator

    colors = {
        "planar": "#b64420",
        "geometry": "#1765a6",
        "rotated": "#028175",
        "ordinary": "#b64420",
        "sampled": "#8050a0",
        "no_slip": "#1765a6",
    }
    markers = {
        "planar": "o-",
        "geometry": "s-",
        "rotated": "^--",
        "ordinary": "o-",
        "sampled": "d:",
    }

    def page(title, note):
        f, axes = plt.subplots(2, 2, figsize=(11.5, 8))
        f.subplots_adjust(left=0.095, right=0.96, top=0.81, bottom=0.15, hspace=0.4, wspace=0.31)
        f.text(0.055, 0.923, title, size=20, weight="bold")
        f.text(0.055, 0.869, note, size=11, color="#496277")
        for ax in axes.flat:
            ax.grid(axis="y", color="#dbe4eb")
            ax.set_axisbelow(True)
        return f, axes

    def select(case, kind, solver=None, dim=2, c=10):
        return sorted(
            (
                r
                for k, r in cases.items()
                if k[0] == case
                and k[3] == kind
                and k[4] == dim
                and (solver is None or k[2] == solver)
                and k[5] == c
                and not k[6]
            ),
            key=lambda r: int(r["n"]),
        )

    def series(ax, rows, kind, field, factor=100):
        x, y = zip(*[(int(r["n"]), factor * abs(float(r[field]))) for r in rows])
        ax.semilogy(x, y, markers[kind], lw=1.8, color=colors[kind], label=kind)
        ax.set_xticks(x)
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.minorticks_off()

    with PdfPages(out / "phase5.pdf", metadata={"CreationDate": None}) as pdf:
        f, axs = page(
            "The wall operators are invariant under channel rotation",
            "The analytical solution is rotated with the particle lattice. Solid: aligned. Dashed: oblique.",
        )
        for i, (solver, dim) in enumerate((("edac", 2), ("edac", 3))):
            for j, metric in enumerate(("normal", "pressure")):
                a = axs[j, i]
                for kind in ("planar", "geometry", "rotated"):
                    series(a, select("vortex", kind, solver, dim), kind, metric)
                a.set(
                    title=f"{dim}D {solver.upper()}",
                    ylabel=f"Peak {metric} error (%)",
                    xlabel="Particles per normal axis",
                )
        f.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
        pdf.savefig(f)
        plt.close(f)

        f, axs = page(
            "Acoustic phase and pressure at reflecting walls",
            "Left: three-period standing mode. Right: translating channel with harmonic acceleration.",
        )
        for i, solver in enumerate(("edac", "wcsph")):
            a, b = axs[i]
            for kind in ("ordinary", "geometry"):
                data = [
                    r
                    for r in histories
                    if (r["case"], r["solver"], r["kind"], r["n"], r["tight"])
                    == ("acoustic", solver, kind, "96", "False")
                ]
                a.plot(
                    [float(r["t"]) for r in data],
                    [float(r["phase_error"]) for r in data],
                    color=colors[kind],
                    lw=1.8,
                    label=kind,
                )
                series(b, select("oscillation", kind, solver), kind, "pressure")
            a.set(title=solver.upper(), xlabel="Time", ylabel="Standing-wave phase error (rad)")
            b.set(
                title=solver.upper(),
                xlabel="Particles per normal axis",
                ylabel="Pressure time-RMS (%)",
            )
        f.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
        pdf.savefig(f)
        plt.close(f)

        f, axs = page(
            "Curved-wall shear and radial pressure are distinct",
            "Solid-body disk and forced stress-free annulus. Sampled case fits a circle to polygon SDF samples.",
        )
        for j, case in enumerate(("disk", "couette")):
            for kind in (
                ("ordinary", "geometry", "sampled") if case == "disk" else ("ordinary", "geometry")
            ):
                data = select(case, kind)
                series(axs[0, j], data, kind, "viscous", 1)
                subset = [
                    r
                    for r in probes
                    if r["kind"] == kind
                    and r["swirl"] == str(case == "couette").lower()
                    and r["region"] == "wall"
                ]
                series(axs[1, j], subset, kind, "radial")
            axs[0, j].set(
                title=("Solid rotation" if case == "disk" else "Forced annular swirl"),
                ylabel="Wall viscous residual / (ν Uᵣₘₛ / R²)",
            )
            axs[1, j].set(
                ylabel="Initial radial pressure-force error (%)",
                xlabel="Particles per outer radius",
            )
        f.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
        pdf.savefig(f)
        plt.close(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, default=HERE / "results")
    p.add_argument("--plots", action="store_true")
    p.add_argument("--require-complete", action="store_true")
    args = p.parse_args()
    cases, histories, outcomes = load(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    adjacent, fits = rates(cases)
    probes = read(args.root / "radial_probes.csv")
    for name, rows in (
        ("runs", list(cases.values())),
        ("histories", histories),
        ("outcomes", outcomes),
        ("orders", adjacent),
        ("fits", fits),
        ("rotation", rotation_checks(cases, histories)),
        ("radial_probes", probes),
    ):
        write(args.output / f"{name}.csv", rows)
    for name in ("rhs_timing", "sdf"):
        if (args.root / f"{name}.csv").exists():
            write(args.output / f"{name}.csv", read(args.root / f"{name}.csv"))
    timing = args.root / "rhs_timing.csv"
    if timing.exists():
        data = defaultdict(list)
        for r in read(timing):
            data[r["case"], r["n"], r["kind"]].append(float(r["seconds"]))
        q = [
            {
                "case": c,
                "n": n,
                "kind": k,
                "median": st.median(v),
                "q25": st.quantiles(v, method="inclusive")[0],
                "q75": st.quantiles(v, method="inclusive")[2],
            }
            for (c, n, k), v in sorted(data.items())
        ]
        write(args.output / "performance.csv", q)
    counts = Counter(r["status"] for r in outcomes)
    print(dict(counts), "; time checks:", dict(Counter(r["time_check"] for r in adjacent)))
    if args.require_complete and counts.get("ok", 0) != len(outcomes):
        raise SystemExit("some runs are not complete")
    if args.plots:
        plot(args.output, cases, histories, probes)
