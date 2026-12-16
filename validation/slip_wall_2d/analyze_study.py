"""Offline analysis of run_study.jl batches. Python 3.11+; only plots need matplotlib."""

import argparse
import csv
import math
import statistics as st
import tomllib
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import pairwise
from pathlib import Path


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def optional_row(path):
    if path.exists():
        with path.open(newline="") as f:
            return next(csv.DictReader(f), {})
    return {}


def write(path, records):
    with path.open("w", newline="") as f:
        if records:
            writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


FORCE = ("frozen", "wall", "force_native", "relative_l2")
NORMAL = ("moving", "wall", "normal", "peak")
PRESSURE = ("moving", "wall", "pressure", "peak")
REFERENCE = {
    "wall_force_error": FORCE,
    "interior_force_error": ("frozen", "interior", "force_native", "relative_l2"),
    "max_tangential": ("moving", "wall", "tangential", "peak"),
    "max_normal": NORMAL,
    "max_interior_velocity": ("moving", "interior", "velocity", "peak"),
    "max_wall_pressure": PRESSURE,
    "max_interior_pressure": ("moving", "interior", "pressure", "peak"),
}
METHOD = ("solver", "density_mode", "gradient", "seed")
METRIC = ("stage", "region", "metric", "statistic")


def load(batches):
    series, outcomes, env = defaultdict(dict), [], None
    protocols = {}
    for batch in sorted(batches):
        with (batch / "environment.toml").open("rb") as f:
            actual = tomllib.load(f)
        if env is not None and actual != env:
            raise ValueError(f"different driver, solver or execution environment: {batch}")
        env = actual
        for job in rows(batch / "planned.csv"):
            p, n, rep = job["protocol"], int(job["n"]), int(job["rep"])
            method = tuple(job[k] for k in METHOD)
            key = p, method, rep
            controls = (
                job.get("wall_depth", "1"),
                job.get("reflect_viscosity", "false"),
                job.get("dynamic_mass", "false"),
            ) + tuple(
                job[k]
                for k in (
                    "t_end",
                    "n_intervals",
                    "geometry",
                    "nu",
                    "c",
                    "alpha",
                    "delta",
                    "dt_factor",
                    "tol_factor",
                    "shepard",
                )
            )
            wall_gradient = job.get("wall_gradient", method[2])
            support = float(job["h_over_dx"]) / ((n / 32) ** 0.25 if p == "quadrature" else 1)
            if (
                controls != protocols.setdefault(p, controls)
                or not math.isclose(support, protocols.setdefault((p, "support"), support))
                or wall_gradient != protocols.setdefault((p, method), wall_gradient)
                or n in series[key]
            ):
                raise ValueError(f"mixed protocols or duplicate case: {batch}/{job['path']}")
            folder = batch / job["path"]
            outcome, solve = (
                optional_row(folder / "outcome.csv"),
                optional_row(folder / "solve.csv"),
            )
            status = outcome.get("status", "missing")
            metrics = (
                {
                    tuple(r[k] for k in METRIC): float(r["value"])
                    for r in rows(folder / "metrics.csv")
                }
                if status == "ok"
                else {}
            )
            if not all(map(math.isfinite, metrics.values())):
                raise ValueError(f"nonfinite successful metric: {folder}")
            clear = outcome.get("clearance_dx")
            if (
                status == "ok"
                and solve
                and (
                    solve["retcode"] != "Success"
                    or not math.isclose(float(solve["last_time"]), float(job["t_end"]))
                    or not clear
                    or not float(clear) >= 0
                )
            ):
                raise ValueError(f"successful outcome contradicts the saved solve: {folder}")
            case = {
                "job": job,
                "folder": folder,
                "status": status,
                "solve": solve,
                "metrics": metrics,
                "clearance": float(clear) if clear else None,
            }
            series[key][n] = case
            h, c, nu = (float(job[k]) for k in ("h", "c", "nu"))
            outcomes.append(
                dict(
                    **job,
                    batch=batch,
                    status=status,
                    edac_diffusivity=float(job["alpha"]) * h * c / 8
                    if job["solver"] == "edac"
                    else None,
                    density_diffusivity=float(job["delta"]) * h * c
                    if method[:2] == ("wcsph", "continuity")
                    else None,
                    dtmax=float(job["dt_factor"]) * min(h / (4 * (c + 1)), h * h / (8 * nu)),
                    retcode=solve.get("retcode"),
                    last_time=solve.get("last_time"),
                    message=outcome.get("message"),
                )
            )
    return series, outcomes


def compatible(a, b, timestep=True):
    keys = ["geometry", "nu", "c", "h", "alpha", "delta", "shepard", "n_intervals", "t_end"]
    if timestep:
        keys += ["dt_factor", "tol_factor"]
    for k in ("wall_gradient", "wall_depth", "reflect_viscosity", "dynamic_mass"):
        if a["job"].get(k) != b["job"].get(k):
            raise ValueError(f"different wall settings: {a['folder']} vs {b['folder']}")
    if any(a["job"][k] != b["job"][k] for k in keys):
        raise ValueError(f"incompatible paired cases: {a['folder']} vs {b['folder']}")


def slope(a, b, ratio):
    return math.log(a / b) / math.log(ratio) if min(a, b) > 1e-12 else None


def time_check(base, tight, levels, metric):
    if any(n not in tight or metric not in tight[n]["metrics"] for n in levels):
        return "time_unchecked"
    change = abs(base[levels[0]]["metrics"][metric] - base[levels[1]]["metrics"][metric])
    for n in levels:
        a, b = base[n], tight[n]
        compatible(a, b, timestep=False)
        e = a["metrics"][metric]
        if int(b["solve"]["naccept"]) <= int(a["solve"]["naccept"]) or abs(
            e - b["metrics"][metric]
        ) >= min(0.05 * e, 0.1 * change):
            return "time_unresolved"
    return "passed"


def fit_window(levels, pair, grids, tight, m, key):
    i, j, k = levels
    left, right = pair[i, j], pair[j, k]
    fit = fit_h = None
    gate = "not_applicable"
    status = "missing_or_roundoff"
    if left is not None and right is not None:
        x = [-math.log(n) for n in levels]
        y = [math.log(grids[n]["metrics"][m]) for n in levels]
        fit = st.covariance(x, y) / st.variance(x)
        hs = [math.log(float(grids[n]["job"]["h"])) for n in levels]
        fit_h = st.covariance(hs, y) / st.variance(hs)
        if m[0] == "moving":
            gate = (
                time_check(grids, tight, [j, k], m)
                if key["protocol"] == "core"
                else "time_unchecked"
            )
        if min(left, right) <= 0 or abs(left - right) > 0.3:
            status = "unresolved_spatial"
        else:
            status = gate if gate.startswith("time_") else "resolved"
    return dict(
        **key,
        first_n=i,
        middle_n=j,
        last_n=k,
        left=left,
        right=right,
        fit_dx=fit,
        fit_h=fit_h,
        time_check=gate,
        status=status,
    )


def convergence(series):
    orders, fits, seeds = [], [], defaultdict(list)
    curves = dict(series)
    # Extend only frozen observables with the optional fixed-neighbor fine grid.
    # Never treat a pressure-only probe as an additional coupled trajectory.
    for (p, method, rep), fine in series.items():
        if p == "frozen" and ("core", method, 0) in series:
            core = series["core", method, 0]
            sample = next(iter(core.values()))["job"]
            for case in fine.values():
                if any(
                    case["job"][k] != sample[k]
                    for k in ("geometry", "nu", "c", "h_over_dx", "shepard", "alpha", "delta")
                ):
                    raise ValueError("different configurations on the extended frozen curve")
                for setting in ("wall_gradient", "wall_depth", "reflect_viscosity", "dynamic_mass"):
                    if sample.get(setting) != case["job"].get(setting):
                        raise ValueError(f"different {setting} on the extended frozen curve")
            curves["core_frozen", method, rep] = {**core, **fine}
    for (p, method, rep), grids in sorted(curves.items()):
        if rep or p == "profile":
            continue
        ns = sorted(grids)  # includes planned grids that failed or have not completed
        metrics = set().union(*(c["metrics"] for c in grids.values()))
        for m in sorted(metrics):
            if m[0] == "descriptive" or (p == "core_frozen" and m[0] != "frozen"):
                continue
            key = dict(protocol=p, **dict(zip(METHOD, method)), **dict(zip(METRIC, m)))
            last_pair = {}
            for n, k in pairwise(ns):
                a, b = grids[n]["metrics"].get(m), grids[k]["metrics"].get(m)
                dx = ph = None
                status = "missing_or_failed"
                if a is not None and b is not None:
                    dx = slope(a, b, k / n)
                    ph = slope(a, b, float(grids[n]["job"]["h"]) / float(grids[k]["job"]["h"]))
                    status = "measured" if dx is not None else "roundoff"
                last_pair[n, k] = dx
                orders.append(
                    dict(
                        **key, n=n, next_n=k, error=a, next_error=b, p_dx=dx, p_h=ph, status=status
                    )
                )
                if p in ("jitter", "jitter_flow") and dx is not None:
                    seeds[p, method[:3], m, n, k].append(dx)
            if len(ns) >= 3:
                windows = {tuple(ns[-3:])}
                # Preserve the preregistered primary fit when a subset extends to 256².
                if p == "core" and (32, 64) in last_pair and (64, 128) in last_pair:
                    windows.add((32, 64, 128))
                for levels in sorted(windows):
                    fits.append(
                        fit_window(
                            levels, last_pair, grids, series.get(("tight", method, 0), {}), m, key
                        )
                    )
    spread = [
        dict(
            protocol=p,
            **dict(zip(METHOD[:3], method)),
            **dict(zip(METRIC, m)),
            n=n,
            next_n=k,
            seeds=len(values),
            minimum=min(values),
            maximum=max(values),
        )
        for (p, method, m, n, k), values in sorted(seeds.items())
    ]
    return orders, fits, spread


def core_table(series):
    return [
        dict(
            n=n,
            **dict(zip(METHOD, method)),
            **{name: case["metrics"][m] for name, m in REFERENCE.items()},
            min_clearance_dx=case["clearance"],
        )
        for (p, method, _), cells in sorted(series.items())
        if p == "core"
        for n, case in sorted(cells.items())
        if case["status"] == "ok"
    ]


def reference_check(series, core):
    actual = {(r["n"], r["solver"], r["density_mode"], r["gradient"]): r for r in core}
    checks = []
    for r in rows(Path(__file__).with_name("validation_reference.csv")):
        n = int(r["n"])
        method = tuple(r[k] for k in METHOD[:3])
        measured = actual.get((n, *method))
        case = series.get(("core", (*method, "0"), 0), {}).get(n)
        for field in [*REFERENCE, "min_clearance_dx"]:
            ref = Decimal(r[field])
            tol = float(Decimal(5).scaleb(ref.as_tuple().exponent - 1)) + 1e-14
            value = measured[field] if measured else None
            status = "missing"
            if value is not None:
                if float(case["job"]["t_end"]) != 0.1 or int(case["job"]["n_intervals"]) != 10:
                    status = "different_horizon_or_sampling"
                else:
                    status = "matched" if abs(value - float(ref)) <= tol else "mismatch"
            checks.append(
                dict(
                    n=n,
                    **dict(zip(METHOD[:3], method)),
                    metric=field,
                    reference=ref,
                    value=value,
                    tolerance=tol,
                    status=status,
                )
            )
    return checks


def performance(series):
    samples, perf, ratios, targets = [], [], [], []
    blocks = defaultdict(dict)
    for (p, method, rep), group in series.items():
        if p == "benchmark":
            for n, case in group.items():
                blocks[method, n][rep] = case
                samples.append(dict(**case["job"], status=case["status"], **case["solve"]))
    # All rows in the raw table must share columns, including an early setup failure.
    cols = list(dict.fromkeys(k for r in samples for k in r))
    samples = [{c: r.get(c) for c in cols} for r in samples]
    for (method, n), block in sorted(blocks.items()):
        ok = [c for c in block.values() if c["status"] == "ok"]
        times = [float(c["solve"]["solve_seconds"]) for c in ok]
        med = st.median(times) if times else None
        q = st.quantiles(times, n=4, method="inclusive") if len(times) > 1 else [med] * 3
        core = series.get(("core", method, 0), {}).get(n)
        if core:
            for c in ok:
                compatible(core, c)
        values = core["metrics"] if core else {}
        T = float(next(iter(block.values()))["job"]["t_end"])
        perf.append(
            dict(
                **dict(zip(METHOD, method)),
                n=n,
                samples=len(ok),
                planned=len(block),
                seconds=med,
                q25=q[0],
                q75=q[2],
                seconds_per_simulated_unit=med / T if med else None,
                wall_force=values.get(FORCE),
                peak_normal=values.get(NORMAL),
                peak_wall_pressure=values.get(PRESSURE),
                worst_timed_normal=max((c["metrics"][NORMAL] for c in ok), default=None),
            )
        )
        other = blocks.get(((*method[:2], "none", method[3]), n), {})
        if method[2] == "gradient" and other:
            pairs = [
                (c, other[r])
                for r, c in block.items()
                if r in other and c["status"] == other[r]["status"] == "ok"
            ]
            if pairs:
                time_ratios = [
                    float(a["solve"]["solve_seconds"]) / float(b["solve"]["solve_seconds"])
                    for a, b in pairs
                ]
                off = (
                    series.get(("core", (*method[:2], "none", method[3]), 0), {})
                    .get(n, {})
                    .get("metrics", {})
                )
                ratios.append(
                    {
                        "solver": method[0],
                        "density_mode": method[1],
                        "n": n,
                        "paired_blocks": len(pairs),
                        "time_on_off": st.median(time_ratios),
                        "force_on_off": values[FORCE] / off[FORCE]
                        if off.get(FORCE) and values
                        else None,
                        "normal_on_off": values[NORMAL] / off[NORMAL]
                        if off.get(NORMAL) and values
                        else None,
                    }
                )
    methods = sorted({m for p, m, _ in series if p in ("core", "benchmark")})
    for method in methods:
        id_ = dict(zip(METHOD, method))
        timed = [
            r
            for r in perf
            if all(r[k] == v for k, v in id_.items())
            and r["wall_force"] is not None
            and r["samples"] == r["planned"]
        ]
        eligible = [
            r
            for r in timed
            if r["wall_force"] <= 0.05
            and r["peak_normal"] <= 0.02
            and r["worst_timed_normal"] <= 0.02
            and series["core", method, 0][r["n"]]["clearance"] >= 0
        ]
        best = min(eligible, key=lambda r: r["seconds"]) if eligible else {}
        targets.append(
            dict(
                **id_,
                status="met" if best else ("unmet_on_timed_grids" if timed else "untimed"),
                **{
                    k: best.get(k)
                    for k in (
                        "n",
                        "seconds",
                        "samples",
                        "wall_force",
                        "peak_normal",
                        "peak_wall_pressure",
                    )
                },
            )
        )
    return samples, perf, ratios, targets


def control_tables(series):
    comparisons, drag, profiles = [], [], []
    for (p, method, _), cells in sorted(series.items()):
        for n, case in sorted(cells.items()):
            if case["status"] != "ok":
                continue
            key = dict(protocol=p, **dict(zip(METHOD, method)), n=n)
            values = case["metrics"]
            if p == "profile":
                profiles.append(
                    dict(
                        **key,
                        **optional_row(case["folder"] / "rhs_profile.csv"),
                        fluid_count=case["solve"]["fluid_count"],
                        dummy_count=case["solve"]["dummy_count"],
                        breakdown=case["folder"] / "rhs_profile.txt",
                    )
                )
            elif p == "stokes":
                drag.append(
                    dict(
                        **key,
                        drag_ratio=values["descriptive", "whole", "drag_ratio", "value"],
                        free_slip_ratio=values["descriptive", "whole", "zero_drag_ratio", "value"],
                        peak_wall_velocity=values["moving", "wall", "velocity", "peak"],
                    )
                )
            elif p not in ("core", "benchmark", "frozen"):
                base = series.get(("core", (*method[:3], "0"), 0), {}).get(n)
                if base and base["status"] == "ok":
                    for m in sorted(set(values).intersection(base["metrics"])):
                        if m[0] == "moving" and case["job"]["t_end"] != base["job"]["t_end"]:
                            continue
                        if (
                            m[0] == "moving"
                            and p != "dense"
                            and case["job"]["n_intervals"] != base["job"]["n_intervals"]
                        ):
                            continue
                        a, b = base["metrics"][m], values[m]
                        comparisons.append(
                            dict(
                                **key,
                                **dict(zip(METRIC, m)),
                                core=a,
                                control=b,
                                difference=b - a,
                                ratio=b / a if abs(a) > 1e-12 else None,
                            )
                        )
    return comparisons, drag, profiles


def report(path, outcomes, checks, core, targets):
    coverage = defaultdict(Counter)
    for r in outcomes:
        coverage[r["protocol"]][r["status"]] += 1
    lines = [
        "# Slip-wall study results",
        "",
        "| Protocol | Completed | Failed | Missing |",
        "| --- | ---: | ---: | ---: |",
    ]
    for p, counts in sorted(coverage.items()):
        lines.append(f"| {p} | {counts['ok']} | {counts['failed']} | {counts['missing']} |")
    lines += [
        "",
        f"Reference reproduction: {sum(r['status'] == 'matched' for r in checks)}/{len(checks)} fields at printed precision.",
        "",
        "## Finest completed primary grid per method",
        "",
        "| Solver / density / gradient | N | Wall force | Interior force | Peak normal velocity | Peak wall pressure |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in sorted({tuple(r[k] for k in METHOD) for r in core}):
        r = max((r for r in core if tuple(r[k] for k in METHOD) == method), key=lambda r: r["n"])
        lines.append(
            f"| {' / '.join(method[:3])} | {r['n']} | {r['wall_force_error']:.3%} | {r['interior_force_error']:.3%} | {r['max_normal']:.3%} | {r['max_wall_pressure']:.3%} |"
        )
    lines += [
        "",
        "## Cheapest measured grid at ≤5% wall-force and ≤2% peak normal-velocity error",
        "",
        "| Solver / density / gradient | Status | N | Median solve (s) | Repetitions |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for r in targets:
        name = " / ".join(r[k] for k in METHOD[:3])
        t = r["seconds"]
        lines.append(
            f"| {name} | {r['status']} | {r['n'] or '—'} | {format(t, '.3g') if t is not None else '—'} | {r['samples'] or '—'} |"
        )
    lines += [
        "",
        "See `orders.csv` for every adjacent interval, `fits.csv` for the time and spatial checks, and `outcomes.csv` for incomplete cases.",
    ]
    path.write_text("\n".join(lines) + "\n")


def plots(out, core, perf, series):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for method in sorted({tuple(r[k] for k in METHOD) for r in core}):

        def group(table, key):
            return sorted(
                (r for r in table if tuple(r[k] for k in METHOD) == key), key=lambda r: r["n"]
            )

        data, timed = (
            group(core, method),
            [
                r
                for r in group(perf, method)
                if r["seconds"] and r["samples"] == r["planned"] and r["wall_force"] is not None
            ],
        )
        for axis, field in zip(ax[0], ("wall_force_error", "max_normal")):
            axis.loglog(
                [1 / r["n"] for r in data],
                [r[field] for r in data],
                ".-",
                label=" / ".join(method[:3]),
            )
        for axis, field in zip(ax[1], ("wall_force", "peak_normal")):
            if timed:
                axis.loglog([r["seconds"] for r in timed], [r[field] for r in timed], ".-")
    for axis, field in zip(ax[0], ("wall_force_error", "max_normal")):
        axis.set(xlabel="Particle spacing", ylabel=field)
        if len(core) > 1:
            x = sorted({1 / r["n"] for r in core})
            y = max(r[field] for r in core)
            for p in (1, 2):
                axis.loglog(
                    x, [y * (v / x[-1]) ** p for v in x], ":", color="gray", label=f"order {p}"
                )
    for axis, field in zip(ax[1], ("Initial wall-force error", "Peak normal-velocity error")):
        axis.set(xlabel="Median moving solve (s)", ylabel=field)
    if core:
        ax[0, 0].legend(fontsize="x-small")
    fig.savefig(out / "convergence_and_cost.png")
    plt.close(fig)
    group = series.get(("core", ("wcsph", "summation", "gradient", "0"), 0), {})
    ns = [n for n, c in group.items() if c["status"] == "ok"]
    if ns:
        n = max(ns)
        table = rows(group[n]["folder"] / "layers.csv")
        fig, ax = plt.subplots()
        for mode in ("native", "exact_fluid", "exact_dummy", "exact_both"):
            layer = [
                r
                for r in table
                if r["system"] == "fluid" and r["replay"] == mode and int(r["layer"]) <= 5
            ]
            ax.plot(
                [float(r["distance"]) * n for r in layer],
                [float(r["force_rms"]) for r in layer],
                "o-",
                label=mode,
            )
        ax.set(
            xlabel="Distance to wall / Δx",
            ylabel="Absolute RMS acceleration error",
            title=f"WCSPH summation, gradient on, N={n}",
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "pressure_replay.png")
        plt.close(fig)


def publish_tables(dest, series, core, samples, perf, targets, checks):
    """Small, machine-readable companion to the paper-style summary; keep raw repetitions."""
    primary = [r for r in perf if r["n"] in (16, 32, 64, 128)]
    if (
        len(primary) != 32
        or any(r["samples"] != 5 or r["planned"] != 5 or r["wall_force"] is None for r in primary)
        or any(r["status"] != "matched" for r in checks)
    ):
        raise ValueError("publication requires reference reproduction and all 160 primary timings")
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "accuracy.csv", core)
    # One row per accuracy/diagnostic cell. Empty fields denote probes that this
    # protocol did not perform; a failed outcome stays in the ledger.
    fields_of_interest = {
        "force_wall": FORCE,
        **{
            f"force_{mode}": ("frozen", "wall", f"force_{mode}", "relative_l2")
            for mode in ("exact_fluid", "exact_dummy", "exact_both")
        },
        "force_fixed_strip": ("frozen", "strip", "force_native", "relative_l2"),
        "affine_wall_max": ("frozen", "wall", "affine", "maximum"),
        "gradient_wall": ("frozen", "wall", "pressure_gradient", "relative_l2"),
        "peak_normal": NORMAL,
        "peak_wall_pressure": PRESSURE,
        "drag_ratio": ("descriptive", "whole", "drag_ratio", "value"),
        "zero_drag_ratio": ("descriptive", "whole", "zero_drag_ratio", "value"),
    }
    cases = []
    for (p, method, _), cells in sorted(series.items()):
        if p == "benchmark":
            continue
        for n, case in sorted(cells.items()):
            cases.append(
                dict(
                    protocol=p,
                    **dict(zip(METHOD, method)),
                    n=n,
                    **{
                        k: case["job"][k]
                        for k in ("h", "nu", "c", "alpha", "delta", "t_end", "n_intervals")
                    },
                    status=case["status"],
                    retcode=case["solve"].get("retcode"),
                    last_time=case["solve"].get("last_time"),
                    clearance_dx=case["clearance"],
                    **{k: case["metrics"].get(m) for k, m in fields_of_interest.items()},
                )
            )
    write(dest / "cases.csv", cases)
    fields = (
        *METHOD[:3],
        "n",
        "rep",
        "setup_seconds",
        "solve_seconds",
        "gc_seconds",
        "bytes",
        "solve_peak_rss_bytes",
        "allowed_cpus",
        "naccept",
        "nreject",
        "nf",
        "nf2",
    )
    write(dest / "timings.csv", [{k: r.get(k) for k in fields} for r in samples])
    write(dest / "performance.csv", perf)
    write(dest / "cost_at_target.csv", targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument(
        "--publish-tables",
        type=Path,
        metavar="DIR",
        help="also export compact reference tables after the full primary matrix passes",
    )
    parser.add_argument(
        "--require-reference", action="store_true", help="require all 24 cases at CSV precision"
    )
    args = parser.parse_args()
    series, outcomes = load(args.batches)
    core = core_table(series)
    checks = reference_check(series, core)
    orders, fits, spread = convergence(series)
    samples, perf, ratios, targets = performance(series)
    comparisons, drag, profiles = control_tables(series)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for name, records in (
        ("outcomes", outcomes),
        ("core_summary", core),
        ("reference_check", checks),
        ("orders", orders),
        ("fits", fits),
        ("seed_spread", spread),
        ("timings", samples),
        ("performance", perf),
        ("gradient_ratios", ratios),
        ("cost_at_target", targets),
        ("control_comparisons", comparisons),
        ("stokes_drag", drag),
        ("rhs_profiles", profiles),
    ):
        write(out / (name + ".csv"), records)
    report(out / "REPORT.md", outcomes, checks, core, targets)
    if args.plots:
        plots(out, core, perf, series)
    matched = sum(r["status"] == "matched" for r in checks)
    print(
        f"{sum(r['status'] == 'ok' for r in outcomes)}/{len(outcomes)} completed; "
        f"{matched}/{len(checks)} reference fields matched; {len(samples)} benchmark records. Output: {out}"
    )
    if args.require_reference and matched != len(checks):
        raise SystemExit("reference reproduction incomplete or outside printed precision")
    if args.publish_tables:
        publish_tables(args.publish_tables, series, core, samples, perf, targets, checks)


if __name__ == "__main__":
    main()
