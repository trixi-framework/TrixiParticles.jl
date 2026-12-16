"""Reduce the follow-up campaigns and check them against the published vortex."""

import argparse
import csv
import math
import statistics as stats
import tomllib
from collections import defaultdict
from itertools import product
from pathlib import Path

HERE = Path(__file__).parent
BASE = HERE.parent / "study_results"
SOLVERS = ("edac", "wcsph")
GRIDS = (40, 44, 48, 56, 64, 72, 80, 84, 96, 112)
METHODS = list(product(SOLVERS, ("continuity", "summation"), ("gradient", "none")))
METHOD = ("solver", "density_mode", "gradient")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, data):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def key(row):
    return tuple(row[k] for k in METHOD), int(row["n"])


def checked(data, fields, count):
    keys = [tuple(row[k] for k in fields) for row in data]
    if len(set(keys)) != count or len(keys) != count:
        raise ValueError(f"expected {count} unique {fields}, got {len(set(keys))}/{len(keys)}")
    return data


def diagnostics(root, dest):
    def tables(name):
        return [r for s in SOLVERS for r in read(root / f"slip_{name}_{s}.csv")]

    columns = ("solver", "geometry", "gradient", "ratio", "n", "region")
    raw = checked(tables("operators"), (*columns, "seed"), 2880)
    groups = defaultdict(list)
    for r in raw:
        groups[
            tuple(r[k] for k in columns) + ("regular" if r["seed"] == "0" else "jitter",)
        ].append(r)
    summary = []
    for names, data in sorted(groups.items()):
        if names[-1] == "jitter" and {r["seed"] for r in data} != {"1234", "5678", "9012"}:
            raise ValueError(f"incomplete paired perturbations {names}")
        row = dict(zip((*columns, "layout"), names))
        for field in ("compression", "solenoidal_rms", "visc_vortex", "visc_normal", "visc_shear"):
            row[field] = stats.mean(float(r[field]) for r in data)
        for field in ("affine_max", "constant_rms"):
            row[field] = max(float(r[field]) for r in data)
        row["compression_min"] = min(float(r["compression"]) for r in data)
        row["compression_max"] = max(float(r["compression"]) for r in data)
        summary.append(row)
    write(dest / "operators.csv", summary)
    pressure = checked(
        tables("pressure"), ("solver", "n", "gradient", "wall_gradient", "depth"), 48
    )
    density = checked(read(root / "slip_density.csv"), ("n", "control"), 32)
    diffusion = checked(tables("diffusion"), columns, 192)
    original = {
        (r["solver"], r["density_mode"], r["gradient"], r["n"]): r
        for r in read(BASE / "cases.csv")
        if r["protocol"] in ("core", "frozen")
    }
    for r in pressure:
        if r["depth"] == "1" and r["gradient"] == r["wall_gradient"]:
            base = original[r["solver"], "continuity", r["gradient"], r["n"]]
            for new, old in (("native", "force_wall"), ("exact", "force_exact_both")):
                if not math.isclose(float(r[new]), float(base[old]), rel_tol=1e-10):
                    raise ValueError(f"pressure replay discrepancy: {r}")
    for r in density:
        if r["control"] == "baseline":
            base = original["wcsph", "summation", "gradient", r["n"]]
            if not math.isclose(float(r["force_wall"]), float(base["force_wall"]), rel_tol=1e-10):
                raise ValueError(f"density replay discrepancy: {r}")
    write(dest / "pressure.csv", pressure)
    write(dest / "density.csv", density)
    write(dest / "diffusion.csv", diffusion)


def moving(root, dest):
    def batches(prefix, count):
        data = [r for f in sorted(root.glob(f"slip_{prefix}_*.csv")) for r in read(f)]
        return checked(data, ("solver", "variant", "n"), count)

    primary = batches("trajectory", 90)
    refined = batches("tight", 60)
    write(dest / "moving.csv", primary + refined)
    original = {key(r): r for r in read(BASE / "accuracy.csv")}
    for r in primary:
        if r["variant"] in ("both", "neither"):
            old = original[(r["solver"], "continuity", r["fluid"]), int(r["n"])]
            for a, b in (("normal", "max_normal"), ("pressure", "max_wall_pressure")):
                if not math.isclose(float(r[a]), float(old[b]), rel_tol=1e-9):
                    raise ValueError(f"moving baseline discrepancy {r}")
    rates = []
    for s, variant in sorted({(r["solver"], r["variant"]) for r in primary}):
        series = [
            {int(r["n"]): r for r in rows if (r["solver"], r["variant"]) == (s, variant)}
            for rows in (primary, refined)
        ]
        base, tight = series
        for metric in ("velocity", "pressure_rms", "normal", "pressure", "normal_strip"):
            e = [float(base[n][metric]) for n in (32, 64, 128)]
            p, q = math.log2(e[0] / e[1]), math.log2(e[1] / e[2])
            passed = all(
                int(tight[n]["steps"]) > int(base[n]["steps"])
                and abs(float(tight[n][metric]) - v) < min(0.05 * v, 0.1 * abs(e[1] - e[2]))
                for n, v in zip((64, 128), e[1:])
            )
            rates.append(
                {
                    "solver": s,
                    "variant": variant,
                    "metric": metric,
                    "e32": e[0],
                    "e64": e[1],
                    "e128": e[2],
                    "p32_64": p,
                    "p64_128": q,
                    "spatial_check": min(p, q) > 0 and abs(p - q) <= 0.3,
                    "time_check": "passed" if passed else "unresolved",
                }
            )
    write(dest / "rates.csv", rates)


def cost(root, dest):
    # Never pool timing blocks across runs. Replace the old 64² anchor with the
    # new measurement, retaining only the original 16², 32² and 128² endpoints.
    anchor = {key(r): r for r in read(BASE / "performance.csv")}
    timing = root / "slip_grid_times"
    env = tomllib.loads((timing / "environment.toml").read_text())
    points = {
        (m, n): {k: float(row[k]) for k in ("wall_force", "peak_normal", "peak_wall_pressure")}
        for (m, n), row in anchor.items()
        if n == 64
    }
    dense = {}
    for pattern in ("slip_mid_*", "slip_near_*", "slip_sampling_*"):
        for batch in sorted(root.glob(pattern)):
            if tomllib.loads((batch / "environment.toml").read_text()) != env:
                raise ValueError(f"environment mismatch: {batch}")
            for job in read(batch / "planned.csv"):
                folder = batch / job["path"]
                if read(folder / "outcome.csv")[0]["status"] != "ok":
                    raise ValueError(f"failed accuracy case: {folder}")
                metrics = {
                    (r["region"], r["metric"], r["statistic"]): float(r["value"])
                    for r in read(folder / "metrics.csv")
                }
                normal = metrics["wall", "normal", "peak"]
                if job["protocol"] == "dense":
                    dense[key(job)] = normal
                else:
                    points[key(job)] = {
                        "wall_force": metrics["wall", "force_native", "relative_l2"],
                        "peak_normal": normal,
                        "peak_wall_pressure": metrics["wall", "pressure", "peak"],
                    }
    if set(points) != set(product(METHODS, GRIDS)) or len(dense) != 24:
        raise ValueError("incomplete extra grids or sampling controls")
    blocks = defaultdict(list)
    samples = []
    for job in read(timing / "planned.csv"):
        folder = timing / job["path"]
        sol = read(folder / "solve.csv")[0]
        if read(folder / "outcome.csv")[0]["status"] != "ok" or sol["allowed_cpus"] != "1":
            raise ValueError(f"unsuccessful or unpinned solve: {folder}")
        (normal,) = [
            float(r["value"])
            for r in read(folder / "metrics.csv")
            if (r["region"], r["metric"], r["statistic"]) == ("wall", "normal", "peak")
        ]
        if not math.isclose(normal, points[key(job)]["peak_normal"], rel_tol=1e-10):
            raise ValueError(f"accuracy mismatch: {folder}")
        blocks[key(job)].append(float(sol["solve_seconds"]))
        samples.append(
            {k: job[k] for k in (*METHOD, "n", "rep")}
            | {
                k: sol[k]
                for k in (
                    "setup_seconds",
                    "solve_seconds",
                    "naccept",
                    "nreject",
                    "nf",
                    "bytes",
                    "gc_seconds",
                )
            }
        )
    write(dest / "timings.csv", checked(samples, (*METHOD, "n", "rep"), 400))
    rows = []
    for m in METHODS:
        for n in sorted((*GRIDS, 16, 32, 128)):
            if n in GRIDS:
                times = blocks[m, n]
                if len(times) != 5:
                    raise ValueError("missing timing block")
                lo, med, hi = stats.quantiles(times, n=4, method="inclusive")
                e = points[m, n]
            else:
                old = anchor[m, n]
                lo, med, hi = (float(old[k]) for k in ("q25", "seconds", "q75"))
                e = {k: float(old[k]) for k in ("wall_force", "peak_normal", "peak_wall_pressure")}
            rows.append(
                dict(zip(METHOD, m))
                | {
                    "n": n,
                    "seconds": med,
                    "q25": lo,
                    "q75": hi,
                    "new_timings": n in GRIDS,
                    **e,
                    "dense_normal": dense.get((m, n)),
                }
            )
    write(dest / "performance.csv", rows)
    targets = []
    for limit, pressure in ((0.015, None), (0.02, None), (0.023, None), (0.02, 0.2)):
        for m in METHODS:
            choices = [
                r
                for r in rows
                if key(r)[0] == m
                and r["wall_force"] <= 0.05
                and r["peak_normal"] <= limit
                and (pressure is None or r["peak_wall_pressure"] <= pressure)
            ]
            best = min(choices, key=lambda r: r["seconds"], default={})
            targets.append(
                dict(zip(METHOD, m))
                | {
                    "normal_limit": limit,
                    "pressure_limit": pressure,
                    "status": "met" if best else "unmet",
                    **{
                        k: best.get(k)
                        for k in ("n", "seconds", "wall_force", "peak_normal", "peak_wall_pressure")
                    },
                }
            )
    write(dest / "targets.csv", targets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument(
        "--phases",
        nargs="+",
        choices=("diagnostics", "moving", "cost"),
        default=("diagnostics", "moving", "cost"),
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for phase in args.phases:
        {"diagnostics": diagnostics, "moving": moving, "cost": cost}[phase](args.root, args.output)
