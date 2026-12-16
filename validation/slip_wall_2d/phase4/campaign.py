"""Schedule the Phase 4 cases in isolated Julia processes."""

import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOLVERS = ("edac", "wcsph")
GEOMETRIES = ("wall", "periodic")
MACH = ("fixed", "matched", "standard")
PATHS = (*MACH, "matched_shift")
GROUPS = ("core", "fine", "controls", "fixed_shift", "full_fine")


def schedule(group):
    jobs = set()

    def add(ns, variants, t, solvers=SOLVERS, geometries=GEOMETRIES, seeds=(0,), tight=(False,)):
        jobs.update(product(ns, solvers, geometries, variants, (t,), seeds, tight))

    if group == "core":
        # All three Mach paths have identical settings on the initial grid.
        add((32,), ("fixed",), 0.1)
        add((64, 128), MACH, 0.1, tight=(False, True))
    elif group in ("fine", "full_fine"):
        # A common short-time horizon keeps the four-grid factorial affordable.
        # The full_fine schedule instead extends the 0.1 core data to N=256.
        t = 0.01 if group == "fine" else 0.1
        if group == "fine":
            add((32,), ("fixed",), t)
            add((64,), MACH, t)
        add((128, 256) if group == "fine" else (256,), MACH, t, tight=(False, True))
    elif group == "fixed_shift":
        add((64, 128), ("matched_shift",), 0.1, tight=(False, True))
        add((64,), ("matched_shift",), 0.01)
        add((128, 256), ("matched_shift",), 0.01, tight=(False, True))
    elif group == "controls":
        add(
            (32, 64, 128),
            ("growing", "reduced", "no_diffusion", "no_shift", "exact_viscosity"),
            0.1,
        )
        add((32, 64, 128), ("antuono",), 0.1, solvers=("wcsph",))
        add((32, 64, 128), ("phase1", "taper"), 0.1, geometries=("wall",))
        add((64, 128), ("growing_matched",), 0.1)
        add(
            (64, 128),
            ("fixed", "matched", "growing"),
            0.1,
            geometries=("wall",),
            seeds=(1234, 5678, 9012),
        )
        add((64,), ("taper",), 0.1, geometries=("wall",), seeds=(1234, 5678, 9012))
    else:
        raise ValueError(f"unknown group: {group}")
    return sorted(jobs, reverse=True)


def case_id(job):
    n, solver, geom, variant, t, seed, tight = job
    return f"N{n}_{solver}_{geom}_{variant}_T{t:g}_s{seed}_{'tight' if tight else 'normal'}"


def execute(out, group, project, threads, jobs):
    out.mkdir(parents=True, exist_ok=True)
    cases = schedule(group)
    ledger = out / f"{group}_planned.csv"
    if ledger.exists():
        raise ValueError(f"use a fresh directory or a different campaign group: {ledger}")
    with ledger.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("case", "n", "solver", "geometry", "variant", "end_time", "seed", "tight"))
        w.writerows((case_id(job), *job) for job in cases)

    def run(job):
        path = out / case_id(job)
        command = [
            "julia",
            "--startup-file=no",
            f"--project={project}",
            f"--threads={threads}",
            str(HERE / "run.jl"),
            str(path),
            *map(str, job[:-1]),
            str(job[-1]).lower(),
        ]
        with (out / f"{path.name}.log").open("x") as log:
            rc = subprocess.run(
                command,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode
        print(f"{path.name}: {'ok' if rc == 0 else f'failed ({rc})'}", flush=True)
        return rc

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return any(list(pool.map(run, cases)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("group", choices=GROUPS)
    p.add_argument("--project", default=os.environ.get("JULIA_PROJECT", "@."))
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if min(args.threads, args.jobs) < 1:
        p.error("threads and jobs must be positive")
    sys.exit(execute(args.output, args.group, args.project, args.threads, args.jobs))
