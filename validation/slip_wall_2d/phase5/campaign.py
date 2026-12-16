"""Run the Phase 5 geometry checks in isolated Julia processes."""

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
KINDS = ("planar", "geometry", "rotated")
GROUPS = ("rotation", "vortex3d", "waves", "curved", "geometry_controls")


def schedule(group):
    jobs = set()

    def add(case, ns, solvers, kinds, dim, c=(10.0,), tight=(False,)):
        jobs.update(product((case,), ns, solvers, kinds, (dim,), c, tight))

    if group == "rotation":
        add("vortex", (32, 48, 64), SOLVERS, KINDS, 2)
        add("vortex", (48,), SOLVERS, ("geometry", "rotated"), 2, c=(15.0,))
        add("vortex", (64,), SOLVERS, ("geometry", "rotated"), 2, c=(20.0,))
        add("vortex", (48, 64), SOLVERS, ("geometry", "rotated"), 2, tight=(True,))
        add("vortex", (48,), SOLVERS, ("geometry", "rotated"), 2, c=(15.0,), tight=(True,))
        add("vortex", (64,), SOLVERS, ("geometry", "rotated"), 2, c=(20.0,), tight=(True,))
    elif group == "vortex3d":
        add("vortex", (12, 16, 24), ("edac",), KINDS, 3)
        add("vortex", (16, 24), ("edac",), ("geometry", "rotated"), 3, tight=(True,))
    elif group == "waves":
        add("acoustic", (32, 64, 96), SOLVERS, ("ordinary", "geometry"), 2)
        add("acoustic", (64, 96), SOLVERS, ("geometry",), 2, tight=(True,))
        add("acoustic", (32,), SOLVERS, ("planar",), 2)
        add("oscillation", (32, 64, 96), SOLVERS, ("ordinary", "geometry"), 2)
        add("oscillation", (64, 96), SOLVERS, ("geometry",), 2, tight=(True,))
    elif group == "curved":
        add("disk", (16, 24, 32), ("edac",), ("ordinary", "geometry"), 2)
        add("disk", (24, 32), ("edac",), ("geometry",), 2, tight=(True,))
        add("couette", (24, 32, 48), ("edac",), ("ordinary", "geometry"), 2)
        add("couette", (32, 48), ("edac",), ("geometry",), 2, tight=(True,))
    elif group == "geometry_controls":
        add("disk", (16, 24, 32), ("edac",), ("sampled",), 2)
        add("couette_noslip", (24, 32, 48), ("edac",), ("no_slip",), 2)
        add("couette_noslip", (32, 48), ("edac",), ("no_slip",), 2, tight=(True,))
    else:
        raise ValueError(f"unknown group: {group}")
    return sorted(jobs, key=lambda x: (x[1], x[0], x[3], x[6]), reverse=True)


def case_id(job):
    case, n, solver, kind, dim, c, tight = job
    return f"{case}_{dim}d_N{n}_{solver}_{kind}_c{c:g}_{'tight' if tight else 'normal'}"


def execute(out, group, project, threads, jobs):
    out.mkdir(parents=True, exist_ok=True)
    cases = schedule(group)
    with (out / f"{group}_planned.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(("id", "case", "n", "solver", "kind", "dim", "c", "tight"))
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
        with (out / f"{path.name}.status").open("x") as status:
            status.write(str(rc))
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
