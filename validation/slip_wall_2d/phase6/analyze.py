"""Check Phase 6 refinement output and render load and flow comparisons."""

import argparse
import csv
import math
from collections import defaultdict
from itertools import pairwise
from pathlib import Path


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def collect(root):
    tables = {}
    histories = []
    checks = (
        ("couette", ("edac",), 16, "phase6_local_verified", 11),
        ("stokes", ("edac", "wcsph"), 11, "phase6_local_verified", 21),
        ("cavity", ("edac", "wcsph"), 8, "phase6_local", 121),
        ("cavity_long", ("edac",), 4, "phase6_local", 241),
        ("rigid", ("edac",), 5, "phase6_local", 21),
    )
    for phase, solvers, expected, folder, samples in checks:
        tables[phase] = []
        for solver in solvers:
            path = root / folder
            data = read(path / f"{phase}-{solver}.csv")
            keys = {(r["n"], r.get("kind", "rigid"), r["tight"]) for r in data}
            if len(data) != expected or len(keys) != expected:
                raise ValueError(f"incomplete comparison: {phase}/{solver} (found {len(data)})")
            for r in data:
                name = f"{phase}-{solver}-{r['n']}-{r.get('kind', 'rigid')}-{r['tight']}.csv"
                if float(r["clearance"]) < 0 or not all(
                    math.isfinite(float(r[k])) for k in r if k not in ("solver", "kind", "tight")
                ):
                    raise ValueError(f"invalid run: {r}")
                history = read(path / name)
                if len(history) != samples or not all(
                    float(a["t"]) < float(b["t"]) for a, b in pairwise(history)
                ):
                    raise ValueError(f"incomplete history: {name}")
                histories.extend({"run": name, **s} for s in history)
                tables[phase].append({"solver": solver, **r})
    tables["plate"] = []
    for loc, count in [(f"phase6_plate_clean_{n}", 4) for n in (3, 5, 7)] + [
        ("phase6_plate_late", 2)
    ]:
        data = read(root / loc / "summary.csv")
        if len(data) != count or any(float(r["max_residual"]) > 1e-10 for r in data):
            raise ValueError(f"incomplete or unbalanced plate case: {loc}")
        tables["plate"].extend({"case": loc, **r} for r in data)
        for r in data:
            histories.extend(
                {"run": f"{loc}/{r['history_file']}", **s}
                for s in read(root / loc / r["history_file"])
            )
    for phase in ("surface", "wave"):
        path = root / f"phase6_{phase}"
        tables[phase] = read(path / "summary.csv")
        if len(tables[phase]) != 6:
            raise ValueError(f"incomplete free-surface cases: {phase}")
        for r in tables[phase]:
            histories.extend(
                {"run": f"{phase}/{r['history_file']}", **s} for s in read(path / r["history_file"])
            )
    tables["histories"] = histories
    return tables


def refinement(tables):
    metrics = {
        "couette": ("velocity", "pressure", "inner_error", "outer_error"),
        "stokes": ("velocity", "momentum_error"),
        "cavity": ("force_error",),
        "surface": ("max_surface_pressure", "surface_acceleration"),
        "wave": ("max_error",),
    }
    rows = []
    for phase, fields in metrics.items():
        groups = defaultdict(dict)
        for r in tables[phase]:
            groups[r["solver"], r.get("kind", "reference")][
                int(r["n"]), r.get("tight") == "true"
            ] = r
        for (solver, kind), runs in groups.items():
            for n, m in pairwise(sorted(k for k, tight in runs if not tight)):
                for field in fields:
                    a, b = (float(runs[k, False][field]) for k in (n, m))
                    p = math.log(a / b) / math.log(m / n) if min(a, b) > 1e-12 else None
                    gate = "unchecked"
                    if all((k, True) in runs for k in (n, m)):
                        gate = (
                            "passed"
                            if all(
                                int(runs[k, True]["steps"]) > int(runs[k, False]["steps"])
                                and abs(float(runs[k, True][field]) - e)
                                < min(0.05 * e, 0.1 * abs(a - b))
                                for k, e in ((n, a), (m, b))
                            )
                            else "unresolved"
                        )
                    rows.append(
                        {
                            "case": phase,
                            "solver": solver,
                            "kind": kind,
                            "metric": field,
                            "n": n,
                            "next_n": m,
                            "error": a,
                            "next_error": b,
                            "order": p,
                            "time_check": gate,
                        }
                    )
    return rows


def plot(tables, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(dest / "phase6.pdf", metadata={"CreationDate": None}) as pdf:
        fig, ax = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
        fig.suptitle("Phase 6: wall loads and no-slip accuracy", fontsize=18, fontweight="bold")
        for panel, phase, field, title in (
            (ax[0, 0], "couette", "inner_error", "Couette: peak inner-wall traction error"),
            (ax[0, 1], "stokes", "velocity", "Stokes: velocity time-RMS"),
            (ax[1, 0], "cavity", "force_error", "Translating cavity: wall-force error"),
            (ax[1, 1], "wave", "max_error", "Free-surface wave: crest history"),
        ):
            data = defaultdict(list)
            for r in tables[phase]:
                if r.get("tight") != "true":
                    label = r["solver"].upper() + (" / " + r["kind"] if "kind" in r else "")
                    data[label].append((int(r["n"]), 100 * float(r[field])))
            for label, series in data.items():
                panel.semilogy(*zip(*sorted(series)), "o-", label=label)
            panel.set(title=title, xlabel="Resolution N", ylabel="Error (%)")
            panel.grid(axis="y", alpha=0.3)
            panel.legend(fontsize=8, frameon=False)
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--plots", action="store_true")
    args = p.parse_args()
    tables = collect(args.root)
    tables["orders"] = refinement(tables)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write(args.output / f"{name}.csv", rows)
    if args.plots:
        plot(tables, args.output)
    print({name: len(rows) for name, rows in tables.items()})
