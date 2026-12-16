"""Select Phase 7 timing candidates and verify the resulting work–accuracy data."""

import argparse
import csv
import math
import statistics as stats
from collections import defaultdict
from itertools import product
from pathlib import Path

HERE = Path(__file__).parent
GRIDS = (32, 40, 44, 48, 64, 96)
RATIOS = (1.3, 1.6, 2.0, 2.5)
SOLVERS = ("edac", "wcsph")
CORRECTIONS = ("none", "gradient", "mixed")
REGIONS = ("wall", "strip")
LIMITS = (None, 0.20, 0.10)
METRICS = ("normal", "pressure", "strip_normal", "strip_pressure", "velocity", "clearance")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def key(r):
    return int(r["n"]), r["solver"], float(r["ratio"]), r["correction"]


def screen(root):
    rows = [r for s, h in product(SOLVERS, RATIOS) for r in read(root / f"accuracy_{s}_{h}.csv")]
    expected = set(product(GRIDS, SOLVERS, RATIOS, CORRECTIONS))
    if len(rows) != len(expected) or set(map(key, rows)) != expected:
        raise ValueError("incomplete or duplicated accuracy screen")
    for r in rows:
        if not all(
            math.isfinite(float(r[f])) and float(r[f]) >= 0
            for f in (*METRICS, "force", "strip_force", "rhs_hint")
        ):
            raise ValueError(f"invalid accuracy result: {r}")
    return sorted(rows, key=key)


def eligible(r, region, limit):
    prefix = "" if region == "wall" else "strip_"
    return (
        float(r["clearance"]) >= 0
        and float(r[prefix + "force"]) <= 0.05
        and float(r[prefix + "normal"]) <= 0.02
        and (limit is None or float(r[prefix + "pressure"]) <= limit)
    )


def work_hint(r):
    return float(r["rhs_hint"]) * max(int(r["nf"]), int(r["nf2"]))


def select(rows):
    # Benchmark the predicted winner per solver/correction and the three best
    # overall candidates at each target. Include the same-size reference anchors.
    choice = defaultdict(set)
    for region, limit in product(REGIONS, LIMITS):
        label = f"{region}_{limit if limit is not None else 'open'}"
        candidates = sorted(
            (r for r in rows if eligible(r, region, limit)), key=lambda r: (work_hint(r), key(r))
        )
        for r in candidates[:3]:
            choice[key(r)].add(label + "_top3")
        for s, g in product(SOLVERS, CORRECTIONS):
            best = next((r for r in candidates if (r["solver"], r["correction"]) == (s, g)), None)
            if best:
                choice[key(best)].add(label + "_best_in_class")
    for s in SOLVERS:
        choice[64, s, 2.5, "gradient"].add("reference64")
    return [
        {"n": n, "solver": s, "ratio": h, "correction": g, "reason": ";".join(sorted(tags))}
        for (n, s, h, g), tags in sorted(choice.items())
    ]


def analyze(root, rows):
    selected = read(root / "selected.csv")
    cases = set(map(key, selected))
    if len(cases) != len(selected) or not cases <= set(map(key, rows)):
        raise ValueError("invalid selection")
    references = {key(r): r for r in rows}
    blocks = defaultdict(dict)
    timings = read(root / "timings.csv")
    for run in timings:
        k = key(run)
        rep = int(run["rep"])
        if (
            k not in cases
            or rep in blocks[k]
            or not math.isfinite(float(run["seconds"]))
            or float(run["seconds"]) <= 0
        ):
            raise ValueError(f"invalid benchmark row: {run}")
        ref = references[k]
        if any(
            not math.isclose(float(run[m]), float(ref[m]), rel_tol=1e-9, abs_tol=1e-12)
            for m in METRICS
        ):
            raise ValueError(f"timed solve changed accuracy: {run}")
        if any(run[m] != ref[m] for m in ("steps", "rejected", "nf", "nf2")):
            raise ValueError(f"timed solve changed step counts: {run}")
        blocks[k][rep] = run
    if set(blocks) != cases or any(set(b) != set(range(1, 6)) for b in blocks.values()):
        raise ValueError("missing timing repetitions")
    if len({r["cpus"] for r in timings}) != 1:
        raise ValueError("CPU affinity changed during timings")
    performance = []
    for k, b in sorted(blocks.items()):
        q1, med, q3 = stats.quantiles([float(r["seconds"]) for r in b.values()], method="inclusive")
        performance.append(
            {
                **references[k],
                "median": med,
                "q25": q1,
                "q75": q3,
                "seconds_per_simulated_unit": 10 * med,
                "median_setup": stats.median(float(r["setup_seconds"]) for r in b.values()),
                "median_bytes": stats.median(float(r["bytes"]) for r in b.values()),
                "median_gc": stats.median(float(r["gc_seconds"]) for r in b.values()),
                "median_peak_rss_bytes": stats.median(
                    float(r["peak_rss_bytes"]) for r in b.values()
                )
                if all(r["peak_rss_bytes"] for r in b.values())
                else None,
            }
        )
    targets = []
    for region, limit in product(REGIONS, LIMITS):
        for solver in ("both", *SOLVERS):
            valid = [
                r
                for r in performance
                if (solver == "both" or r["solver"] == solver) and eligible(r, region, limit)
            ]
            best = min(valid, key=lambda r: r["median"], default={})
            targets.append(
                {
                    "region": region,
                    "pressure_limit": limit,
                    "eligible_solver": solver,
                    "screen_qualified": sum(
                        eligible(r, region, limit)
                        for r in rows
                        if solver == "both" or r["solver"] == solver
                    ),
                    "timed_qualified": len(valid),
                    "status": "met" if best else "unmet",
                    **{
                        f: best.get(f)
                        for f in (
                            "n",
                            "solver",
                            "ratio",
                            "correction",
                            "median",
                            "force",
                            "normal",
                            "pressure",
                            "strip_force",
                            "strip_normal",
                            "strip_pressure",
                        )
                    },
                }
            )
    return performance, targets, timings


def plot(out, measured):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    colors = {"edac": "#006e62", "wcsph": "#285db4"}
    symbols = {"none": "s", "gradient": "o", "mixed": "^"}
    with PdfPages(out / "work_accuracy.pdf", metadata={"CreationDate": None}) as pdf:
        for region in REGIONS:
            fig, axes = plt.subplots(2, 2, figsize=(11, 8))
            fig.subplots_adjust(
                left=0.11, right=0.96, bottom=0.15, top=0.80, hspace=0.41, wspace=0.31
            )
            fig.text(
                0.055,
                0.92,
                f"Work–accuracy: {'kernel-radius wall band' if region == 'wall' else 'fixed physical strip'}",
                fontsize=19,
                weight="bold",
            )
            fig.text(
                0.055,
                0.867,
                "Five warmed solves per point on a pinned CPU. Whiskers show the interquartile range.",
                fontsize=11,
                color="#526879",
            )
            prefix = "" if region == "wall" else "strip_"
            for ax, field, title in zip(
                axes.flat,
                (prefix + "force", prefix + "normal", prefix + "pressure", "velocity"),
                (
                    "Initial pressure force",
                    "Peak normal velocity",
                    "Peak pressure",
                    "Whole-fluid velocity time-RMS",
                ),
            ):
                for s, g in product(SOLVERS, CORRECTIONS):
                    obs = [r for r in measured if (r["solver"], r["correction"]) == (s, g)]
                    if not obs:
                        continue
                    ax.errorbar(
                        [r["median"] for r in obs],
                        [100 * float(r[field]) for r in obs],
                        xerr=[
                            [r["median"] - r["q25"] for r in obs],
                            [r["q75"] - r["median"] for r in obs],
                        ],
                        fmt=symbols[g],
                        color=colors[s],
                        capsize=2,
                        label=f"{s.upper()} / {g}",
                    )
                for target in (
                    (5,)
                    if field.endswith("force")
                    else (2,)
                    if field.endswith("normal")
                    else (10, 20)
                    if field.endswith("pressure")
                    else ()
                ):
                    ax.axhline(target, ls="--", color="#8395a5", lw=1)
                ax.set(
                    title=title,
                    xlabel="Median solve (s)",
                    ylabel="Relative error (%)",
                    xscale="log",
                    yscale="log",
                )
                ax.grid(axis="y", alpha=0.25)
            fig.legend(
                *axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
            )
            pdf.savefig(fig)
            plt.close(fig)


def profile_results(source, dest):
    samples = read(source / "samples.csv")
    stages = read(source / "stages.csv")
    variants = ("full", "no_viscous_images", "no_compression_images", "no_images", "no_shift")
    expected = set(product((64, 128, 256), SOLVERS, variants))
    blocks = defaultdict(dict)
    for r in samples:
        k = int(r["n"]), r["solver"], r["variant"]
        block, rep = blocks[k], int(r["rep"])
        if rep in block or not all(
            math.isfinite(float(r[f])) and float(r[f]) >= 0 for f in ("rhs_ms", "bytes")
        ):
            raise ValueError(f"invalid profile sample: {r}")
        block[rep] = r
    keys = [(int(r["n"]), r["solver"], r["variant"]) for r in stages]
    if (
        set(blocks) != expected
        or set(keys) != expected
        or len(keys) != len(expected)
        or any(set(b) != set(range(1, 6)) for b in blocks.values())
    ):
        raise ValueError("incomplete stage timing matrix")
    rows = []
    for (n, s, variant), block in sorted(blocks.items()):
        base = blocks[n, s, "full"]
        time = [float(r["rhs_ms"]) for r in block.values()]
        delta = [float(base[i]["rhs_ms"]) - float(block[i]["rhs_ms"]) for i in sorted(block)]
        rows.append(
            {
                "n": n,
                "solver": s,
                "variant": variant,
                "rhs_ms": stats.median(time),
                "delta_ms": stats.median(delta),
                "delta_q25_ms": stats.quantiles(delta, method="inclusive")[0],
                "delta_q75_ms": stats.quantiles(delta, method="inclusive")[2],
            }
        )
    for name, table in (
        ("profile_samples", samples),
        ("profile_stages", stages),
        ("profile_deltas", rows),
    ):
        write(dest / f"{name}.csv", table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--select",
        action="store_true",
        help="write timing candidate manifest after the screen completes",
    )
    p.add_argument("--output", type=Path, default=HERE / "work_accuracy_results")
    p.add_argument("--profile", type=Path, help="include the RHS counterfactual timing tables")
    args = p.parse_args()
    rows = screen(args.root)
    if args.select:
        path = args.root / "selected.csv"
        if path.exists():
            raise SystemExit(f"manifest already exists: {path}")
        selected = select(rows)
        write(path, selected)
        print(
            f"Screened {len(rows)} configurations; selected {len(selected)} for five timed repetitions each."
        )
    else:
        performance, targets, timings = analyze(args.root, rows)
        args.output.mkdir(parents=True, exist_ok=True)
        for n, data in (
            ("accuracy", rows),
            ("performance", performance),
            ("targets", targets),
            ("timings", timings),
            ("selected", read(args.root / "selected.csv")),
        ):
            write(args.output / f"{n}.csv", data)
        plot(args.output, performance)
        if args.profile:
            profile_results(args.profile, args.output)
        for name in ("environment", "load_gate"):
            path = args.root / f"{name}.csv"
            if path.is_file():
                write(args.output / path.name, read(path))
        print(f"Verified {len(rows)} accuracy cases and {len(timings)} timed solves.")
