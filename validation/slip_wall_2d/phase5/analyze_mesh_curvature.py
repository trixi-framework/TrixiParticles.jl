"""Verify the smooth-mesh curvature experiment and plot its refinement results."""

import argparse
import math
from itertools import pairwise, product
from pathlib import Path

from analyze import read, write

MESHES = {
    "ellipse": ((96, 128), (192, 128), (384, 128), (384, 64), (384, 256)),
    "sphere": ((8, 20), (16, 20), (16, 28)),
}
GRIDS = {"ellipse": (24, 32, 48), "sphere": (12, 16, 20)}


def load(root):
    data = {
        n: read(root / f"{n}.csv")
        for n in (
            "ellipse",
            "sphere",
            "ellipse_curvature",
            "sphere_curvature",
            "moving",
            "moving_history",
        )
    }
    for model, grids in GRIDS.items():
        mesh_field = "facets" if model == "ellipse" else "m"
        expect = {("sampled", f, s, n) for (f, s), n in product(MESHES[model], grids)}
        expect |= set(product(("analytic", "ordinary"), (0,), (0,), grids))
        k = [(r["kind"], int(r[mesh_field]), int(r["sample_n"]), int(r["n"])) for r in data[model]]
        if set(k) != expect or len(k) != len(expect):
            raise ValueError(f"incomplete operator cases for {model}")
        q = [(int(r[mesh_field]), int(r["sample_n"])) for r in data[f"{model}_curvature"]]
        if len(q) != len(MESHES[model]) or set(q) != set(MESHES[model]):
            raise ValueError(f"incomplete curvature cases for {model}")

    def key(r):
        return r["kind"], int(r["n"]), r["tight"] == "true"

    moving = {key(r): r for r in data["moving"]}
    expected = set(product(("analytic", "ordinary", "sampled"), (12, 16), (False,)))
    expected |= set(product(("analytic", "sampled"), (16,), (True,)))
    if set(moving) != expected or len(data["moving"]) != len(expected):
        raise ValueError("incomplete moving sphere comparison")
    for k, r in moving.items():
        times = [float(s["t"]) for s in data["moving_history"] if key(s) == k]
        if len(times) != 11 or times[0] != 0 or times[-1] != 0.05 or float(r["clearance"]) < 0:
            raise ValueError(f"invalid trajectory: {r}")
    for rows in data.values():
        for r in rows:
            if not all(math.isfinite(float(v)) for k, v in r.items() if k not in ("kind", "tight")):
                raise ValueError(f"nonfinite diagnostic: {r}")

    orders = []
    for model, grids in GRIDS.items():
        mesh_field = "facets" if model == "ellipse" else "m"
        series = {
            (r["kind"], int(r[mesh_field]), int(r["sample_n"]), int(r["n"])): r for r in data[model]
        }
        for kind, m, s in sorted({k[:3] for k in series}):
            for n, k in pairwise(grids):
                a, b = [float(series[kind, m, s, j]["residual"]) for j in (n, k)]
                orders.append(
                    {
                        "case": model,
                        "kind": kind,
                        "mesh": m,
                        "sample_n": s,
                        "n": n,
                        "next_n": k,
                        "error": a,
                        "next_error": b,
                        "order": math.log(a / b) / math.log(k / n),
                    }
                )
    data["orders"] = orders
    time = []
    for kind, field in product(("analytic", "sampled"), ("velocity", "normal", "pressure")):
        a, b, t = [moving[kind, n, tight] for n, tight in ((12, False), (16, False), (16, True))]
        ea, eb, et = (float(r[field]) for r in (a, b, t))
        delta = abs(et - eb)
        time.append(
            {
                "kind": kind,
                "metric": field,
                "normal": eb,
                "tight": et,
                "relative_change": delta / eb,
                "passes": int(t["steps"]) > int(b["steps"])
                and delta < min(0.05 * eb, 0.1 * abs(ea - eb)),
            }
        )
    data["time_checks"] = time
    return data


def plot(data, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    colors = {"ordinary": "#b64420", "analytic": "#028175", "sampled": "#1765a6"}

    def page(title, subtitle):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.subplots_adjust(left=0.1, right=0.95, top=0.8, bottom=0.16, hspace=0.45, wspace=0.34)
        fig.text(0.055, 0.923, title, size=20, weight="bold")
        fig.text(0.055, 0.869, subtitle, size=11, color="#496277")
        for ax in axes.flat:
            ax.grid(axis="y", color="#dbe4eb")
            ax.set_axisbelow(True)
        return fig, axes

    with PdfPages(dest / "mesh_curvature.pdf", metadata={"CreationDate": None}) as pdf:
        fig, axes = page(
            "Viscous images on smooth meshes",
            "Elliptical shear-free flow (left) and solid rotation in a sphere (right).",
        )
        for i, model in enumerate(GRIDS):
            best = (384, 256) if model == "ellipse" else (16, 28)
            face_key = "facets" if model == "ellipse" else "m"
            for ax, metric in zip(axes[:, i], ("residual", "divergence")):
                for kind, color in colors.items():
                    pts = sorted(
                        (int(r["n"]), float(r[metric]))
                        for r in data[model]
                        if r["kind"] == kind
                        and (kind != "sampled" or (int(r[face_key]), int(r["sample_n"])) == best)
                    )
                    ax.semilogy(*zip(*pts), "o-", label=kind, color=color, lw=2)
                ax.set(
                    title=model.capitalize(),
                    xlabel="Particles per major radius",
                    xticks=GRIDS[model],
                    ylabel="Wall viscous acceleration error (RMS)"
                    if metric == "residual"
                    else "Wall density-rate RMS",
                )
        fig.legend(
            *axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = page(
            "Mesh resolution and the moving sphere",
            "Left: wall-query error at fixed sample spacing. Right: solid rotation to t = 0.05.",
        )
        for i, model in enumerate(GRIDS):
            face_key, sample_n = ("facets", 128) if model == "ellipse" else ("m", 20)
            data_ = [r for r in data[f"{model}_curvature"] if int(r["sample_n"]) == sample_n]
            for field in ("distance", "normal", "curvature", "volume"):
                pts = sorted((int(r[face_key]), float(r[field])) for r in data_)
                axes[i, 0].semilogy(*zip(*pts), "o-", label=field)
            axes[i, 0].set(
                title=model.capitalize() + " geometry",
                ylabel="RMS query error",
                xlabel="Polygon facets" if i == 0 else "Subdivisions per cube-face axis",
            )
            field = ("velocity", "pressure")[i]
            for kind, color in colors.items():
                pts = sorted(
                    (int(r["n"]), 100 * float(r[field]))
                    for r in data["moving"]
                    if r["kind"] == kind and r["tight"] == "false"
                )
                axes[i, 1].semilogy(*zip(*pts), "o-", label=kind, color=color)
            axes[i, 1].set(
                xticks=(12, 16),
                xlabel="Particles per sphere radius",
                ylabel="Velocity time-RMS (%)" if i == 0 else "Peak wall pressure RMS / Ω² (%)",
            )
        axes[0, 0].legend(frameon=False, fontsize=8)
        axes[0, 1].legend(frameon=False, fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "curvature_results")
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    data = load(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in data.items():
        write(args.output / f"{name}.csv", rows)
    if args.plots:
        plot(data, args.output)
    print(
        f"Verified {len(data['ellipse']) + len(data['sphere'])} operator cases, "
        f"{len(data['moving'])} trajectories, {sum(r['passes'] for r in data['time_checks'])}/6 timestep checks."
    )
