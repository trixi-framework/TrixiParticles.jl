"""Build the flow atlas and resolution report from snapshot CSVs and archived errors."""

import argparse
import csv
import math
from functools import cache
from itertools import pairwise, product
from pathlib import Path
from textwrap import fill

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from comparison import boundary_label, compare
from matplotlib import patheffects
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import (
    FuncFormatter,
    LogLocator,
    MaxNLocator,
    NullLocator,
)

HERE = Path(__file__).parent
ROOT = HERE.parent
INK, MUTED, GRID = "#172f44", "#527084", "#d8e3e9"
COLORS = ("#1659ac", "#db5b24", "#008171", "#8e4c9f", "#585f69", "#c24571", "#947300", "#00a4c4")
MARKS = ("o", "s", "^", "D", "P", "v", "X", "p")
SOLVERS = ("edac", "wcsph")


@cache
def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def yes(value):
    return value.lower() == "true"


def flow_pages():
    # Each row on a page gets identical color limits and physical axes.
    for s in SOLVERS:
        yield (
            f"vortex_{s}",
            f"Planar free-slip vortex · {s.upper()}",
            "Original four density/correction combinations. At t = 0.1, N = 64.",
            [
                (
                    f"vortex_{s}_{d}_{g}",
                    f"{d.capitalize()}, {'corrected' if g == 'gradient' else 'uncorrected'}",
                )
                for d, g in product(("continuity", "summation"), ("none", "gradient"))
            ],
            "uy",
            1,
        )
    for s in SOLVERS:
        yield (
            f"mach_{s}",
            f"Reflected continuity: wall and periodic vortex · {s.upper()}",
            "N = 64 at t = 0.1. At c = 20, diffusivity and shift velocity scale match c = 10.",
            [
                (f"mach_{s}_{g}_{c}", f"{'Free slip' if g == 'wall' else 'Periodic'}, c = {c}")
                for c, g in product((10, 20), ("wall", "periodic"))
            ],
            "uy",
            1,
        )
    for d, name in (
        ("fixed_sum", "Fixed-mass summation"),
        ("reflected_sum", "Reflected summation"),
    ):
        extra = (
            ("recon_dynamic", "Adami + dynamic mass")
            if d == "fixed_sum"
            else ("recon_continuity_adami", "Adami + continuity")
        )
        yield (
            f"pressure_{d}",
            f"Wall pressure reconstruction · {name}",
            "WCSPH at N = 64, t = 0.1. The first three rows hold the density stencil fixed.",
            [
                (f"recon_{d}_{m}", lab)
                for m, lab in (
                    ("adami", "Adami"),
                    ("affine", "Direct affine"),
                    ("marrone", "Marrone"),
                )
            ]
            + [extra],
            "uy",
            1,
        )
    for dim, description in (
        (
            2,
            "Three tangential periods; N = 48. Interpolated comparisons use channel-aligned coordinates.",
        ),
        (3, "Central spanwise slice shown in aligned coordinates; N = 16 per unit length."),
    ):
        yield (
            f"geometry_{dim}d",
            f"EDAC vortex · {dim}D wall orientation",
            description,
            [
                (f"geometry_{dim}_{m}", lab)
                for m, lab in (("planar", "Aligned planar"), ("rotated", "45° wall"))
            ],
            "uy",
            1,
        )
    for g, label in (
        ("disk", "Circular solid-body rotation"),
        ("swirl", "Forced shear-free annulus"),
    ):
        yield (
            g,
            label,
            "EDAC, N = 32 per outer radius at t = 0.1. Velocity is plotted at the current particle positions.",
            [
                (f"{g}_{k}_{c}", label)
                for k, c, label in (
                    ("ordinary", "false", "Ordinary dummies"),
                    ("geometry", "false", "Velocity images"),
                    ("geometry", "true", "Images + centrifugal p"),
                )
            ],
            "uy",
            1,
        )
    yield (
        "ellipse",
        "Sampled geometry · inviscid ellipse",
        "EDAC, N = 48 per major radius. The sampled cases share a 192-facet mesh.",
        [
            (f"ellipse_{m}", label)
            for m, label in (
                ("analytic", "Analytic normals"),
                ("raw", "Facet normals"),
                ("smooth", "Smoothed normals"),
            )
        ],
        "uy",
        1,
    )
    yield (
        "sphere",
        "Curvature-aware reflection · moving sphere",
        "EDAC, N = 16 per radius, central slice at t = 0.05. Constant-pressure manufactured rotation.",
        [
            (f"sphere_{m}", label)
            for m, label in (
                ("ordinary", "Ordinary dummies"),
                ("analytic", "Analytic + quadratic"),
                ("sampled", "Sampled + quadratic"),
            )
        ],
        "uy",
        1,
    )
    for g, name, t in (
        ("acoustic", "Standing acoustic wave", 0.575),
        ("cavity", "Translating acoustic cavity", 0.375),
    ):
        yield (
            g,
            name,
            f"N = 64 per normal axis at t = {t:g}. Vertical velocity is in the laboratory frame.",
            [
                (f"{g}_{s}_{k}", f"{s.upper()} / {lab}")
                for s, (k, lab) in product(
                    SOLVERS, (("ordinary", "ordinary"), ("geometry", "reflected"))
                )
            ],
            "uy",
            1,
        )
    yield (
        "stokes",
        "Planar no-slip Stokes decay",
        "EDAC, N = 32 at t = 0.25. Streamwise velocity highlights the no-drag control.",
        [
            (f"stokes_{m}", label)
            for m, label in (
                ("adami", "Adami no slip"),
                ("image", "No-slip images"),
                ("zero", "Zero wall viscosity"),
            )
        ],
        "ux",
        1,
    )
    yield (
        "couette",
        "Annular no-slip Couette flow",
        "EDAC, N = 48 per outer radius. The walls have prescribed angular velocities.",
        [
            (f"couette_{m}", label)
            for m, label in (
                ("adami", "Adami no slip"),
                ("image", "No-slip images"),
                ("image_pressure", "Images + centrifugal p"),
                ("zero", "Zero wall viscosity"),
            )
        ],
        "uy",
        1,
    )
    for g, label in (
        ("surface", "Hydrostatic free surface"),
        ("wave", "Free-surface standing wave · first crest"),
    ):
        yield (
            g,
            label,
            "N = 64; pressure retains the atmospheric gauge. The wave elevation is small relative to the tank height.",
            [(f"{g}_{s}", s.upper()) for s in SOLVERS],
            "uy",
            1,
        )
    yield (
        "rigid",
        "Rigid disk · hydrostatic and rotational coupling",
        "N = 32 and 64 at t = 0.05. Gray points: current rigid particles.",
        [("rigid", "EDAC / N = 32"), ("rigid_fine", "EDAC / N = 64")],
        "uy",
        1,
    )
    yield (
        "plate",
        "Hydrostatic water column on an elastic plate",
        "Three particles through the plate at t = 0.01. Gray points: current solid, without deformation exaggeration.",
        [(f"plate_{s}", s.upper()) for s in SOLVERS],
        "uy",
        1000,
    )


def heading(fig, title, caption, *, color=MUTED):
    fig.text(
        0.055,
        0.949,
        "TRIXIPARTICLES   /   NUMERICAL ACCURACY",
        size=9,
        weight="bold",
        color="#007d71",
    )
    fig.text(0.055, 0.900, title, weight="bold", size=21, color=INK)
    fig.text(0.055, 0.855, caption, size=10.4, color=color)


def snapshot(path):
    raw = read(path)
    fluid = [r for r in raw if r["role"] == "fluid"]
    solid = [r for r in raw if r["role"] == "solid"]
    n_t = {(r["n"], r["t"]) for r in raw}
    if not fluid or len(n_t) != 1 or len(fluid) + len(solid) != len(raw):
        raise ValueError(f"unexpected snapshot layout in {path}")
    names = ("x", "y", "ux", "uy", "speed", "pressure", "rho")
    data = {k: np.array([float(r[k]) for r in fluid]) for k in names}
    data["solid"] = np.array([(float(r["x"]), float(r["y"])) for r in solid], dtype=float).reshape(
        -1, 2
    )
    if not all(np.isfinite(v).all() for v in data.values()) or min(data["rho"]) <= 0:
        raise ValueError(f"invalid snapshot: {path}")
    n, time = next(iter(n_t))
    data.update(n=int(n), time=float(time))
    return data


def wall_outlines(page, identifier, data, *, aligned):
    """Physical wall coordinates, not the outer dummy or particle-hull boundary."""
    t, n = data["time"], data["n"]

    def line(x0, x1, y):
        return (np.array([[x0, y], [x1, y]]), False)

    def circle(r, center=(0, 0), aspect=1):
        a = np.linspace(0, 2 * np.pi, 361)
        return (np.c_[r * np.cos(a) + center[0], aspect * r * np.sin(a) + center[1]], False)

    def surface(dx):
        edges = np.linspace(0, 1, max(4, round(0.65 / dx)) + 1)
        tops = []
        for a, b in pairwise(edges):
            cloud = data["y"][(data["x"] >= a) & (data["x"] <= b)]
            if len(cloud):
                tops.append(((a + b) / 2, cloud.max() + dx / 2))
        return (np.array(tops), True)

    if page.startswith(("vortex_", "mach_", "pressure_")) or page == "stokes":
        return [] if "_periodic_" in identifier else [line(0, 1, 0), line(0, 1, 1)]
    if page.startswith("geometry_"):
        paths = [line(0, 3 if page == "geometry_2d" else 1, y) for y in (0, 1)]
        if page == "geometry_2d" and identifier.endswith("rotated") and not aligned:
            q = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
            return [(p @ q.T, dashed) for p, dashed in paths]
        return paths
    if page in ("disk", "swirl", "couette", "sphere", "ellipse"):
        paths = [
            circle(
                np.sqrt(1 - 0.018**2) if page == "sphere" else 1,
                aspect=0.75 if page == "ellipse" else 1,
            )
        ]
        if page in ("swirl", "couette"):
            paths.append(circle(0.5))
        return paths
    if page in ("acoustic", "cavity"):
        d = 0.02 * (1 - np.cos(4 * np.pi * t)) / (4 * np.pi) ** 2 if page == "cavity" else 0
        return [line(0, 0.5, d), line(0, 0.5, 1 + d)]
    if page in ("surface", "wave"):
        return [line(0, 1, 0), surface(1 / n)]
    if page == "rigid":
        return [line(0, 1, 0), line(0, 1, 1), circle(0.18, data["solid"].mean(axis=0))]
    if page == "plate":
        dx = 0.05 / (n - 1)
        plate = data["solid"]
        fluid_face = []
        for x in np.linspace(0, 1, round(1 / dx) + 1):
            column = plate[np.abs(plate[:, 0] - x) < 0.35 * dx]
            if len(column):
                fluid_face.append(column[np.argmax(column[:, 1])])
        paths = [(np.array([[x, 0], [x, 2]]), False) for x in (0, 1)]
        return [*paths, (np.array(fluid_face), False), surface(dx)]
    raise ValueError(f"missing wall geometry for {page}")


def draw_walls(ax, paths):
    for vertices, dashed in paths:
        if len(vertices) < 2:
            continue
        ax.plot(
            *vertices.T,
            color="#007c68" if dashed else "#172f44",
            lw=0.95 if dashed else 1.2,
            ls=(0, (3, 2)) if dashed else "-",
            zorder=6,
            path_effects=[patheffects.withStroke(linewidth=2.6, foreground="white")],
        )


def outline_note(page):
    note = "Solid outlines: physical walls. Periodic edges are unoutlined."
    if page in ("wave", "surface", "plate"):
        note += " Dashed: free surface estimated from top particles."
    if page == "rigid":
        note += " Circle: nominal disk radius at its current center."
    return note


def field_page(page, title, caption, fieldsets, component, rho0):
    nrows = len(fieldsets)
    fig, axes = plt.subplots(nrows, 4, figsize=(12, max(5.5, 2.6 * nrows + 1.6)), squeeze=False)
    height = fig.get_figheight()
    fig.subplots_adjust(
        left=0.18, right=0.97, top=0.82, bottom=0.08 + 0.32 / height, wspace=0.25, hspace=0.23
    )
    heading(fig, title, caption)
    fields = (
        ("speed", "Speed |v|", False),
        (component, "Velocity " + ("$u_x$" if component == "ux" else "$u_y$"), True),
        ("pressure", "Pressure", True),
        ("rho", "Density deviation (%)", True),
    )
    x = np.concatenate([np.r_[d["x"], d["solid"][:, 0]] for _, _, d in fieldsets])
    y = np.concatenate([np.r_[d["y"], d["solid"][:, 1]] for _, _, d in fieldsets])
    pad = 0.025 * max(np.ptp(x), np.ptp(y))
    paths = [wall_outlines(page, i, d, aligned=False) for i, _, d in fieldsets]
    markers = np.clip(8500 / max(len(d["x"]) for _, _, d in fieldsets), 1.15, 11)
    for j, (f, label, signed) in enumerate(fields):
        values = [(d[f] / rho0 - 1) * 100 if f == "rho" else d[f] for _, _, d in fieldsets]
        combined = np.concatenate(values)
        magnitude = max(np.abs(combined).max(), 1e-14)
        cmap = "RdBu_r" if signed and combined.min() < 0 else "viridis"
        scale = Normalize(-magnitude if cmap == "RdBu_r" else 0, magnitude)
        for i, ((identifier, name, data), val) in enumerate(zip(fieldsets, values)):
            ax = axes[i, j]
            image = ax.scatter(
                data["x"],
                data["y"],
                c=val,
                s=markers,
                cmap=cmap,
                norm=scale,
                linewidths=0,
                rasterized=True,
            )
            if len(data["solid"]):
                ax.scatter(*data["solid"].T, s=markers, c="#55616c", linewidths=0, rasterized=True)
            draw_walls(ax, paths[i])
            ax.set(
                xlim=(min(x) - pad, max(x) + pad),
                ylim=(
                    min(y) - pad,
                    max(y) + pad * (2 if page in ("surface", "wave", "plate") else 1),
                ),
                aspect="equal",
                facecolor="#f8fafc",
            )
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(
                length=0, labelbottom=i == nrows - 1, labelleft=j == 0, labelsize=8, colors=MUTED
            )
            if i == 0:
                ax.set_title(label, size=11, weight="bold", color=INK)
            if j == 0:
                plot_row_label(ax, name, boundary_label(page, identifier))
        cb = fig.colorbar(
            image, ax=axes[:, j], location="bottom", shrink=0.87, aspect=16, pad=0.025
        )
        cb.locator = MaxNLocator(3)
        cb.formatter = FuncFormatter(lambda x, _: f"{x:.2g}")
        cb.update_ticks()
        cb.ax.tick_params(labelsize=8, length=0, colors=MUTED)
        cb.outline.set_visible(False)
    note = (
        "Colored points are simulated fluid particles. Each column uses one scale across methods."
    )
    if rho0 != 1:
        note += f" Density deviation is relative to {rho0:g} kg/m³."
    fig.text(0.055, 0.031, note + "\n" + outline_note(page), color=MUTED, size=8.6)
    return fig


def plot_row_label(ax, method, boundary, is_reference=False):
    label = method.replace(", ", "\n")
    if is_reference:
        label += "\n[reference]"
    ax.text(
        -0.24,
        0.54,
        label,
        ha="right",
        va="bottom",
        transform=ax.transAxes,
        size=9,
        weight="bold",
        color="#007569" if is_reference else INK,
    )
    ax.text(
        -0.24,
        0.47,
        boundary,
        ha="right",
        va="top",
        transform=ax.transAxes,
        size=7.6,
        color=MUTED,
        linespacing=1.25,
    )


def grid_page(
    page,
    title,
    caption,
    fieldsets,
    component,
    rho0,
    x,
    y,
    grids,
    reference,
    criterion,
    difference=False,
):
    nrows = len(fieldsets)
    fig, axes = plt.subplots(nrows, 4, figsize=(12, max(5.5, 2.6 * nrows + 1.6)), squeeze=False)
    fig.subplots_adjust(
        left=0.18,
        right=0.97,
        top=0.753 if nrows <= 2 else 0.785,
        bottom=0.08 + 0.32 / fig.get_figheight(),
        wspace=0.23,
        hspace=0.23,
    )
    heading(fig, title, caption)
    prefix = "Subtract " if difference else "Reference: "
    ref_note = f"{prefix}{reference}  •  {criterion.lower()}"
    fig.text(0.055, 0.823, ref_note, color="#007569", weight="bold", size=9.6)
    name = "$u_x$" if component == "ux" else "$u_y$"
    fields = (
        ("speed", "Speed |v|"),
        (component, f"Velocity {name}"),
        ("pressure", "Pressure"),
        ("rho", "Density difference (pp)" if difference else "Density deviation (%)"),
    )
    paths = [wall_outlines(page, i, d, aligned=True) for i, _, d in fieldsets]
    dx, dy = (x[1] - x[0]) / 2, (y[1] - y[0]) / 2
    extent = (x[0] - dx, x[-1] + dx, y[0] - dy, y[-1] + dy)
    bounds = np.vstack(
        [np.asarray(extent).reshape(2, 2).T, *(p for row in paths for p, _ in row if len(p))]
    )
    lo = np.minimum(bounds.min(axis=0) - [dx, dy], [extent[0], extent[2]])
    hi = np.maximum(bounds.max(axis=0) + [dx, dy], [extent[1], extent[3]])
    for j, (f, label) in enumerate(fields):
        values = [
            g[f] if f != "rho" else 100 * (g[f] / rho0 - (0 if difference else 1)) for g in grids
        ]
        absolute = max(np.nanmax(np.abs(a)) for a in values)
        absolute = max(absolute, 1e-14)
        signed = difference or (f != "speed" and min(np.nanmin(a) for a in values) < 0)
        cmap = "RdBu_r" if signed else "viridis"
        norm = Normalize(-absolute if signed else 0, absolute)
        for i, ((identifier, label_, raw), val) in enumerate(zip(fieldsets, values)):
            ax = axes[i, j]
            image = ax.imshow(
                val,
                origin="lower",
                extent=extent,
                norm=norm,
                cmap=cmap,
                interpolation="nearest",
                aspect="equal",
                rasterized=True,
            )
            if len(raw["solid"]):
                ax.scatter(*raw["solid"].T, s=2, c="#55616c", linewidths=0, rasterized=True)
            draw_walls(ax, paths[i])
            ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_facecolor("#edf1f3")
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(
                length=0, labelbottom=i == nrows - 1, labelleft=j == 0, labelsize=8, colors=MUTED
            )
            if i == 0:
                ax.set_title(
                    ("Δ " if difference and f != "rho" else "") + label, size=11, weight="bold"
                )
            if j == 0:
                plot_row_label(ax, label_, boundary_label(page, identifier), label_ == reference)
        cb = fig.colorbar(image, ax=axes[:, j], location="bottom", shrink=0.87, aspect=16, pad=0.05)
        cb.locator = MaxNLocator(3)
        cb.formatter = FuncFormatter(lambda v, _: f"{v:.2g}")
        cb.update_ticks()
        cb.ax.tick_params(labelsize=8, length=0, colors=MUTED)
        cb.outline.set_visible(False)
    footer = (
        "Method minus reference, where both fields have fluid support. Red is positive, blue is negative. pp = percentage points."
        if difference
        else "Piecewise-linear interpolation on a shared grid. Gray background indicates unsupported or non-fluid regions."
    )
    fig.text(0.055, 0.031, footer + "\n" + outline_note(page), color=MUTED, size=8.6)
    return fig


def method_pages(tables):
    """List settings common to each comparison and the switches for every row."""
    fields = {
        "solver": "Solver",
        "density": "Density",
        "kernel": "Kernel",
        "fluid_correction": "Fluid correction",
        "dummy_correction": "Dummy correction",
        "h_over_dx": "h/Δx",
        "sound_speed": "c",
        "viscosity": "Viscosity",
        "diffusion": "Diffusion",
        "shifting": "Shifting",
        "wall": "Wall",
        "pressure": "Wall pressure",
    }
    for start in range(0, len(tables), 3):
        fig = plt.figure(figsize=(12, 9.8))
        heading(
            fig,
            "Method settings",
            "Shared settings are listed per comparison. Each row then lists its method-specific choices.",
        )
        for j, (i, title, rows) in enumerate(tables[start : start + 3]):
            top = 0.81 - 0.246 * j
            shared = [k for k in fields if all(r[k] == rows[0][k] for r in rows)]
            fig.text(0.055, top, f"{i:02} · {title}", size=12, weight="bold", color=INK)
            text = "  ·  ".join(f"{fields[k]}: {rows[0][k]}" for k in shared)
            fig.text(
                0.055,
                top - 0.026,
                fill(text, width=156),
                size=9.1,
                color=MUTED,
                va="top",
                linespacing=1.30,
            )
            bottom = top - 0.076
            for r in rows:
                label = r["method"]
                detail = f"N={r['n']}, t={r['time']:g}"
                if extra := "  ·  ".join(
                    f"{fields[key]}: {r[key]}" for key in fields if key not in shared
                ):
                    detail += "  ·  " + extra
                wrapped = fill(detail, width=106, break_long_words=False)
                fig.text(0.065, bottom, label, size=9, weight="bold", va="top")
                fig.text(0.30, bottom, wrapped, size=8.5, va="top", color=INK, linespacing=1.15)
                bottom -= 0.021 + 0.014 * wrapped.count("\n")
        fig.text(
            0.055,
            0.030,
            "WCSPH uses the Cole EOS (exponent 7 for the plate, 1 otherwise); EDAC evolves pressure.",
            color=MUTED,
            size=9,
        )
        yield fig


def records(source, field, where=None, transform=None, **selectors):
    """Select one comparable error per resolution from an archived CSV."""
    rows = read(ROOT / source)
    seq = []
    for row in rows:
        if not all(row[k] in (v if isinstance(v, tuple) else (v,)) for k, v in selectors.items()):
            continue
        if yes(row.get("tight", "false")) or (where and not where(row)):
            continue
        n = int(row["n"])
        seq.append((n, abs(float(row[field])) if transform is None else transform(row)))
    if len(seq) < 2 or len({n for n, _ in seq}) != len(seq):
        raise ValueError(
            f"expected one comparable value per level: {source}, {field}, {selectors}, {seq}"
        )
    if not all(math.isfinite(e) and e >= 0 for _, e in seq):
        raise ValueError(f"invalid error values: {source}, {seq}")
    return sorted(seq)


def convergence_pages():
    original = "study_results/accuracy.csv"
    modes = ("continuity", "summation")
    for s in SOLVERS:
        yield (
            f"matrix_{s}",
            f"Original wall-vortex method matrix · {s.upper()}",
            "Original PR setup, c = 10 and h/Δx = 2.5. The 256² points are selective follow-ups.",
            [
                ("wall_force_error", "Frozen wall pressure force"),
                ("interior_force_error", "Frozen interior pressure force"),
                ("max_normal", "Peak wall-normal velocity"),
                ("max_wall_pressure", "Peak wall pressure"),
            ],
            lambda f, s=s: [
                (
                    f"{d.capitalize()} / {g}",
                    records(original, f, solver=s, density_mode=d, gradient=g),
                )
                for d, g in product(modes, ("none", "gradient"))
            ],
        )

    phase2 = "phase2/moving.csv"
    yield (
        "reflection",
        "Planar reflected operators",
        "Independent wall treatments through t = 0.1. Both solvers use continuity density.",
        [
            (f"{s}:{field}", f"{s.upper()} · {title}")
            for field, title in (
                ("normal", "Peak wall-normal error"),
                ("pressure", "Peak wall-pressure error"),
            )
            for s in SOLVERS
        ],
        lambda f: [
            (
                lab,
                records(
                    phase2,
                    f.split(":")[1],
                    solver=f.split(":")[0],
                    variant=v,
                    seed="0",
                    phase=("core", "controls"),
                ),
            )
            for v, lab in (
                ("baseline", "Viscosity images only"),
                ("compression", "+ Reflected compression"),
                ("compression_diffusion", "+ Reflected diffusion"),
                ("periodic", "Periodic reference"),
            )
        ],
    )

    p3 = "phase3/moving.csv"
    recon = (
        ("fixed", "Fixed dummy mass"),
        ("dynamic", "Dynamic dummy mass"),
        ("affine", "Direct affine pressure"),
        ("mirrored", "Reflected sum"),
        ("mirrored_affine", "Reflected sum + affine"),
        ("continuity", "Reflected continuity"),
    )
    yield (
        "reconstruction",
        "Pressure and density reconstruction · WCSPH",
        "Stationary planar wall, t = 0.1. Frozen force and coupled flow give different rankings.",
        [
            ("force", "Frozen wall pressure force"),
            ("normal", "Peak wall-normal error"),
            ("pressure", "Peak wall-pressure error"),
            ("velocity", "Whole-fluid velocity time-RMS"),
        ],
        lambda f: [
            (
                lab,
                records("phase3/force.csv", f, mode=m, region="wall", replay="native")
                if f == "force"
                else records(p3, f, mode=m, phase="moving", seed="0"),
            )
            for m, lab in recon
        ],
    )

    yield (
        "extrapolation",
        "Adami, direct affine and Marrone pressure",
        "WCSPH at c = 10 with reflected viscosity. Comparisons on each panel hold the density treatment fixed.",
        [
            (f"{d}:{field}", title)
            for field, titles in (
                (
                    "pressure",
                    (
                        "Fixed sum · peak wall pressure",
                        "Reflected sum · peak wall pressure",
                        "Continuity · peak wall pressure",
                    ),
                ),
                (
                    "velocity",
                    (
                        "Fixed sum · velocity RMS",
                        "Reflected sum · velocity RMS",
                        "Continuity · velocity RMS",
                    ),
                ),
            )
            for d, title in zip(("fixed_sum", "reflected_sum", "continuity"), titles)
        ],
        lambda f: [
            (
                lab,
                records(
                    "phase3/extrapolation/moving.csv",
                    f.split(":")[1],
                    density=f.split(":")[0],
                    mode=m,
                    phase="moving",
                ),
            )
            for m, lab in (("adami", "Adami"), ("affine", "Direct affine"), ("marrone", "Marrone"))
        ],
    )

    mach = "phase4/results/metrics.csv"
    for st, t in (("long", "0.1"), ("early", "0.01")):

        def mach_curves(f, t=t):
            s, m = f.split(":")
            measure = "time_rms" if m == "velocity" else "peak"
            region = "whole" if m == "velocity" else "wall"
            out = []
            for geom, v in product(("wall", "periodic"), ("fixed", "matched_shift")):
                vals = records(
                    mach,
                    measure,
                    solver=s,
                    metric=m,
                    region=region,
                    geometry=geom,
                    variant=v,
                    end_time=t,
                    seed="0",
                )
                if v != "fixed":
                    # The 32² high-c setting is identical to fixed-c; one run is shared.
                    base = records(
                        mach,
                        measure,
                        solver=s,
                        metric=m,
                        region=region,
                        geometry=geom,
                        variant="fixed",
                        end_time=t,
                        seed="0",
                    )
                    if vals[0][0] != 32:
                        vals.insert(0, base[0])
                out.append(
                    (f"{geom.capitalize()} / {'c = 10' if v == 'fixed' else 'matched c ↑'}", vals)
                )
            return out

        yield (
            f"mach_{st}",
            "Joint spatial and sound-speed refinement",
            f"Common horizon t = {t}; ‘matched’ holds diffusivity and the Sun shift scale fixed at each grid.",
            [
                (f"{s}:{f}", f"{s.upper()} · {lab}")
                for f, lab in (
                    ("velocity", "Velocity time-RMS"),
                    ("pressure", "Peak wall/virtual-band pressure"),
                )
                for s in SOLVERS
            ],
            mach_curves,
        )

    geo = "phase5/results/runs.csv"
    yield (
        "rotation",
        "Rotational invariance of the vortex benchmark",
        "EDAC through t = 0.1 (2D) or 0.05 (3D); c = 10. The overlapping curves are independently measured.",
        [
            (f"{dim}:{f}", f"{dim}D · {lab}")
            for f, lab in (
                ("normal", "Peak wall-normal error"),
                ("pressure", "Peak wall-pressure error"),
            )
            for dim in (2, 3)
        ],
        lambda f: [
            (
                lab,
                records(
                    geo,
                    f.split(":")[1],
                    case="vortex",
                    solver="edac",
                    dim=f.split(":")[0],
                    kind=k,
                    c="10.0",
                ),
            )
            for k, lab in (
                ("planar", "Aligned planar"),
                ("geometry", "Aligned geometry"),
                ("rotated", "45° geometry"),
            )
        ],
    )

    yield (
        "waves",
        "Acoustic and moving-wall resolution",
        "Same initial amplitude and comparison time at every grid. Phase uses an absolute radian error.",
        [
            ("acoustic:phase_error", "Standing wave · final phase error (rad)"),
            ("acoustic:pressure", "Standing wave · pressure time-RMS (%)"),
            ("oscillation:pressure", "Translating cavity · pressure time-RMS (%)"),
            ("cavity:force_error", "Translating cavity · force history (%)"),
        ],
        lambda f: [
            (
                f"{s.upper()} / {'ordinary' if k == 'ordinary' else 'reflected'}",
                records("phase6/results/cavity.csv", f.split(":")[1], solver=s, kind=k)
                if f.startswith("cavity")
                else records(geo, f.split(":")[1], case=f.split(":")[0], solver=s, kind=k),
            )
            for s, k in product(SOLVERS, ("ordinary", "geometry"))
        ],
    )

    swirl = "phase5/discretization_results/swirl.csv"
    yield (
        "curved",
        "Curved-wall pressure and velocity accuracy",
        "EDAC, t = 0.1. N counts particles per outer radius. Each curve has its own wall model.",
        [
            (f"{case}:{f}", f"{case.capitalize()} · {label}")
            for f, label in (("velocity", "Velocity time-RMS"), ("pressure", "Peak pressure error"))
            for case in ("disk", "annulus")
        ],
        lambda f: [
            (
                lab,
                records(
                    swirl,
                    f.split(":")[1],
                    swirl="true" if f.startswith("annulus") else "false",
                    viscous_operator=op,
                    curvature_pressure=p,
                ),
            )
            for op, p, lab in (
                ("adami", "false", "Images / Adami p"),
                ("adami", "true", "Images / centrifugal p"),
                ("quadratic", "true", "Quadratic / centrifugal p"),
            )
        ],
    )

    yield (
        "mesh",
        "Sampled geometry and the viscous stencil",
        "Mesh resolution is fixed within each curve. Removing an affine residual does not ensure coupled convergence.",
        [
            ("ellipse", "Moving ellipse · velocity time-RMS (%)"),
            ("sphere", "Frozen sphere · wall viscous RMS (absolute)"),
            ("ell_visc", "Frozen ellipse · wall viscous RMS (absolute)"),
            ("sphere_move", "Moving sphere · velocity time-RMS (%)"),
        ],
        mesh_curves,
    )

    yield (
        "traction",
        "No-slip decay, traction and torque",
        "Stokes uses a planar wall; Couette torques are normalized by the analytical wall torque.",
        [
            ("stokes", "Stokes · velocity time-RMS"),
            ("couette:velocity", "Couette · velocity time-RMS"),
            ("couette:inner_error", "Couette · peak inner strain-torque error"),
            ("couette:pair_inner", "Couette · initial inner wall-pair torque error"),
        ],
        lambda f: (
            [
                (
                    f"{s.upper()} / {lab}",
                    records("phase6/results/stokes.csv", "velocity", solver=s, kind=k),
                )
                for s, (k, lab) in product(
                    SOLVERS, (("adami", "Adami"), ("image", "images"), ("zero", "zero drag"))
                )
            ]
            if f == "stokes"
            else [
                (
                    lab,
                    records(
                        "phase6/results/couette.csv",
                        f.split(":")[1],
                        kind=k,
                        transform=(
                            lambda r: abs(float(r["pair_inner"]) / float(r["reference"]) - 1)
                        )
                        if f.endswith("pair_inner")
                        else None,
                    ),
                )
                for k, lab in (
                    ("adami", "Adami"),
                    ("image", "Images"),
                    ("image_pressure", "Images + centrifugal p"),
                    ("zero", "Zero drag"),
                )
            ]
        ),
    )

    yield (
        "surface_fsi",
        "Free-surface and fluid–structure refinement",
        "Free-surface and rigid grids use 1/N. The plate uses spacing/thickness = 1/(N−1), with N through its thickness.",
        [
            ("surface", "Hydrostatic top band · peak pressure error"),
            ("wave", "Gravity wave · crest history error"),
            ("plate", "Elastic plate · initial load error"),
            ("rigid", "Rigid disk · peak torque imbalance"),
        ],
        lambda f: (
            [("EDAC", records("phase6/results/rigid.csv", "torque_residual"))]
            if f == "rigid"
            else [
                (
                    s.upper(),
                    records(
                        f"phase6/results/{f}.csv",
                        {
                            "surface": "max_surface_pressure",
                            "wave": "max_error",
                            "plate": "initial_load_ratio",
                        }[f],
                        solver=s,
                        where=lambda r: (
                            f != "plate" or (r["t_end"] == "0.01" and not yes(r["reversed"]))
                        ),
                        transform=(lambda r: abs(1 - float(r["initial_load_ratio"])))
                        if f == "plate"
                        else None,
                    ),
                )
                for s in SOLVERS
            ]
        ),
    )


def mesh_curves(f):
    if f == "ellipse":
        return [
            (label, records("phase5/sampled_results/runs.csv", "velocity", mode=k))
            for k, label in (
                ("ordinary", "Ordinary"),
                ("analytic", "Analytic normals"),
                ("raw192", "192 facets raw"),
                ("mesh192", "192 facets smooth"),
            )
        ]
    if f == "sphere_move":
        return [
            (
                f"{kind.capitalize()} / {op}",
                records(
                    "phase5/discretization_results/moving_sphere.csv",
                    "velocity",
                    kind=kind,
                    operator=op,
                ),
            )
            for kind, op in (
                ("ordinary", "adami"),
                ("analytic", "adami"),
                ("sampled", "adami"),
                ("sampled", "quadratic"),
            )
        ]
    geo = "sphere" if f == "sphere" else "ellipse"
    return [
        (
            f"{kind.capitalize()} / {op}",
            records(
                f"phase5/discretization_results/{geo}.csv",
                "residual",
                kind=kind,
                viscous_operator=op,
            ),
        )
        for kind, op in product(("analytic", "sampled"), ("adami", "quadratic"))
    ]


def convergence_page(page, title, note, panels, orders):
    cols = 2 if len(panels) == 4 else 3
    fig, axes = plt.subplots(2, cols, figsize=(12.8 if cols == 3 else 11.6, 8.5))
    fig.subplots_adjust(top=0.80, bottom=0.19, left=0.105, right=0.965, wspace=0.31, hspace=0.68)
    heading(fig, title, note)
    for ax, (field, name, series) in zip(axes.flat, panels):
        absolute = "absolute" in name or "(rad)" in name
        factor = 1 if absolute else 100
        spacing = (lambda n: 1 / (n - 1)) if field == "plate" else (lambda n: 1 / n)
        levels = sorted({n for _, rows in series for n, _ in rows})
        anchored = next(((n, e) for _, v in series for n, e in v if e > 1e-12), None)
        for i, (label, v) in enumerate(series):
            idx = [j for j, (_, e) in enumerate(v) if e > 1e-12]
            ps = []
            for (n, a), (m, b) in pairwise(v):
                p = (
                    math.log(a / b) / math.log(spacing(n) / spacing(m))
                    if min(a, b) > 1e-12
                    else None
                )
                ps.append(p)
                orders.append(
                    {
                        "page": page,
                        "panel": name,
                        "method": label,
                        "n": n,
                        "next_n": m,
                        "spacing": spacing(n),
                        "next_spacing": spacing(m),
                        "error": a,
                        "next_error": b,
                        "order": p,
                    }
                )
            tag = "roundoff" if not idx else "–" if ps[-1] is None else f"{ps[-1]:+.2f}"
            path = [(spacing(n), e * factor if e > 1e-12 else np.nan) for n, e in v]
            ax.loglog(
                *zip(*path),
                color=COLORS[i],
                marker=MARKS[i],
                ms=4,
                lw=1.5,
                label=f"{label} ({tag})",
                linestyle=("-", "--", ":", "-.")[i % 4],
            )
        if anchored:
            n, e = anchored
            x = [spacing(levels[0]), spacing(levels[-1])]
            ax.loglog(
                x,
                [factor * e * a / spacing(n) for a in x],
                color="#6c7d8b",
                ls=(0, (4, 4)),
                lw=1.2,
                label="First order · O(Δx)",
            )
        ax.set(
            title=name,
            xlabel="Grid spacing (labels give N)",
            ylabel="Error (%)"
            if not absolute
            else "Absolute error"
            if "(rad)" not in name
            else "Phase error (rad)",
        )
        ax.set_xticks([spacing(n) for n in levels], [f"{n}" for n in levels])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.invert_xaxis()
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.72)
        ax.tick_params(length=0, labelsize=8, colors=MUTED)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.23),
            ncol=1 if len(series) == 1 else 2,
            fontsize=7.1,
            frameon=False,
            columnspacing=0.8,
            handlelength=1.7,
        )
    fig.text(
        0.055,
        0.027,
        "Parentheses give the finest adjacent-grid order. Gray is the first-order guide. Refinement runs left to right.",
        color=MUTED,
        size=9,
    )
    return fig


def render(snapshots, dest):
    dest.mkdir(parents=True, exist_ok=True)
    flow_pages_ = list(flow_pages())
    convergence_pages_ = [
        (key, title, note, [(field, name, get(field)) for field, name in panels])
        for key, title, note, panels, get in convergence_pages()
    ]
    orders = []
    # Load and validate before writing the PDF, so an incomplete rerun cannot
    # replace the complete report with a partially written one.
    atlas = [
        (
            id_,
            title,
            note,
            [(path, name, snapshot(snapshots / f"{path}.csv")) for path, name in rows],
            component,
            rho0,
        )
        for id_, title, note, rows, component, rho0 in flow_pages_
    ]
    compared = [compare(key, rows) for key, _, _, rows, _, _ in atlas]
    settings_tables = [
        (i, page[1], result[-1]) for i, (page, result) in enumerate(zip(atlas, compared), 1)
    ]
    theme = {
        "font.size": 9.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titleweight": "bold",
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
    }
    with (
        matplotlib.rc_context(theme),
        PdfPages(
            dest / "accuracy_report.pdf",
            metadata={"Title": "Flow fields and resolution convergence", "CreationDate": None},
        ) as full,
        PdfPages(
            dest / "flow_atlas.pdf", metadata={"Title": "Flow-field atlas", "CreationDate": None}
        ) as flows,
        PdfPages(
            dest / "differences.pdf",
            metadata={"Title": "Differences from the reference flows", "CreationDate": None},
        ) as diffs,
        PdfPages(
            dest / "particle_atlas.pdf",
            metadata={"Title": "Particle flow fields", "CreationDate": None},
        ) as particles,
        PdfPages(
            dest / "method_settings.pdf",
            metadata={"Title": "Method settings", "CreationDate": None},
        ) as settings_pdf,
        PdfPages(
            dest / "resolution.pdf",
            metadata={"Title": "Resolution convergence", "CreationDate": None},
        ) as resolution,
    ):
        intro = cover(len(atlas), len(convergence_pages_))
        full.savefig(intro)
        plt.close(intro)
        for fig in method_pages(settings_tables):
            settings_pdf.savefig(fig)
            full.savefig(fig)
            plt.close(fig)

        def finish(fig, pdf, kind, number, length, *, include=True, png=None):
            fig.text(
                0.95, 0.949, f"{kind}  {number:02} / {length:02}", ha="right", size=9, color=MUTED
            )
            pdf.savefig(fig)
            if include:
                full.savefig(fig)
            if png:
                fig.savefig(dest / png, dpi=151)
            plt.close(fig)

        shortcuts = {
            "vortex_edac",
            "vortex_wcsph",
            "pressure_fixed_sum",
            "geometry_2d",
            "couette",
            "wave",
        }
        for i, (
            (key, title, note, rows, component, rho0),
            (x, y, fields, delta, ref, criterion, _),
        ) in enumerate(zip(atlas, compared), 1):
            args = (key, title, note, rows, component, rho0)
            finish(field_page(*args), particles, "PARTICLES", i, len(atlas), include=False)
            finish(
                grid_page(*args, x, y, fields, ref, criterion),
                flows,
                "INTERPOLATED",
                i,
                len(atlas),
                png=f"flow_{key}.png" if key in shortcuts else None,
            )
            finish(
                grid_page(*args, x, y, delta, ref, criterion, difference=True),
                diffs,
                "DIFFERENCE",
                i,
                len(atlas),
                png=f"difference_{key}.png" if key in shortcuts else None,
            )
        for i, (key, *item) in enumerate(convergence_pages_, 1):
            finish(
                convergence_page(key, *item, orders),
                resolution,
                "RESOLUTION",
                i,
                len(convergence_pages_),
                png=f"resolution_{key}.png",
            )
    methods = [row for _, _, rows in settings_tables for row in rows]
    with (dest / "method_settings_and_references.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=methods[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(methods)
    with (dest / "adjacent_orders.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=orders[0], lineterminator="\n")
        out.writeheader()
        out.writerows(orders)
    print(
        f"Rendered {len(atlas)} interpolated comparisons and difference pages, "
        f"{len(methods)} settings rows, and {len(orders)} resolution intervals."
    )


def cover(nflow, nresolution):
    fig = plt.figure(figsize=(11.6, 8.5))
    fig.text(
        0.07, 0.916, "TRIXIPARTICLES  /  VALIDATION REPORT", weight="bold", color="#007d71", size=13
    )
    fig.text(
        0.07, 0.731, "Flow fields and\nresolution convergence", weight="bold", size=39, color=INK
    )
    fig.text(
        0.07,
        0.686,
        "Planar and curved walls · acoustic and viscous flows · free surfaces and fluid–structure coupling",
        size=12,
        color=MUTED,
    )
    fig.add_artist(
        Line2D([0.07, 0.93], [0.628, 0.628], transform=fig.transFigure, color=GRID, lw=2)
    )
    sections = (
        (
            "01  FLOW ATLAS",
            f"Method settings first, then {nflow} comparisons of interpolated velocity, pressure\nand density. Each field page is followed by signed differences from its reference.",
        ),
        (
            "02  RESOLUTION",
            f"{nresolution} pages of error versus spacing. The gray guide is first order, O(Δx).\nNumbers in parentheses are measured slopes on the finest two grids.",
        ),
        (
            "HOW TO READ THE SLOPES",
            "A slope near +1 is locally consistent with first order; +2 is second order.\nFlat or rising errors flag a limit of the method, geometry or refinement path.",
        ),
    )
    for i, (head, text) in enumerate(sections):
        y = 0.566 - 0.145 * i
        fig.text(0.07, y, head, weight="bold", size=12, color="#007d71")
        fig.text(0.07, y - 0.069, text, size=13, color=INK, linespacing=1.5)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    render(args.snapshots, args.output)
