"""Per-method settings, reference selection and common-grid field comparisons."""

import csv
import math
from functools import cache
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay, cKDTree

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("speed", "ux", "uy", "pressure", "rho")


@cache
def archived(source):
    with (ROOT / source).open(newline="") as f:
        return list(csv.DictReader(f))


def score(source, field, n, **match):
    (row,) = [
        r
        for r in archived(source)
        if int(r["n"]) == n
        and r.get("tight", "false").lower() == "false"
        and all(r[k] == v for k, v in match.items())
    ]
    return abs(float(row[field]))


def settings(page, identifier):
    """Return shared and row-specific settings used by the Julia snapshot drivers."""
    tag = identifier.split("_")
    solver = next((s.upper() for s in tag if s in ("edac", "wcsph")), "EDAC")
    if page.startswith("pressure_"):
        solver = "WCSPH"
    out = {
        "solver": solver,
        "density": "Continuity",
        "fluid_correction": "Gradient",
        "dummy_correction": "None",
        "h_over_dx": 2.5,
        "sound_speed": 10,
        "viscosity": "Adami ν=0.01",
        "diffusion": "Off",
        "shifting": "Off",
        "wall": "Ordinary Adami dummies",
        "pressure": "Adami",
        "kernel": "Wendland C6",
        "boundary": boundary_label(page, identifier).replace("\n", "; "),
    }

    def standard_diffusion(scale=1):
        return (
            f"EDAC α={0.5 * scale:g}"
            if solver == "EDAC"
            else f"Molteni–Colagrossi δ={0.1 * scale:g}"
        )

    if page.startswith(("vortex_", "mach_", "pressure_", "geometry_")):
        out.update(diffusion=standard_diffusion(), shifting="Sun 2019")
    if page.startswith("vortex_"):
        out.update(fluid_correction=tag[-1].capitalize(), dummy_correction=tag[-1].capitalize())
        if tag[-2] == "summation":
            out["density"] = "Summation + Shepard"
            if solver == "WCSPH":
                out["diffusion"] = "Off"
    elif page.startswith("mach_"):
        c = int(tag[-1])
        out.update(
            sound_speed=c,
            diffusion=standard_diffusion(10 / c),
            shifting=f"Sun factor={1 / c:g}",
            wall="Periodic; no dummies"
            if tag[2] == "periodic"
            else "Planar viscous + compression images",
        )
        if tag[2] == "periodic":
            out.update(dummy_correction="—", pressure="—")
    elif page.startswith("pressure_"):
        out["wall"] = "Planar viscous images"
        if identifier == "recon_continuity_adami":
            out["wall"] += " + reflected continuity"
        else:
            out.update(density="Fixed-mass summation + Shepard", diffusion="Off")
            if identifier == "recon_dynamic":
                out["density"] = "Dynamic dummy mass + Shepard"
            elif "reflected_sum" in identifier:
                out["density"] = "Reflected summation + Shepard"
            out["pressure"] = {
                "adami": "Adami",
                "affine": "Direct affine",
                "marrone": "Marrone",
            }.get(tag[-1], "Adami")
    elif page.startswith("geometry_"):
        out.update(
            h_over_dx=2.5 if page == "geometry_2d" else 1.6,
            wall="Aligned PlanarFreeSlip" if tag[-1] == "planar" else "45° ParallelPlanes",
        )
        out["wall"] += "; viscous + compression images"
    elif page in ("disk", "swirl"):
        out["h_over_dx"] = 2.0
        if tag[1] == "geometry":
            out["wall"] = "Analytic radial viscous + compression images"
        if tag[-1] == "true":
            out["pressure"] = "Adami + centrifugal"
    elif page == "ellipse":
        geometry = {
            "analytic": "Analytic ellipse",
            "raw": "192 facets, raw normals",
            "smooth": "192 facets, vertex normals",
        }
        out.update(h_over_dx=2.0, viscosity="Off", wall=geometry[tag[-1]] + "; compression images")
    elif page == "sphere":
        out["h_over_dx"] = 1.6
        if tag[-1] != "ordinary":
            out["viscosity"] = "Quadratic ν=0.01"
            out["wall"] = (
                "Analytic sphere" if tag[-1] == "analytic" else "Sampled sphere; curvature enabled"
            ) + "; viscous + compression images"
    elif page in ("acoustic", "cavity"):
        out["viscosity"] = "Off"
        frame = "Translating planes" if page == "cavity" else "Stationary planes"
        out["wall"] = frame + (
            "; compression images" if tag[-1] == "geometry" else "; ordinary dummies"
        )
    elif page == "stokes":
        out["viscosity"] = "Adami ν=0.1"
        out["wall"] = {
            "adami": "Adami no-slip dummies",
            "image": "NoSlip viscous + compression images",
            "zero": "Zero wall viscosity",
        }[tag[-1]]
    elif page == "couette":
        out["h_over_dx"] = 2.0
        if identifier.startswith("couette_image"):
            out["wall"] = "Rotating NoSlip radial images + compression"
        else:
            out["wall"] = "Rotating dummies; " + (
                "Adami shear" if tag[-1] == "adami" else "zero wall viscosity"
            )
        if identifier == "couette_image_pressure":
            out["pressure"] = "Adami + centrifugal"
    elif page in ("surface", "wave"):
        out.update(
            viscosity="Monaghan α=0.02, β=0",
            diffusion=standard_diffusion(),
            wall="Adami bottom; open free surface",
            dummy_correction="Inherited",
        )
        if solver == "WCSPH":
            out["pressure"] = "Adami + Cole pressure clipping"
    elif page == "rigid":
        out.update(
            h_over_dx=2.0, diffusion="EDAC α=0.1", wall="Adami vessel; viscous rigid disk (ρ=1.2)"
        )
    elif page == "plate":
        out.update(
            h_over_dx="√2",
            sound_speed=50,
            fluid_correction="Mixed",
            dummy_correction="Mixed",
            viscosity="Default (none)",
            diffusion=standard_diffusion(),
            wall="Adami vessel and split-integrated TLSPH plate",
            kernel="Wendland C2",
        )
    if out["solver"] == "WCSPH":
        out["pressure_model"] = f"Cole EOS (exponent {7 if page == 'plate' else 1})"
    else:
        out["pressure_model"] = "Evolved EDAC pressure"
    return out


def boundary_label(page, identifier):
    tail = identifier.rsplit("_", 1)[-1]
    if page.startswith(("vortex_", "mach_", "pressure_")):
        if "_periodic_" in identifier:
            return "Periodic x and y\nNo solid walls"
        return "Stationary free slip at y=0, 1\nPeriodic x"
    if page.startswith("geometry_"):
        kind = "45°" if tail == "rotated" else "Aligned"
        return f"{kind} stationary free slip\nTangential periodicity"
    if page in ("disk", "sphere", "ellipse", "swirl"):
        boundary = {
            "disk": "Circular wall",
            "swirl": "Inner and outer circles",
            "ellipse": "Elliptical wall",
            "sphere": "Spherical wall",
        }[page]
        condition = (
            "Stationary, no wall viscosity"
            if "ordinary" in identifier
            else (
                "Stationary, inviscid reflection"
                if page == "ellipse"
                else "Stationary free-slip images"
            )
        )
        return f"{boundary}\n{condition}"
    if page in ("acoustic", "cavity"):
        motion = "Translating" if page == "cavity" else "Stationary"
        return f"{motion} inviscid walls\nPeriodic x"
    if page == "stokes":
        label = "No wall viscosity (control)" if tail == "zero" else "Stationary no slip at y=0, 1"
        return f"{label}\nPeriodic x"
    if page == "couette":
        label = "No wall viscosity (control)" if tail == "zero" else "Rotating no-slip cylinders"
        return f"{label}\nΩᵢ=0.6, Ωₒ=0.1"
    if page in ("surface", "wave"):
        return "Open free surface, fixed bottom\nPeriodic x"
    if page == "rigid":
        return "Moving rigid disk, fixed y-walls\nPeriodic x"
    if page == "plate":
        return "Clamped elastic plate below fluid\nStationary sides, open top"
    raise ValueError(f"missing physical boundary description for {page}")


def velocity_error(data, *, motion=None):
    x, y = data["x"], data["y"]
    t = data["time"]
    if motion is None:
        scale = np.exp(-8 * np.pi**2 * 0.01 * t)
        u = scale * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y)
        v = -scale * np.cos(2 * np.pi * x) * np.sin(2 * np.pi * y)
    elif not motion:
        u, v = 0, 0.002 * np.sin(np.pi * y) * np.sin(10 * np.pi * t)
    else:
        # Phase 5 linear-acoustic solution in the uniformly translating frame.
        a, omega = 0.02, 4 * np.pi
        y = y - a * (1 - np.cos(omega * t)) / omega**2
        v = np.full(len(y), a * np.sin(omega * t) / omega)
        for k in range(1, 64, 2):
            acoustic = 10 * k * np.pi
            b = 4 * a / (k * np.pi) / (acoustic**2 - omega**2)
            v += (
                b
                * (omega * np.sin(omega * t) - acoustic * np.sin(acoustic * t))
                * np.sin(k * np.pi * y)
            )
        u = 0
    return float(np.sqrt(np.mean((data["ux"] - u) ** 2 + (data["uy"] - v) ** 2)))


def rank(page, identifier, data):
    """Smaller score is better; all fields on a page use the same winner."""
    n = data["n"]
    if page.startswith("vortex_"):
        return velocity_error(data), "Snapshot velocity RMS vs exact vortex", "analytical"
    if page in ("acoustic", "cavity"):
        return (
            velocity_error(data, motion=page == "cavity"),
            "Snapshot velocity RMS vs linear acoustics",
            "analytical",
        )

    if page.startswith("mach_"):
        _, solver, geom, c = identifier.split("_")
        value = score(
            "phase4/results/metrics.csv",
            "time_rms",
            n,
            solver=solver,
            geometry=geom,
            region="whole",
            metric="velocity",
            end_time="0.1",
            seed="0",
            variant="fixed" if c == "10" else "matched_shift",
        )
    elif page.startswith("pressure_"):
        method = {"recon_dynamic": "dynamic", "recon_continuity_adami": "continuity"}.get(
            identifier
        )
        if method:
            value = score("phase3/moving.csv", "velocity", n, phase="moving", mode=method)
        else:
            density, method = identifier.removeprefix("recon_").rsplit("_", 1)
            value = score(
                "phase3/extrapolation/moving.csv",
                "velocity",
                n,
                phase="moving",
                density=density,
                mode=method,
            )
    elif page.startswith("geometry_"):
        _, dim, kind = identifier.split("_")
        value = score(
            "phase5/results/runs.csv",
            "velocity",
            n,
            case="vortex",
            c="10.0",
            solver="edac",
            dim=dim,
            kind=kind,
        )
    elif page in ("disk", "swirl"):
        _, kind, centrifugal = identifier.split("_")
        swirl = str(page == "swirl").lower()
        if kind == "ordinary":
            value = score(
                "phase5/results/runs.csv",
                "velocity",
                n,
                swirl=swirl,
                kind=kind,
                case="disk" if page == "disk" else "couette",
            )
        else:
            value = score(
                "phase5/discretization_results/swirl.csv",
                "velocity",
                n,
                swirl=swirl,
                viscous_operator="adami",
                curvature_pressure=centrifugal,
            )
    elif page == "ellipse":
        mode = {"analytic": "analytic", "raw": "raw192", "smooth": "mesh192"}[
            identifier.split("_")[-1]
        ]
        value = score("phase5/sampled_results/runs.csv", "velocity", n, mode=mode)
    elif page == "sphere":
        kind = identifier.split("_")[-1]
        value = score(
            "phase5/discretization_results/moving_sphere.csv",
            "velocity",
            n,
            kind=kind,
            operator="adami" if kind == "ordinary" else "quadratic",
        )
    elif page == "stokes":
        value = score(
            "phase6/results/stokes.csv", "velocity", n, solver="edac", kind=identifier[7:]
        )
    elif page == "couette":
        value = score("phase6/results/couette.csv", "velocity", n, kind=identifier[8:])
    else:
        f = {
            "wave": "max_error",
            "surface": "max_surface_pressure",
            "plate": "final_pressure_error",
        }
        labels = {
            "wave": "First-crest history error",
            "surface": "Peak surface-band pressure error",
            "plate": "Final fluid pressure error",
        }
        if page == "rigid":
            return 1 / n, "Finest displayed rigid grid (no exact field)", "resolution"
        match = {"solver": identifier.rsplit("_", 1)[-1]}
        if page == "plate":
            match.update(reversed="false", t_end="0.01")
        return score(f"phase6/results/{page}.csv", f[page], n, **match), labels[page], "archived"
    return value, "Archived velocity time-RMS vs reference", "archived"


def align(identifier, data):
    """Compare a rotated channel in the same frame as the aligned run."""
    if identifier != "geometry_2_rotated":
        return data
    c = 1 / np.sqrt(2)
    return {
        **data,
        "x": c * (data["x"] + data["y"]),
        "y": c * (data["y"] - data["x"]),
        "ux": c * (data["ux"] + data["uy"]),
        "uy": c * (data["uy"] - data["ux"]),
    }


def query_grid(fields, size=240):
    points = np.concatenate([np.c_[r["x"], r["y"]] for r in fields])
    solids = np.concatenate([r["solid"] for r in fields])
    lo, hi = np.vstack((points, solids)).min(axis=0), np.vstack((points, solids)).max(axis=0)
    span = hi - lo
    nx, ny = np.maximum(40, np.ceil(size * span / max(span)).astype(int))
    pad = 0.025 * max(span)
    x = np.linspace(lo[0] - pad, hi[0] + pad, nx)
    y = np.linspace(lo[1] - pad, hi[1] + pad, ny)
    xx, yy = np.meshgrid(x, y)
    return x, y, np.c_[xx.ravel(), yy.ravel()]


def interpolate(data, xy, shape, page):
    """Piecewise linear interpolation; mask hull boundaries and unsupported long edges."""
    points = np.c_[data["x"], data["y"]]
    tree = cKDTree(points)
    # Fourth distinct neighbors give a representative spacing even in polar and sliced clouds.
    scale = np.median(tree.query(points, k=5)[0][:, -1])
    if not scale > 0:
        raise ValueError("could not measure particle spacing")
    tri = Delaunay(points)
    simplices = tri.find_simplex(xy)
    valid = simplices >= 0
    nodes = tri.simplices[simplices[valid]]
    edges = points[nodes] - points[np.roll(nodes, 1, axis=1)]
    valid[valid] = np.linalg.norm(edges, axis=2).max(axis=1) <= 2.3 * scale
    radius = np.linalg.norm(xy, axis=1)
    if page in ("swirl", "couette"):
        valid &= (radius >= 0.5) & (radius <= 1)
    elif page in ("disk", "sphere"):
        valid &= radius <= 1
    elif page == "ellipse":
        valid &= xy[:, 0] ** 2 + (xy[:, 1] / 0.75) ** 2 <= 1
    if len(data["solid"]) > 2:
        # Show the solid dots separately. A global hull for the complex moving
        # plate would mask fluid, so only reject grid points occupied by solid particles.
        valid &= cKDTree(data["solid"]).query(xy)[0] > 0.45 * scale
    out = {}
    transforms = tri.transform[simplices[valid]]
    b = np.einsum("ijk,ik->ij", transforms[:, :2], xy[valid] - transforms[:, 2])
    w = np.c_[b, 1 - b.sum(axis=1)]
    for f in FIELDS:
        values = np.full(len(xy), np.nan)
        values[valid] = np.einsum("ij,ij->i", w, data[f][tri.simplices[simplices[valid]]])
        out[f] = values.reshape(shape)
    return out


def compare(page, cases):
    """Return interpolated fields, signed differences and auditable reference metadata."""
    # Keep one gauged scalar per source. Never shift pressure after subtraction.
    cases = [(identifier, label, align(identifier, data)) for identifier, label, data in cases]
    x, y, xy = query_grid([data for _, _, data in cases])
    grids = [interpolate(data, xy, (len(y), len(x)), page) for _, _, data in cases]
    ranking = [rank(page, identifier, data) for identifier, _, data in cases]
    winner = min(range(len(cases)), key=lambda i: (ranking[i][0], i))
    if not all(math.isfinite(r[0]) for r in ranking):
        raise ValueError(f"nonfinite ranking for {page}")
    ref_id, ref_label, _ = cases[winner]
    details, differences = [], []
    for (identifier, label, data), grid, (value, criterion, source) in zip(cases, grids, ranking):
        diff = {f: grid[f] - grids[winner][f] for f in FIELDS}
        if not np.isfinite(diff["rho"]).any():
            raise ValueError(f"no common fluid support for {identifier} vs. {ref_id}")
        differences.append(diff)
        mask = np.isfinite(diff["rho"])
        if identifier == ref_id and any(np.any(a[mask] != 0) for a in diff.values()):
            raise ValueError(f"nonzero reference difference for {identifier}")
        details.append(
            {
                "case_page": page,
                "snapshot": identifier,
                "method": label,
                "n": data["n"],
                "time": data["time"],
                **settings(page, identifier),
                "reference": ref_id,
                "criterion": criterion,
                "score_source": source,
                "score": value,
                "common_grid_cells": int(mask.sum()),
                **{
                    f + "_difference_rms": float(np.sqrt(np.mean(a[mask] ** 2)))
                    for f, a in diff.items()
                },
            }
        )
    return x, y, grids, differences, ref_label, ranking[winner][1], details
