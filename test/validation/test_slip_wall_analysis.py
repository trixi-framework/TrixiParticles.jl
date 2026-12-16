import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validation" / "slip_wall_2d"))
import analyze_study as study

METHOD = ("edac", "summation", "gradient", "0")


def case(n, steps=20, seconds=1.0):
    job = {
        "n": n,
        "t_end": "0.1",
        "n_intervals": "10",
        "h": str(2.5 / n),
        "geometry": "wall",
        "nu": "0.01",
        "c": "10.0",
        "alpha": "0.5",
        "delta": "0.1",
        "shepard": "true",
        "dt_factor": "1",
        "tol_factor": "1",
    }
    return {
        "job": job,
        "folder": "case",
        "solve": {"naccept": steps, "solve_seconds": seconds},
        "status": "ok",
        "clearance": 0.2,
        "metrics": {study.FORCE: 40 / n**2, study.NORMAL: 0.5 / n, study.PRESSURE: 1 / n},
    }


class AnalysisTests(unittest.TestCase):
    def test_selective_fine_run_preserves_primary_fit(self):
        grids = {n: case(n) for n in (16, 32, 64, 128, 256)}
        _, fits, _ = study.convergence({("core", METHOD, 0): grids})
        self.assertEqual({(r["first_n"], r["last_n"]) for r in fits}, {(32, 128), (64, 256)})

    def test_time_gate_and_failed_grid(self):
        base = {n: case(n) for n in (32, 64, 128)}
        tight = {n: case(n, steps=40) for n in (64, 128)}
        series = {("core", METHOD, 0): base, ("tight", METHOD, 0): tight}

        def metric(name):
            return next(
                r
                for r in study.convergence(series)[1]
                if r["protocol"] == "core" and r["metric"] == name
            )

        self.assertAlmostEqual(metric("force_native")["fit_dx"], 2)
        self.assertEqual(metric("normal")["status"], "resolved")
        tight[128]["metrics"][study.NORMAL] *= 2
        self.assertEqual(metric("normal")["status"], "time_unresolved")
        del tight[128]
        self.assertEqual(metric("normal")["status"], "time_unchecked")
        base[64]["metrics"].clear()
        self.assertIsNone(metric("normal")["fit_dx"])
        self.assertIsNone(study.slope(0.0, 0.0, 2))
        self.assertLess(study.slope(0.1, 0.2, 2), 0)

    def test_cost_requires_complete_matched_samples(self):
        base = {n: case(n) for n in (32, 64)}
        series = {("core", METHOD, 0): base}
        for rep in (1, 2, 3):
            series["benchmark", METHOD, rep] = {
                32: case(32, seconds=rep),
                64: case(64, seconds=rep + 2),
            }

        def best():
            return study.performance(series)[3][0]

        self.assertEqual((best()["n"], best()["seconds"]), (32, 2))
        series["benchmark", METHOD, 3][32]["metrics"][study.NORMAL] = 0.021
        self.assertEqual(best()["n"], 64)
        series["benchmark", METHOD, 3][32]["status"] = "failed"
        self.assertEqual(best()["n"], 64)
        base[64]["metrics"][study.NORMAL] = 0.021
        self.assertEqual(best()["status"], "unmet_on_timed_grids")
        series["benchmark", METHOD, 2][64]["job"]["t_end"] = "0.01"
        with self.assertRaises(ValueError):
            best()


if __name__ == "__main__":
    unittest.main()
