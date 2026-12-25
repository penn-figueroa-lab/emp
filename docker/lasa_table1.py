"""C5: Table I of the paper, three ways to learn P on the LASA handwriting data set.

Baseline P-QLF: dsopt_class._optimize_P_legacy (authors' code, CasADi and IPOPT).
GMM P-QLF:      dsopt_class._optimize_P (authors' code; clusters from the authors' DAMM).
Convex P-QLF:   Eq. 18 on all points. In the authors' file it is one line that is
                commented out; EveryPoint repeats the method with that line.
"""
import argparse
import contextlib
import io
import json
import multiprocessing
import os
import sys
import tempfile
import time

import casadi
import cvxpy as cp
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "docker")]

import free_solver  # noqa: E402
from src.se3_lpvds.src.lpvds.src.dsopt import dsopt_class as dsopt  # noqa: E402
from src.se3_lpvds.src.lpvds.src.lpvds_class import lpvds_class  # noqa: E402

NAMES = ["Angle", "BendedLine", "CShape", "DoubleBendedLine", "GShape", "heee", "JShape", "JShape_2", "Khamesh",
         "Leaf_1", "Leaf_2", "Line", "LShape", "NShape", "PShape", "RShape", "Saeghe", "Sharpc", "Sine", "Snake",
         "Spoon", "Sshape", "Trapezoid", "Worm", "WShape", "Zshape", "Multi_Models_1", "Multi_Models_2",
         "Multi_Models_3", "Multi_Models_4"]
METHODS = ("Baseline", "Convex", "GMM")
PAPER = {"single": {"Baseline": (0.332, 14.0), "Convex": (0.038, 11.1), "GMM": (0.007, 15.1)},
         "all": {"Baseline": (2.62, 14.9), "Convex": (0.24, 12.3), "GMM": (0.09, 15.4)}}
dsopt.ca = casadi  # the authors commented out this import


class EveryPoint(dsopt.dsopt_class):
    def _optimize_P(self):
        P = cp.Variable((self.N, self.N), symmetric=True)
        projections = cp.sum(cp.multiply(self.x_sh @ P, self.x_dot), axis=1)
        cp.Problem(cp.Minimize(cp.sum(cp.pos(projections))), [P >> 1e-3]).solve()
        self.P = P.value


@contextlib.contextmanager
def quiet():
    """Also hides what IPOPT writes from C++."""
    sys.stdout.flush()
    saved, null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        os.dup2(saved, 1)
        os.close(saved)
        os.close(null)


def load(name, which):
    import pyLasaDataset
    demos = getattr(pyLasaDataset.DataSet, name).demos
    x = np.vstack([demos[i].pos.T for i in which])
    xd = np.vstack([demos[i].vel.T for i in which])
    keep = np.linalg.norm(xd, axis=1) > 0
    return x[keep], xd[keep]


def cluster(x, xd, att, seed):
    """The authors' DAMM is random and now and then stops with an error; then the next seed is tried."""
    for crashes in range(10):
        np.random.seed(seed + 100000 * crashes)
        ds = lpvds_class(x, xd, att)
        ds.damm.rng = np.random.default_rng(seed + 100000 * crashes)
        start = time.perf_counter()
        try:
            ds._cluster()
        except (ValueError, np.linalg.LinAlgError):
            continue
        return ds, time.perf_counter() - start, crashes
    raise RuntimeError("DAMM failed with 10 seeds")


def job(spec):
    mode, name, repeat = spec
    seed = 1000 * NAMES.index(name) + repeat
    which = [np.random.RandomState(seed).randint(7)] if mode == "single" else range(7)
    row = {"mode": mode, "name": name, "repeat": repeat, "which": list(map(int, which))}
    with quiet():
        x, xd = load(name, which)
        att = np.zeros((1, 2))  # all LASA motions end at the origin
        ds, row["damm_s"], row["damm_crashes"] = cluster(x, xd, att, seed)
        row["K"] = int(ds.K)
        for method in METHODS:
            kind = EveryPoint if method == "Convex" else dsopt.dsopt_class
            opt = kind(x, xd, att, ds.gamma, ds.assignment_arr)
            start = time.perf_counter()
            opt._optimize_P_legacy() if method == "Baseline" else opt._optimize_P()
            seconds = time.perf_counter() - start
            moving = np.linalg.norm(x - att, axis=1) > 0
            v_dot = np.einsum("ij,jk,ik->i", xd, opt.P, x - att)[moving]
            eig = np.linalg.eigvalsh((opt.P + opt.P.T) / 2)
            row[method] = [seconds, 100 * float(np.mean(v_dot >= 0)), float(eig.min()), float(eig.max())]
    return row


def summary(rows):
    good = True
    for mode in ("single", "all"):
        part = [r for r in rows if r["mode"] == mode]
        if not part:
            continue
        mean = {m: np.mean([r[m] for r in part], axis=0) for m in METHODS}
        print(f"{mode}: {len(part)} runs, mean clusters {np.mean([r['K'] for r in part]):.1f}, "
              f"DAMM clustering {np.mean([r['damm_s'] for r in part]):.2f} s (not in the times below), "
              f"DAMM stopped with an error {sum(r['damm_crashes'] for r in part)} times")
        for m in METHODS:
            sec, vio = mean[m][:2]
            p_sec, p_vio = PAPER[mode][m]
            ratio, p_ratio = mean["Baseline"][0] / sec, PAPER[mode]["Baseline"][0] / p_sec
            fine = abs(vio - p_vio) <= 5 and ratio >= p_ratio / 2
            good &= bool(fine)
            print(f"  {m:8s} time {sec:.4f} s (paper {p_sec}), speed-up {ratio:.1f} (paper {p_ratio:.1f}), "
                  f"violation {vio:.1f} % (paper {p_vio}), "
                  f"smallest eig(P) {min(r[m][2] for r in part):.1e}: {'pass' if fine else 'FAIL'}")
    print(f"load: {os.getloadavg()}")
    print("C5 Table I:", "pass" if good else "FAIL")
    return 0 if good else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=10, help="random single trajectories per motion (paper: 10)")
    parser.add_argument("--no-all", action="store_true", help="skip the rows with all 7 trajectories")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--summary", metavar="FILE", help="only print the table of an earlier lasa_table1.jsonl")
    args = parser.parse_args()
    if args.summary:
        with open(args.summary, encoding="utf-8") as handle:
            return summary([json.loads(line) for line in handle])
    out = os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="emp_")
    specs = [("single", n, r) for n in NAMES for r in range(args.repeats)]
    specs += [] if args.no_all else [("all", n, 0) for n in NAMES]
    print("solver:", free_solver.SOLVER, "| load:", os.getloadavg(), "| runs:", len(specs), flush=True)
    job(specs[0])  # warm-up, not counted
    with multiprocessing.Pool(args.jobs) as pool:
        with open(os.path.join(out, "lasa_table1.jsonl"), "w", encoding="utf-8") as handle:
            rows = []
            for row in pool.imap_unordered(job, specs):
                rows.append(row)
                print(json.dumps(row), file=handle, flush=True)
    return summary(rows)


if __name__ == "__main__":
    sys.exit(main())
