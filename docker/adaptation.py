"""C2, C3, C4, C6: elastic update of the bundled model to new start and goal poses.

The code of main.ipynb in a loop; the checks are ours.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import time

import cvxpy as cp
import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "docker")]
os.chdir(ROOT)

import free_solver  # noqa: E402
from src.se3_elastic.elastic_ori_class import elastic_ori_class  # noqa: E402
from src.se3_elastic.elastic_pos_class import elastic_pos_class  # noqa: E402
from src.se3_lpvds.src.se3_class import se3_class  # noqa: E402
from src.se3_lpvds.src.util import load_tools, process_tools  # noqa: E402

TOL = 0.01          # position and orientation tolerance of the authors' se3_class
MAX_STEPS = 10000   # lpvds_class.max_iter


def load_demo(align=True):
    """Cell 1 of main.ipynb.

    The sign of the quaternions comes from Rotation.mean() and differs between
    platforms; the code tells q from -q. align gives them the sign of the bundled model.
    """
    p_raw, q_raw, t_raw, dt = load_tools.load_clfd_dataset(task_id=1, num_traj=1, sub_sample=1, duration=5)
    p_l, q_l, t_l = process_tools.pre_process(p_raw, q_raw, t_raw, opt="savgol")
    po_l, qo_l = process_tools.compute_output(p_l, q_l, t_l)
    p_in, q_in, _, _ = process_tools.rollout_list(p_l, q_l, po_l, qo_l)
    q_att = se3_class.load("models/se3_model.pkl").ori_ds.q_att
    if align and q_in[-1].as_quat() @ q_att.as_quat() < 0:
        q_in = [R.from_quat(-q.as_quat()) for q in q_in]
    return p_in, q_in, dt


class SolverClock:
    """Adds up the time that CVXPY reports for the solver itself."""

    def __init__(self):
        self.seconds, solve = 0.0, cp.Problem.solve

        def timed(problem, *args, **kwargs):
            value = solve(problem, *args, **kwargs)
            self.seconds += problem.solver_stats.solve_time or 0.0
            return value

        cp.Problem.solve = timed


def ori_path(qs):
    """Total rotation along a list of orientations, in rad."""
    return sum(angle(b, a) for a, b in zip(qs, qs[1:]))


def angle(a, b):
    return np.linalg.norm((a * b.inv()).as_rotvec())


def same_sign(q, ref):
    """The quaternion of q in the hemisphere of ref (the code tells q from -q)."""
    arr = q.as_quat()
    return R.from_quat(arr if arr @ ref.as_quat() >= 0 else -arr)


def adapt(se3, p_in, q_in, dt, p_start, p_goal, turn):
    """Cells 2 and 3 of main.ipynb; returns the references and the time of each part."""
    lin, ang = se3.logOut(write_json=False)
    k, n = lin["K"], lin["M"]
    ko, no = ang["K"], ang["M"]
    clock = [time.perf_counter()]
    pos = elastic_pos_class(lin["Prior"], np.array(lin["Mu"]).reshape(k, n),
                            np.array(lin["Sigma"]).reshape(k, n, n),
                            np.array(lin["x_0"]), np.array(lin["attractor"]))
    pos._geo_constr(x_start=p_start, x_end=p_goal, v_start=p_in[25] - p_in[0], v_end=p_in[-1] - p_in[-25])
    new_x, new_xd, _, gmm, _, _, att = pos.start_adapting(int(se3.M / 3.0), dt * 2)
    clock.append(time.perf_counter())
    new_x, new_xd, _ = se3.pos_ds.elasticUpdate(new_x, new_xd, gmm, att)
    clock.append(time.perf_counter())
    ori = elastic_ori_class(ang["Prior"], np.array(ang["Mu"]).reshape(2 * ko, no),
                            np.array(se3.ori_ds.gmm.Sigma_gt), np.array(ang["q_0"]), np.array(ang["att_ori"]))
    goal = same_sign(turn * q_in[-1], q_in[-1])
    before = same_sign(turn * q_in[-45], q_in[-45])
    ori._geo_constr(x_start=q_in[0], x_end=goal, v_start=(q_in[45], q_in[0]), v_end=(goal, before))
    _, new_q, new_q_out, _, gmm_o, _, _, att_o = ori.start_adapting(int(se3.M / 3.0), dt * 2)
    clock.append(time.perf_counter())
    solved = se3.ori_ds.elasticUpdate(new_q, new_q_out, gmm_o, att_o)
    clock.append(time.perf_counter())
    return new_x, att, new_q, att_o, goal, solved, np.diff(clock)


def resample(x, n=200):
    s = np.insert(np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1)), 0, 0.0)
    return np.column_stack([np.interp(np.linspace(0, s[-1], n), s, c) for c in x.T]), s[-1]


def shape_error(x, demo):
    """RMS distance after the best similarity transform of x, over the path length of the demo."""
    (a, _), (b, length) = resample(x), resample(demo)
    a0, b0 = a - a.mean(0), b - b.mean(0)
    u, s, vt = np.linalg.svd(b0.T @ a0)
    d = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    rot, scale = u @ np.diag(d) @ vt, (s * d).sum() / (a0 ** 2).sum()
    return np.sqrt(((scale * a0 @ rot.T - b0) ** 2).sum(1).mean()) / length


def roll_ori(ori, q, att, dt):
    for step in range(MAX_STEPS + 1):
        if angle(q, att) <= TOL:
            return step, True
        q = ori._step(q, dt)[0]
    return MAX_STEPS, False


def one_case(seed, p_in, q_in, dt, clock):
    rng = np.random.RandomState(seed)
    p_start, p_goal = p_in[0] + 5 * rng.randn(3), p_in[-1] + 5 * rng.randn(3)
    axis = rng.randn(3)
    turn = R.from_rotvec(axis / np.linalg.norm(axis) * np.radians(rng.uniform(0, 45)))
    se3 = se3_class.load("models/se3_model.pkl")
    clock.seconds = 0.0
    new_x, att, new_q, att_o, goal, solved, times = adapt(se3, p_in, q_in, dt, p_start, p_goal, turn)
    pos, ori = se3.pos_ds, se3.ori_ds
    lyap = pos.ds_opt.P
    row = {"seed": seed, "ori_solved": bool(solved), "ms": (1000 * times).tolist(), "solver_ms": 1000 * clock.seconds,
           "ori_path": ori_path(new_q),
           "p_start_err": np.linalg.norm(new_x[0] - p_start), "p_goal_err": np.linalg.norm(new_x[-1] - p_goal),
           "q_start_err": angle(new_q[0], q_in[0]), "q_goal_err": angle(new_q[-1], goal),
           "turn_deg": np.degrees(np.linalg.norm(turn.as_rotvec())),
           "min_eig_P": np.linalg.eigvalsh(lyap).min(),
           "max_eig_Q": max(np.linalg.eigvalsh(a.T @ lyap + lyap @ a).max() for a in pos.A),
           "max_eig_ori": max(np.linalg.eigvalsh((a + a.T) / 2).max() for a in ori.A_ori),
           "shape": shape_error(new_x, p_in),
           "shape_line": shape_error(np.linspace(p_start, p_goal, 200), p_in)}
    for name, start in (("on", new_x[0]), ("off", new_x[0] + 10 * rng.randn(3))):
        path, _ = pos.sim(start.reshape(1, -1), dt=dt)
        diff = path - att
        value = np.einsum("ij,jk,ik->i", diff, lyap, diff)
        row[f"{name}_steps"] = len(path) - 1
        row[f"{name}_converged"] = bool(np.linalg.norm(path[-1] - p_goal) <= TOL + row["p_goal_err"])
        row[f"{name}_final"] = np.linalg.norm(diff[-1])
        row[f"{name}_V_down"] = float(np.mean(np.diff(value) < 0))
    row["ori_steps"], row["ori_converged"] = roll_ori(ori, new_q[0], att_o, dt)
    return {key: (float(v) if isinstance(v, np.floating) else v) for key, v in row.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=50)
    parser.add_argument("--raw-sign", action="store_true", help="leave the quaternion signs as the code gives them")
    args = parser.parse_args()
    out = os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="emp_")
    print("solver:", free_solver.SOLVER, "| load:", os.getloadavg())
    p_in, q_in, dt = load_demo(align=not args.raw_sign)
    clock = SolverClock()
    rows = []
    for seed in range(args.cases):
        with contextlib.redirect_stdout(io.StringIO()):
            rows.append(one_case(seed, p_in, q_in, dt, clock))
    with open(os.path.join(out, "adaptation_raw_sign.json" if args.raw_sign else "adaptation.json"), "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=1)

    def col(name):
        return np.array([r[name] for r in rows])

    length = resample(p_in)[1]
    extent = np.linalg.norm(p_in.max(0) - p_in.min(0))
    total = col("ms").sum(1)
    print(f"demonstration: {len(p_in)} points, path {length:.1f}, extent {extent:.1f}, dt {dt}")
    print("largest error of the reference: start {:.2e}, goal {:.2e}, orientation start {:.2e} rad, goal {:.2e} rad".format(
        *(col(c).max() for c in ("p_start_err", "p_goal_err", "q_start_err", "q_goal_err"))))
    print("converged: position {}/{n}, off-trajectory start {}/{n}, orientation {}/{n}".format(
        col("on_converged").sum(), col("off_converged").sum(), col("ori_converged").sum(), n=len(rows)))
    print("steps (median, max): position {:.0f}, {}; off {:.0f}, {}; orientation {:.0f}, {}".format(
        *(f(col(c)) for c in ("on_steps", "off_steps", "ori_steps") for f in (np.median, np.max))))
    print("orientation problem solved in {}/{}".format(col("ori_solved").sum(), len(rows)))
    print("smallest eig(P) {:.2e}, largest eig(A'P+PA) {:.2e}, largest eig(sym A_ori) {:.2e}".format(
        col("min_eig_P").min(), col("max_eig_Q").max(), col("max_eig_ori").max()))
    v_down = np.minimum(col("on_V_down"), col("off_V_down"))
    print(f"V falls in at least {100 * v_down.min():.2f} % of the steps of every rollout")
    print("shape error (median, max): adapted {:.4f}, {:.4f}; straight line {:.4f}, {:.4f}".format(
        *(f(col(c)) for c in ("shape", "shape_line") for f in (np.median, np.max))))
    print("rotation along the orientation reference (rad): demonstration {:.2f}, adapted median {:.2f}, max {:.2f}".format(
        ori_path(q_in), np.median(col("ori_path")), col("ori_path").max()))
    print("time of the parts (median, ms): position edit {:.1f}, position P and A {:.1f}, orientation edit {:.1f}, "
          "orientation A (both covers) {:.1f}".format(*np.median(col("ms"), axis=0)))
    print(f"one complete update: median {np.median(total):.1f} ms, min {total.min():.1f}, max {total.max():.1f} "
          f"({1000 / np.median(total):.1f} Hz; paper: about 30 Hz), "
          f"of which inside the solver {np.median(col('solver_ms')):.1f} ms | load {os.getloadavg()}")
    need = 0.95 * len(rows)
    ends = (max(col("p_start_err").max(), col("p_goal_err").max()) <= 0.01 * extent
            and max(col("q_start_err").max(), col("q_goal_err").max()) <= 0.02)
    results = {
        "C2 adaptation and convergence": ends and min(col("on_converged").sum(), col("off_converged").sum(),
                                                      col("ori_converged").sum()) >= need,
        "C3 stability conditions": (col("min_eig_P").min() > 0 and col("max_eig_Q").max() < 0
                                    and col("max_eig_ori").max() <= 1e-6 and v_down.min() >= 0.99),
        "C4 shape": np.median(col("shape")) <= min(0.05, np.median(col("shape_line"))),
        "C6 about 30 Hz (<= 33 ms)": np.median(total) <= 33}
    for name, good in results.items():
        print(f"{name}: {'pass' if good else 'FAIL'}")
    if os.environ.get("STRICT") != "1":  # the update rate depends on the computer: printed, not in the exit code
        results = {name: good for name, good in results.items() if not name.startswith("C6")}
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
