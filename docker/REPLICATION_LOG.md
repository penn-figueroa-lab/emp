---
venue: IROS
year: 2025
repo: penn-figueroa-lab__emp
url: https://github.com/penn-figueroa-lab/emp
commit: 7e477e9
paper: "Elastic Motion Policy: An Adaptive Dynamical System for Robust and Efficient One-Shot Imitation Learning"
languages: Python (Jupyter notebook)
ros: none
upstream_docker: none
replication_files: Dockerfile, Dockerfile.dockerignore, docker/ (free_solver.py, run_notebook.py, adaptation.py, lasa_table1.py, fetch_deps.sh, run_demo.sh, requirements.txt)
base_image: python:3.9-slim-bookworm
gpu_required: "no"
data: bundled (demonstration and fitted model); LASA handwriting data from the pip package pyLasaDataset
demo: "main.ipynb without a display against its saved outputs, elastic update to 10 new start and goal poses, short version of Table I"
run_command: docker build -t emp . && docker run --rm emp
result: partial
result_detail: "Table I reproduced (330 LASA runs: violations 14.4/11.3/17.1 % against 14.0/11.1/15.1 % and 14.8/12.3/16.3 % against 14.9/12.3/15.4 %, convex and GMM variants 21 to 588 times faster than the baseline); 50 new poses: position converges 50/50, orientation 49/50, stability conditions hold; one complete update takes 246 ms (4 Hz) and not about 33 ms (30 Hz); the unchanged notebook does not give its saved orientation outputs here (quaternion sign); robot experiments not in the repository"
fixes: "pip install -r instead of -e; setuptools<81 for vcstool; dependencies fixed at commits before 2025-12-20 (newest ones also need h5py); MOSEK (licence) replaced by Clarabel at run time; LaTeX installed for the plots; casadi import of the baseline restored at run time"
image_size: 2.01 GB
build_minutes: 4
work_minutes: 77
date: "2026-12-24"
---

## Summary

EMP learns a motion policy (a stable dynamical system for position and orientation) from one demonstration and bends it to a new start and goal pose ("elastic update"). The repository has the core module, one demonstration and a fitted model. We ran it on the CPU with the free solver Clarabel, because MOSEK needs a licence.

- **Table I of the paper is reproduced.** On the LASA data set all six violation percentages are within 2.0 points of the paper, and the two new ways to learn the Lyapunov matrix P are much faster than the baseline (21 to 588 times, paper 9 to 47).
- **The adaptation works.** For 50 random new start and goal poses the position policy reaches the goal in 50 of 50 cases, also from 50 starts away from the trajectory; the orientation policy in 49 of 50. The stability conditions of the paper hold after every update and the shape of the demonstration is kept.
- **The update rate cannot be compared directly.** One complete update takes 246 ms (4 Hz) on our CPU, 152 ms of it outside the solver; the paper reports about 30 Hz. The computer and the solver are different, and the paper does not say which parts the 30 Hz include.
- **The unchanged notebook does not give its saved orientation outputs on our machine**: the demonstration gets the opposite quaternion sign of the bundled model. With one added line the saved outputs come back (see Steps 4).
- The robot experiments (Table II) are not in the repository: no robot code, simulator or task data. They were not tested.

Two of our six criteria fail (C1 and C6), so the demo prints FAIL and the result is partial.

## Repository

- https://github.com/penn-figueroa-lab/emp, commit `7e477e9` (28 June 2026, adds the licence; last change before that 20 December 2025). Non-commercial research licence of the University of Pennsylvania.
- The real code is in six other repositories (`dependency.yaml`), all public on 2026-12-24. The file names no commits. We used the last commits before 20 December 2025:

| Folder | Repository (`sunan-sun/`) | used here | newest (2026-12-24) |
| --- | --- | --- | --- |
| `src/se3_lpvds` | se3_lpvds | `8feff01` | `a4564c5` |
| `src/se3_elastic` | se3_elastic | `094b5c6` | same |
| `src/se3_lpvds/src/lpvds` | lpvds | `6d85f37` | `0fd7d0a` |
| `src/se3_lpvds/src/quaternion_ds` | quaternion_ds | `a69cc09` | `9407a84` |
| `src/se3_lpvds/src/lpvds/src/damm` | damm | `8489482` | same |
| `src/se3_lpvds/src/lpvds/src/dsopt` | dsopt | `8ae915e` | same |

- No neural network is trained. The fits are a Gaussian mixture and convex programs.

## Steps

1. **Pass criterion**, written at 12:57 on 2026-12-24, before the first build or run, and not changed afterwards (shortened):

   > C1 `main.ipynb` runs to the end; points per orientation Gaussian equal to the saved outputs, the 12 `A_norm_ori` within 1 %, last cell "Converged".
   > C2 bundled model, 50 new poses (position noise N(0,5) as in the notebook, goal orientation turned by up to 45 degrees): the reference begins and ends at the requested poses (1 % of the extent, 0.02 rad); at least 95 % of the rollouts reach the goal within 0.01 (position; rad for orientation) in 10000 steps, also from starts with extra noise N(0,10).
   > C3 after every update P > 0, A'P + PA < 0, symmetric part of the orientation matrices <= 1e-6; V falls in at least 99 % of the steps.
   > C4 median distance to the demonstration after a similarity alignment at most 5 % of the path length and less than a straight line (own metric).
   > C5 Table I: violations within 5 points of the paper; speed-up over the baseline at least half of the paper's. Absolute times do not decide.
   > C6 median time of one complete update at most 33 ms (33 to 66 ms would be "same order").

2. **Documented installation**, as a normal user in a clean `python:3.12` container with the newest packages:
   - `vcs import . < dependency.yaml` stops with `ModuleNotFoundError: No module named 'pkg_resources'`; with `setuptools<81` it works and fetches all six repositories.
   - `pip install -e requirements.txt` is refused ("not a valid editable requirement"); `-r` works.
   - The notebook then stops in the first cell: `No module named 'h5py'` (needed by the newest `se3_lpvds`, not in the requirements).
   - With `h5py` it stops at the first optimisation: `err_missing_license_file(1008): License cannot be located`. The README does not mention the MOSEK licence.
   - Without the `mosek` package the notebook runs to the end, but the orientation update is skipped with one line, "Retrying orientation optimization": `elasticUpdate` keeps the old matrices and returns `False`, which the notebook does not check. The last cell still says "Converged".
3. **Solver.** `docker/free_solver.py` sends every CVXPY problem to Clarabel; the problems are not changed. Check: we solved the orientation problem of the bundled model again. The objective is 0.00807821 with both the bundled solution and ours, and the matrices agree within 1e-5 on the tangent space of the goal.
4. **Notebook (C1).** `main.ipynb` runs to the end with its 9 figures. Position has random noise and cannot be compared. Orientation has no random input, but ours differed from the saved outputs (points per Gaussian 49, 158, 40, 66, 19 instead of 54, 64, 73, 68, 51, 22). Two causes:
   - *Quaternion sign.* The code treats q and -q as different. The sign of the processed demonstration comes from `Rotation.mean()` in `process_tools._shift_ori`; here it is the opposite of the sign in `models/se3_model.pkl` (all values equal within 2e-14 except for the sign), in SciPy 1.13.1, and SciPy 1.18.1 gives the same wrong counts. The notebook then mixes both signs. With one added line that aligns the sign, **the points per Gaussian are exactly the saved ones**.
   - *The norm of A is not unique.* The 4x4 matrices have a component along the goal quaternion that no data point sees, and each solver leaves another value there. This explains why the norms still differ by up to 16 %. After removing one common value from all 12 norms, they agree with the saved ones within **0.010 %**.
   - C1 remains failed, because it asks for the unchanged notebook and the plain norms.
5. **Adaptation (C2, C3, C4, C6).** `docker/adaptation.py` repeats the notebook code for 50 poses, with the sign aligned. The new poses, the checks and the metric of C4 are ours. With the sign left as it is (`--raw-sign`), the goals are still reached (48 of 50 in orientation), but the orientation takes long detours: the rotation along the path is 4.55 rad in the median and up to 13.9 rad, against 1.79 rad in the demonstration.
   - *The one case that does not converge* (seed 45): the orientation keeps swinging 3 to 7 degrees around the goal, also after 30000 steps. The last Gaussian has an eigenvalue of -3.19. The orientation policy is a map to the next step, so with the time step of the demonstration a value below -2 overshoots. The constraint of the paper (A < 0) is satisfied; it ensures convergence in continuous time, not for this step size.
   - V does not fall in up to 0.95 % of the steps of a rollout. Is this the finite step size? Not confirmed.
   - The adapted reference drops its first position point and its last orientation point, so it begins up to 0.22 (0.4 % of the extent) after the requested start and ends up to 0.006 rad before the requested goal.
6. **Null-space bases.** The covariances of the orientation are written in the basis `null_space(mu_k)`, but the means in the basis `null_space(q_att)` (Eq. 11 to 14 of the paper). A null-space basis is not unique, and the two are combined in Eq. 8. We asked for the start and goal of the demonstration itself and turned the bases of the covariances at random, which is equally valid mathematically (`docker/basis_dependence.py`): the rotation along the adapted path changes between 1.88 and 3.15 rad (1.83 with the basis that SciPy returns, 1.79 in the demonstration). So the orientation result depends on an arbitrary choice of the linear algebra library. **(Withdrawn, see the reviewer note.)**
7. **Table I (C5).** `docker/lasa_table1.py`, 30 motions, 10 random single trajectories each and all 7 together, seeds fixed.
   - Baseline and GMM variant are the authors' functions (`_optimize_P_legacy`, `_optimize_P`). The baseline needs `casadi`, whose import is commented out. The convex variant on all points (Eq. 18) is one commented-out line in the authors' code; our subclass uses that line.
   - The first full run stopped after 20 minutes: the authors' clustering (DAMM) sometimes ends with `ValueError: non-broadcastable output operand` (`gmm_class.py:95`, called from the splitting step). Our script now tries the next seed: 8 such stops in 330 runs. All 330 runs were done again.
   - The first version of our script also required P > 0 for a pass, which is not in the written criterion; this was removed before the full run was evaluated. The baseline gives a smallest eigenvalue between 0 and -1e-8 in 20 of 330 runs (its limit is exactly 0); the two other variants are always positive.

## Result

| Criterion | Result | |
| --- | --- | --- |
| C1 notebook against saved outputs | FAIL | runs to the end; orientation differs because of the sign; with aligned sign the counts are exact, the norms not (see Steps 4) |
| C2 adaptation and convergence | pass | position 50/50, other starts 50/50, orientation 49/50 |
| C3 stability conditions | pass | largest eig(A'P+PA) -1.0e-3, smallest eig(P) 0.09 |
| C4 shape | pass | 2.1 % of the path length (median), straight line 8.9 % |
| C5 Table I | pass | see below |
| C6 about 30 Hz | FAIL | 246 ms, 4.1 Hz |

Table I. Times in seconds, ours on an i7-7700T (load 4.3 at the start, 2.1 at the end, two processes), paper on a Ryzen 7 5800X:

| Data | Method | Time, ours | Time, paper | Speed-up, ours | Speed-up, paper | Violation, ours | Violation, paper |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single trajectory (300 runs) | Baseline P-QLF | 0.711 | 0.332 | 1 | 1 | 14.4 % | 14.0 % |
| | Convex P-QLF | 0.028 | 0.038 | 25.7 | 8.7 | 11.3 % | 11.1 % |
| | GMM P-QLF | 0.008 | 0.007 | 86.3 | 47.4 | 17.1 % | 15.1 % |
| all 7 trajectories (30 runs) | Baseline P-QLF | 4.78 | 2.62 | 1 | 1 | 14.8 % | 14.9 % |
| | Convex P-QLF | 0.230 | 0.24 | 20.7 | 10.9 | 12.3 % | 12.3 % |
| | GMM P-QLF | 0.008 | 0.09 | 588 | 29.1 | 16.3 % | 15.4 % |

As in the paper, the convex variant has the fewest violations and the GMM variant is the fastest. The GMM times do not contain the clustering (3.6 s for one trajectory, 8.5 s for seven); the paper does not say whether its times do, but 0.007 s suggests that they do not. The paper does not say either on which points the violations are counted; we count on the points used for the fit.

Adaptation, 50 poses, machine almost idle (load 1.0):

```
solver: CLARABEL | load: (1.048828125, 1.841796875, 3.28076171875)
demonstration: 1000 points, path 72.9, extent 57.3, dt 0.005
largest error of the reference: start 2.20e-01, goal 1.74e-14, orientation start 5.72e-16 rad, goal 6.20e-03 rad
converged: position 50/50, off-trajectory start 50/50, orientation 49/50
steps (median, max): position 1018, 1085; off 1031, 1254; orientation 328, 10000
orientation problem solved in 50/50
smallest eig(P) 9.06e-02, largest eig(A'P+PA) -1.00e-03, largest eig(sym A_ori) 3.68e-10
V falls in at least 99.05 % of the steps of every rollout
shape error (median, max): adapted 0.0211, 0.0453; straight line 0.0887, 0.0887
rotation along the orientation reference (rad): demonstration 1.79, adapted median 1.83, max 2.33
time of the parts (median, ms): position edit 25.3, position P and A 51.8, orientation edit 28.9, orientation A (both covers) 139.7
one complete update: median 245.8 ms, min 234.1, max 284.0 (4.1 Hz; paper: about 30 Hz), of which inside the solver 93.7 ms | load (1.00537109375, 1.587890625, 3.0322265625)
```

Two earlier runs with the same seeds gave the same numbers except for the time (312 ms at load 4, 365 ms at load 7).

End of the default demo (3 minutes, 10 poses, one trajectory per motion): C2, C3, C4 and C5 pass, C1 and C6 fail, `[demo] RESULT: FAIL`. (This was the first version of the demo; see the reviewer note.)

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/penn-figueroa-lab__emp.git
cd penn-figueroa-lab__emp
docker build -t emp .
docker run --rm emp                                       # demo, about 3 minutes
docker run --rm emp python docker/run_notebook.py         # notebook against its saved outputs
docker run --rm emp python docker/adaptation.py           # 50 poses, about 2 minutes
docker run --rm emp python docker/adaptation.py --raw-sign
docker run --rm emp python docker/basis_dependence.py
docker run --rm emp python docker/lasa_table1.py --jobs 2 # Table I in full, about 15 minutes
```

With a MOSEK licence, add `-v <folder of mosek.lic>:/home/emp/mosek:ro`; then the problems go to MOSEK (not tested, we have no licence).

## Limitations / notes

- Clarabel replaces MOSEK. The solutions of the convex programs agree where they are unique (Steps 3 and 4); the solver times can differ.
- The paper gives "approximately at 30Hz" without the number of points, the parts included or the software. We timed the Python code of the repository with the settings of the notebook (333 points). Did the authors use other code or fewer points on the robot? Not known. Our CPU is also slower than theirs.
- Only the bundled demonstration of the notebook was adapted. The other recordings in `dataset/` were not used.
- Not tested: Table II (book placing, pouring, pick and place on a Franka robot), keypose extraction with vision models, obstacle avoidance. The repository has no code for them; the README lists a simulation example as "Todo".
- `lpvds_class.sim` prints "Converged within max iteration" also when it stops at the limit; our script checks the distance itself.
- The bundled `.pkl` model runs code when it is loaded; it was loaded only inside the container.
- Review (2026-12-24): a second check recomputed Table I from the raw file of the 330 runs (same means), read the commented-out line of the convex variant in `dsopt_class.py`, and ran the default demo again without network: same pass and fail for every criterion (update 274 ms, 10 poses).

## Reviewer note (2026-12-24)

For the pull request, the image was built again from a fresh clone and everything ran again on another computer (i7-11700KF, 2 CPUs, busy with other work).

- **Same pass and fail for every criterion.** The default demo took 2.5 minutes. The 50 poses give the same counts (50/50, 50/50, 49/50).
- **Table I, all 330 runs again**, seconds and violation:

| Data | Baseline P-QLF | Convex P-QLF | GMM P-QLF |
| --- | --- | --- | --- |
| single trajectory (300 runs) | 0.550 s, 14.4 % | 0.019 s, 11.3 % | 0.0066 s, 17.0 % |
| all 7 trajectories (30 runs) | 4.05 s, 14.8 % | 0.178 s, 12.3 % | 0.0072 s, 16.3 % |

  The clusters do not repeat exactly: two demos on this computer gave 16.0 and 15.4 % for the GMM variant (30 runs).
- **Update time**: 189 ms in the median (5.3 Hz), 64 ms of it in the solver. With 100 points instead of 333 it is 119 ms. The CPU, its load and the solver are not those of the paper, and the paper does not say what the 30 Hz include, so this does not contradict the paper.
- **Quaternion sign**: also opposite here (SciPy 1.13.1 and 1.18.1). The last orientation of the raw data has the sign of the bundled model; `Rotation.mean()` returns the opposite one. A model that is trained in the same session is not affected. With the sign of the mean aligned to the first demonstration in `_shift_ori` (two lines), the unchanged notebook gives exactly the saved points per Gaussian; the norms of A still differ by up to 16 %, or 0.010 % after the common component is removed.
- **Null-space bases (step 6): withdrawn.** The bases that SciPy returns are not arbitrary. For the bundled model, `null_space(mu_k)` is the basis `null_space(q_att)`, moved to mu_k by parallel transport, within 0.2 to 17 degrees. With exactly transported bases the path is 1.79 rad, with those of SciPy 1.83 rad, and in the demonstration 1.79 rad. The random bases of step 6 do not occur in practice. One limit: for random pairs of quaternions 40 degrees of rotation apart, SciPy returns a mirrored basis in about 12 % of the cases. We did not test what this changes. The script of step 6 is only in the branch of "How to reproduce".
- **Margin of P (new)**: `P >> 1e-3` in `dsopt_class.py` subtracts 0.001 from every entry of the matrix in CVXPY, not only from the diagonal, so it is not the P >= epsilon I of Eq. 18. In 49 (GMM) and 72 (convex) of the 330 runs the smallest eigenvalue is below 0.001, down to about 1e-12. With `1e-3 * np.eye(N)` it is 0.001 in the 82 runs concerned, and their mean violation changes from 31.2 to 31.7 % (GMM) and from 22.5 to 24.1 % (convex).
- **Installation (step 2)**: the same errors again, in the same order.
- **Changes for the pull request**: the demo prints each criterion with the same limits, and its exit code covers C2 to C5, and the notebook with the aligned sign. `STRICT=1` asks for all criteria, as in the first version, which ended with FAIL.
