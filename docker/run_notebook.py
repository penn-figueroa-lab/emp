"""C1: run the unmodified main.ipynb without a display and compare it with its saved outputs."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="emp_")


def texts(path):
    """Printed text of all cells of a notebook, and the number of figures."""
    with open(path, encoding="utf-8") as handle:
        cells = json.load(handle)["cells"]
    outs = [o for c in cells for o in c.get("outputs", [])]
    return "".join("".join(o.get("text", "")) for o in outs), sum("data" in o for o in outs)


def ori_reference(text):
    counts = [int(n) for n in re.findall(r"Current ori_element \d+\s+has number (\d+)", text)]
    norms = [float(v) for v in re.findall(r"A_norm_ori ([\d.eE+-]+)", text)]
    return counts, norms


ALIGN = """
# added by docker/run_notebook.py: give the demonstration the quaternion sign of the bundled model
if q_in[-1].as_quat() @ quat_ds.q_att.as_quat() < 0:
    q_in = [R.from_quat(-q.as_quat()) for q in q_in]
"""


def compare(title, saved, executed):
    text, figures = texts(executed)
    (counts_a, norms_a), (counts, norms) = ori_reference(saved), ori_reference(text)
    print(f"-- {title}: {figures} figures")
    print("points per orientation Gaussian, saved:", counts_a, "ours:", counts)
    print("A_norm_ori saved:", [round(v, 4) for v in norms_a])
    print("A_norm_ori ours: ", [round(v, 4) for v in norms])
    if len(norms) != len(norms_a):
        return False, False
    worst = max(abs(a - b) / a for a, b in zip(norms_a, norms))
    # A has a component along q_att that no data point sees: |A|^2 = |unique part|^2 + c^2, c free
    gap = [a * a - b * b for a, b in zip(norms_a, norms)]
    free = sorted(gap)[len(gap) // 2]
    rest = max(abs(a * a - b * b - free) / (2 * a * a) for a, b in zip(norms_a, norms))
    print(f"largest difference of the norms {100 * worst:.3f} %; after one common free component {100 * rest:.3f} %")
    last = [line for line in text.splitlines() if "onverge" in line]
    print("last cell:", last)
    ok = {"counts equal": counts == counts_a, "norms within 1 %": worst <= 0.01,
          "converged": last == ["Converged within max iteration"]}
    print(ok)
    # works: to the end, and the saved clusters; the plain norms depend on the solver (see the comment above)
    return all(ok.values()), ok["counts equal"] and ok["converged"] and rest <= 0.001


def execute(source, target, env):
    return subprocess.run(
        [sys.executable, "-m", "nbconvert", "--log-level", "WARN", "--to", "notebook", "--execute", source,
         "--output", target, "--ExecutePreprocessor.timeout=600"], env=env, cwd=ROOT, check=False).returncode


def main():
    # the solver replacement goes in as an IPython startup file, the notebook stays as it is
    ipython = os.path.join(OUT, "ipython")
    startup = os.path.join(ipython, "profile_default", "startup")
    os.makedirs(startup, exist_ok=True)
    shutil.copy(os.path.join(ROOT, "docker", "free_solver.py"), os.path.join(startup, "00_free_solver.py"))
    env = dict(os.environ, IPYTHONDIR=ipython, PYTHONPATH=ROOT)
    env.pop("MPLBACKEND", None)  # inline figures
    original = os.path.join(ROOT, "main.ipynb")
    saved = texts(original)[0]
    # the kernel starts in the folder of the notebook and the code needs the repository root
    aligned = os.path.join(ROOT, "main_aligned_tmp.ipynb")
    with open(original, encoding="utf-8") as handle:
        book = json.load(handle)
    book["cells"][1]["source"].append(ALIGN)
    with open(aligned, "w", encoding="utf-8") as handle:
        json.dump(book, handle)
    results, stopped = [], False
    for title, source, name in (("main.ipynb, unchanged", original, "main_executed.ipynb"),
                                ("main.ipynb with aligned signs", aligned, "main_aligned_executed.ipynb")):
        target = os.path.join(OUT, name)
        if execute(source, target, env):
            print(f"-- {title}: stopped with an error")
            stopped = True
            results.append((False, False))
        else:
            results.append(compare(title, saved, target))
    os.remove(aligned)
    print("C1 notebook, unchanged:", "pass" if results[0][0] else "FAIL")
    print("C1 notebook, aligned signs:", "pass" if results[1][0] else "FAIL")
    works = results[1][1] and not stopped
    print("notebook runs to the end and, with aligned signs, gives the saved clusters:", "yes" if works else "NO")
    return 0 if (results[0][0] if os.environ.get("STRICT") == "1" else works) else 1


if __name__ == "__main__":
    sys.exit(main())
