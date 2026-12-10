"""Synthetic comparisons on the protocol tasks (original generators, see synth.py), M1 of the rev9 review.

Writes to results/synthetic/. Finished tasks are skipped, so the
run can be restarted. Afterwards the per-seed RoMIT files are merged and the CASPER-t comparison runs.
Usage: python run_synth_orig.py [--workers K]
"""
import argparse
import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
SYN = os.path.join(RES, "synthetic")
PY = sys.executable
SEEDS = [200, 201, 202, 203, 204]
COMP = ["Powershap", "GrootCV", "Leshy", "Boruta", "MVR knockoff", "MVR knockoff+", "CASPER-t"]


def jobs():
    out = []
    for s in SEEDS:   # RoMIT default first: it is the longest job and the CASPER-t comparison needs it
        out.append(([PY, "run_synthetic_romit.py", "default", SYN], dict(SEEDS=str(s), OUTTAG=f"_s{s}"), f"romit_default_{s}"))
    for s in SEEDS:
        for m in COMP:
            tag = m.replace(" ", "").replace("+", "plus").replace("-", "")
            out.append(([PY, "run_synthetic_competitors.py", SYN, m],
                        dict(SEEDS=str(s), OUTTAG=f"_{tag}_s{s}"), f"comp_{tag}_{s}"))
        for cfg in ("grouped", "S_small", "S_large"):
            env = dict(SEEDS=str(s), OUTTAG=f"_s{s}")
            if cfg == "grouped":
                env["FAMILIES"] = "Correlated blocks,Block signal,Many-class,Redundant,Noise,Linear"
            out.append(([PY, "run_synthetic_romit.py", cfg, SYN], env, f"romit_{cfg}_{s}"))
    return out


def run(queue, workers):
    total, running, t0 = len(queue), [], time.time()
    print(f"{total} jobs, {workers} workers", flush=True)
    while queue or running:
        while queue and len(running) < workers:
            cmd, env_add, name = queue.pop(0)
            env = dict(os.environ, NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8", **env_add)
            log = open(os.path.join(RES, "logs", f"{name}.log"), "w", encoding="utf-8")
            running.append((subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT), name, log))
        time.sleep(5)
        for item in running[:]:
            if item[0].poll() is not None:
                item[2].close()
                running.remove(item)
                done = total - len(queue) - len(running)
                print(f"[{done}/{total}] {item[1]} exit={item[0].returncode} "
                      f"elapsed={(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    a = ap.parse_args()
    os.makedirs(os.path.join(RES, "logs"), exist_ok=True)
    os.makedirs(SYN, exist_ok=True)
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    run(jobs(), a.workers)
    merged = os.path.join(SYN, "romit_default.jsonl")
    with open(merged, "w") as out:
        for f in sorted(glob.glob(os.path.join(SYN, "romit_default_s*.jsonl"))):
            out.write(open(f).read())
    print("merged", merged, flush=True)
    r = subprocess.run([PY, "compare_casper_synthetic.py", RES, os.path.join(SYN, "compare_casper.jsonl")],
                       cwd=HERE, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    print("compare_casper exit", r.returncode, flush=True)
    print("=== ALL DONE", flush=True)
