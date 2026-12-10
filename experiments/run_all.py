"""Run every revision experiment as independent single-threaded jobs in parallel.

Usage: python run_all.py [--workers K] [--only synthetic|real]
Default K = number of logical CPUs minus 2, so the machine stays usable.
Every job writes its own result file, so the run can be stopped and restarted:
finished tasks are skipped. Output: results_rerun/ (set ROMIT_RESULTS to change it).
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# Reruns write to results_rerun/ (or ROMIT_RESULTS): the scripts skip every task already present in
# their output folder, so a rerun into results/, which holds the published results, would do nothing.
RES = os.environ.get("ROMIT_RESULTS", os.path.join(HERE, "..", "results_rerun"))
PY = sys.executable

REAL = ["madelon", "philippine", "usps", "madeline", "mfeat", "hillvalley", "ozone", "magic", "htru2",
        "phoneme", "banknote", "sonar", "parkinson", "kanser", "diabet", "cyron"]   # slowest first
HIGH = {"madelon", "philippine", "usps", "madeline", "mfeat"}
SEEDS = [200, 201, 202, 203, 204]
SKIP_KO = os.environ.get("ROMIT_SKIP_KNOCKOFF") == "1"
COMP = ["Powershap", "GrootCV", "Leshy", "Boruta"] + ([] if SKIP_KO else ["MVR knockoff", "MVR knockoff+"])


def jobs(only, datasets=None, folds=None, methods=None):
    out = []
    if only in (None, "synthetic"):
        for s in SEEDS:
            for m in COMP:
                out.append(([PY, "run_synthetic_competitors.py", os.path.join(RES, "synthetic"), m],
                            dict(SEEDS=str(s), OUTTAG=f"_{m.replace(' ', '').replace('+', 'plus')}_s{s}"),
                            f"comp_{m}_{s}"))
            for cfg in ("default", "grouped", "S_small", "S_large"):
                env = dict(SEEDS=str(s), OUTTAG=f"_s{s}")
                if cfg == "grouped":
                    env["FAMILIES"] = "Correlated blocks,Block signal,Many-class,Redundant,Noise,Linear"
                out.append(([PY, "run_synthetic_romit.py", cfg, os.path.join(RES, "synthetic")], env,
                            f"romit_{cfg}_{s}"))
    if only in (None, "real"):
        for d in (datasets or REAL):
            for f in (folds or range(10)):
                env = dict(FOLDS=str(f), OUTTAG=f"_{d}_f{f}")
                if methods:
                    env["METHODS"] = methods.replace("_", " ")
                else:
                    m = ["ALL", "MVR knockoff", "GrootCV", "Powershap", "Leshy"]
                    if d not in HIGH:   # Boruta on the wide datasets: original pipeline, Supplementary Table S10
                        m.append("Boruta")
                    if SKIP_KO:
                        m.remove("MVR knockoff")
                    env["METHODS"] = ",".join(m)
                out.append(([PY, "run_real_competitors.py", os.path.join(HERE, "data"), os.path.join(RES, "real"), d],
                            env, f"real_{d}_{f}"))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--only", choices=["synthetic", "real"])
    ap.add_argument("--datasets", help="comma-separated subset of the real datasets")
    ap.add_argument("--folds", help="comma-separated outer folds (0-9)")
    ap.add_argument("--methods", help="comma-separated selectors for the real data (use _ for spaces, e.g. MVR_knockoff)")
    a = ap.parse_args()
    os.makedirs(os.path.join(RES, "logs"), exist_ok=True)
    if sys.platform == "win32":
        # keep the computer awake (no sleep) while the experiments run; released when this process ends
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    queue = jobs(a.only, a.datasets.split(",") if a.datasets else None,
                 [int(v) for v in a.folds.split(",")] if a.folds else None, a.methods)
    total, running, t0 = len(queue), [], time.time()
    print(f"{total} jobs, {a.workers} workers", flush=True)
    while queue or running:
        while queue and len(running) < a.workers:
            cmd, env_add, name = queue.pop(0)
            th = os.environ.get("JOB_THREADS", "1")   # threads per job (1 on a desktop; 2 on a 20-core HPC node)
            env = dict(os.environ, NUMBA_NUM_THREADS=th, OMP_NUM_THREADS=th, OPENBLAS_NUM_THREADS=th,
                       MKL_NUM_THREADS=th, PYTHONIOENCODING="utf-8", **env_add)
            log = open(os.path.join(RES, "logs", f"{name}.log"), "w", encoding="utf-8")
            running.append((subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT), name, log))
        time.sleep(5)
        for item in running[:]:
            if item[0].poll() is not None:
                item[2].close()
                running.remove(item)
                done = total - len(queue) - len(running)
                el = (time.time() - t0) / 60
                print(f"[{done}/{total}] {item[1]} exit={item[0].returncode} elapsed={el:.0f} min", flush=True)
    env = dict(os.environ, HD_MAX_FOLD="9")
    subprocess.call([PY, "make_revision_tables.py", RES, os.path.join(RES, "tables")], cwd=HERE, env=env,
                    stdout=open(os.path.join(RES, "logs", "tables.log"), "w"), stderr=subprocess.STDOUT)
    print("ALL DONE - tables in results/tables", flush=True)
