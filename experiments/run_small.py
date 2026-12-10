"""Driver for the small experiments E1-E4 of rev9/ONKAYIT_kucuk.md. Writes only to results/small/.
Usage: python run_small.py [--workers K]
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "small")
PY = sys.executable
SEEDS = [200, 201, 202, 203, 204]
ALLDS = ["madelon", "philippine", "usps", "madeline", "mfeat", "magic", "htru2", "ozone", "phoneme", "hillvalley",
         "banknote", "sonar", "kanser", "parkinson", "diabet", "cyron"]
LD = ["magic", "htru2", "ozone", "phoneme", "hillvalley", "banknote", "sonar", "kanser", "parkinson", "diabet", "cyron"]
D = os.path.join(HERE, "data")


def jobs():
    j = []
    for v in ("gvf070", "gvf090", "k5"):
        for s in SEEDS:
            j.append(([PY, "run_jenks.py", v, str(s), os.path.join(OUT, "jenks", f"{v}_s{s}.jsonl")], {}, f"jenks_{v}_{s}"))
    for s in SEEDS:
        for m in ("Boruta-100", "Boruta-100-full"):
            tag = m.replace("-", "")
            j.append(([PY, "run_synthetic_competitors.py", os.path.join(OUT, "synthetic"), m],
                      dict(SEEDS=str(s), OUTTAG=f"_{tag}_s{s}"), f"syn_{tag}_{s}"))
    for ds in LD:
        j.append(([PY, "run_real_competitors.py", D, os.path.join(OUT, "real"), ds],
                  dict(METHODS="Boruta-100,Boruta-100-full", OUTTAG=f"_{ds}"), f"real_boruta_{ds}"))
    for ds in ALLDS:
        j.append(([PY, "run_balanced.py", D, os.path.join(OUT, "balanced", f"{ds}.jsonl"), ds], {}, f"bal_{ds}"))
    j.append(([PY, "filter_check.py", D, os.path.join(OUT, "filter_check.jsonl")] + ALLDS, {}, "filter_check"))
    return j


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    for d in ("jenks", "synthetic", "real", "balanced", "logs"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    queue, running, t0 = jobs(), [], time.time()
    total = len(queue)
    print(f"{total} jobs, {a.workers} workers", flush=True)
    while queue or running:
        while queue and len(running) < a.workers:
            cmd, env_add, name = queue.pop(0)
            env = dict(os.environ, NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8", **env_add)
            log = open(os.path.join(OUT, "logs", f"{name}.log"), "w", encoding="utf-8")
            running.append((subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT), name, log))
        time.sleep(5)
        for it in running[:]:
            if it[0].poll() is not None:
                it[2].close()
                running.remove(it)
                print(f"[{total - len(queue) - len(running)}/{total}] {it[1]} exit={it[0].returncode} "
                      f"{(time.time() - t0) / 60:.0f} min", flush=True)
    print("=== ALL DONE", flush=True)
