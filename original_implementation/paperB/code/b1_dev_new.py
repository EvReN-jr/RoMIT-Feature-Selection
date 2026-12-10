"""B1 — ön kayda sonradan (sonuçlardan önce) eklenen R5, R6, R7 kuralları; aynı geliştirme seti ve aynı ölçüt."""
import os, sys
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import b1_dev  # noqa: E402
OUT = os.path.join(HERE, "..", "results", "b1_dev_new"); os.makedirs(OUT, exist_ok=True)
if __name__ == "__main__":
    T = b1_dev.tasks(); T.sort(key=lambda t: -t[1] * t[2])
    Parallel(n_jobs=int(os.environ.get("NJOBS", 2)))(delayed(b1_dev.one)(*t, rules=["R5", "R6", "R7"], outdir=OUT) for t in T)
