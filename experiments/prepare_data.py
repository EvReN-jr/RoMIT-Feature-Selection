"""Convert the sixteen binary datasets of the paper to parquet files in experiments/data.

The datasets are public (UCI and OpenML); their sources and the changes made to them are listed in
the README (section Datasets). This script converts the authors' local copies, the *_READY_FOR_RS.xlsx
files of the CASPER-t project; set CASPER_ROOT to the folder that contains `data` and `casper_t_pipeline`.
Without these copies, place `<file>.parquet` for each dataset in experiments/data yourself.
Exit code 0: all sixteen files present; 2: some are missing (run_all.ps1 then runs the synthetic
experiments only).
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(HERE, "..", "..", "..", "..")))
OUT = os.path.join(HERE, "data")

SOURCES = {
    "cyron": "data/cyrondata3", "diabet": "data/diabetdata3", "kanser": "data/kansersondata3",
    "sonar": "data/sonar",
    "banknote": "casper_t_pipeline/gamma_pfi_matchk_fix/data/banknote", "phoneme": "casper_t_pipeline/gamma_pfi_matchk_fix/data/phoneme",
    "htru2": "casper_t_pipeline/gamma_pfi_matchk_fix/data/htru2", "magic": "casper_t_pipeline/gamma_pfi_matchk_fix/data/magicdata3",
    "ozone": "casper_t_pipeline/gamma_pfi_matchk_fix/data/ozone", "hillvalley": "casper_t_pipeline/gamma_pfi_matchk_fix/data/hillvalley",
    "mfeat": "casper_t_pipeline/gamma_pfi_matchk_fix/data/mfeat", "usps": "casper_t_pipeline/gamma_pfi_matchk_fix/data/usps",
    "madeline": "casper_t_pipeline/gamma_pfi_matchk_fix/data/madeline",
    "philippine": "casper_t_pipeline/gamma_pfi_matchk_fix/data/philippine", "madelon": "casper_t_pipeline/gamma_pfi_matchk_fix/data/madelon",
}

# Parkinson's: the raw UCI file (22 voice measures), as in the paper; the READY version keeps only 17.
PARKINSON_RAW = "MakaleB/Casper Revision1/experiments/codes/CASPER-t-Feature-Selection-main/code/data/raw/parkinson_raw.csv"

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    missing = []
    jobs = [("parkinson", PARKINSON_RAW, pd.read_csv)] + \
           [(n, rel + "_READY_FOR_RS.xlsx", pd.read_excel) for n, rel in SOURCES.items()]
    for name, rel, reader in jobs:
        dst = os.path.join(OUT, f"{name}.parquet")
        if os.path.exists(dst):
            continue
        src = os.path.join(ROOT, *rel.split("/"))
        if not os.path.exists(src):
            missing.append(name)
            continue
        reader(src).to_parquet(dst)
        print("prepared", name, flush=True)
    if missing:
        print(f"missing datasets: {', '.join(missing)}. Place <file>.parquet in {OUT} "
              "(sources: README, section Datasets) or set CASPER_ROOT.", flush=True)
        sys.exit(2)
    print("all sixteen datasets present", flush=True)
