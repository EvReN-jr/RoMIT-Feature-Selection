"""Summaries of the synthetic runs (tables of the revision section)."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results", "synthetic")
SEEDS = [int(v) for v in os.environ.get("SEEDS", "200,201,202,203,204").split(",")]


def romit_rows(cfg):
    files = glob.glob(os.path.join(D, f"romit_{cfg}.jsonl")) + glob.glob(os.path.join(D, f"romit_{cfg}_*.jsonl"))
    if not files:
        return pd.DataFrame()
    rows = []
    recs = [r for f in files for r in map(json.loads, open(f)) if r["seed"] in SEEDS]
    recs = list({(r["seed"], r["name"]): r for r in recs}.values())
    for r in recs:
        for x in r["results"]:
            rows.append(dict(seed=r["seed"], family=r["family"], name=r["name"], time=r["time"], cfg=cfg,
                             **{k: x[k] for k in ("h", "q", "correction", "n_sel", "fsr", "fdp", "f1", "fdp_indep")}))
    return pd.DataFrame(rows)


def summary(df):
    noise = df[df["family"] == "Noise"]
    sig = df[df["family"] != "Noise"]
    return pd.Series(dict(tasks=len(df.drop_duplicates(["seed", "name"])),
                          FSR=noise.fsr.mean(), FWER=(noise.n_sel > 0).mean(),
                          FDP=sig.fdp.mean(), FDP_indep=sig.fdp_indep.mean(),
                          FDP_noCB=sig[sig["family"] != "Correlated blocks"].fdp.mean(),
                          F1=sig.f1.mean(), time=df["time"].median()))


def grp(df, keys):
    return pd.DataFrame({k: summary(g) for k, g in df.groupby(keys)}).T


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    d = romit_rows("default")
    if len(d):
        print("== RoMIT default, h and q variants (BH unless stated)")
        print(grp(d, ["h", "q", "correction"]).round(3))
        base = d[(d.h == 10) & (d.q == 0.10) & (d.correction == "bh")]
        print(base.groupby("family")[["f1", "fdp"]].mean().round(3))
    for cfg in ("S_small", "S_large", "S_single", "grouped"):
        x = romit_rows(cfg)
        if len(x):
            keys = set(zip(x.seed, x.name))
            b = base[[k in keys for k in zip(base.seed, base.name)]]
            print(f"== {cfg} vs default on the same {len(keys)} tasks")
            print(pd.DataFrame({"default": summary(b), cfg: summary(x[x.correction == "bh"])}).round(3))
            print(pd.concat({"default": b.groupby("family")[["f1", "fdp"]].mean(),
                             cfg: x[x.correction == "bh"].groupby("family")[["f1", "fdp"]].mean()}, axis=1).round(3))
    files = glob.glob(os.path.join(D, "competitors*.jsonl"))
    if files:
        c = pd.DataFrame([r for f in files for r in map(json.loads, open(f)) if r["seed"] in SEEDS])
        c = c.drop_duplicates(["seed", "name", "method"])
        c["time"] = c["time"].astype(float)
        print("== competitors")
        print(grp(c, ["method"]).round(3))
        print(c[c.family != "Noise"].pivot_table(index="method", columns="family", values="f1").round(2))
        print(c[c.family != "Noise"].pivot_table(index="method", columns="family", values="fdp").round(2))
        print("errors:", c.error.notna().sum())
