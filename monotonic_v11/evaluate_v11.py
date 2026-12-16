# v10 vs v11 on the same (v11) test sets, plus the DDD-to-DDD yardsticks that the three networks allow.
# usage: python evaluate_v11.py      (after ann_orient.py --split v11 for models_v11/* and models_v10_on_v11/*)
import glob, itertools, os
import numpy as np, pandas as pd
import ann_orient as A

MET = ["ep_all", "ep_by_final", "rho"]


def collect(root, label):
    rows = []
    for f in sorted(glob.glob(f"{root}/full_noaug_s*/rollout_per_run.csv")):
        d = pd.read_csv(f); d["model"] = label; d["train_seed"] = int(f.split("_s")[-1].split("/")[0]); rows.append(d)
    return pd.concat(rows)


def yardsticks(runs):
    """Paper error formulas between two DDD runs of the same path (same rate, rho0 label and peak stress), different
    networks; one row per direction (ref = the run treated as truth, as the test run is for the surrogate)."""
    by = {}
    for r in runs:
        by.setdefault((r["family"], r["rate"], r["rho0"], f'{r["target"]:g}MPa'), {})[r["seed"]] = r
    def err(ref, oth):
        ep = np.interp(ref["t"], oth["t"], oth["ep"])[None]; lr = np.interp(ref["t"], oth["t"], oth["log10rho"])[None]
        return A.errors([ref], ep, lr).iloc[0][MET].astype(float)
    rows = []
    for k, seeds in by.items():
        if len(seeds) < 2:
            continue
        for a, b in itertools.combinations(sorted(seeds), 2):
            rows.append(dict(path="_".join(k), ref=a, other=b, **err(seeds[a], seeds[b]).to_dict()))
            rows.append(dict(path="_".join(k), ref=b, other=a, **err(seeds[b], seeds[a]).to_dict()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    P = pd.concat([collect(d, l) for d, l in (("models_v10_on_v11", "v10"), ("models_v11", "v11")) if os.path.isdir(d)])
    P.to_csv("per_run_v10_v11.csv", index=False)
    seedmean = P.groupby(["model", "train_seed", "set"])[MET].mean().reset_index()
    S = seedmean.groupby(["model", "set"])[MET].agg(["mean", "std"])
    S.to_csv("summary_v10_v11.csv")
    print((100 * S).round(2).to_string())
    print("\nper run, mean over training seeds (%):")
    print((P.groupby(["set", "stem", "seed_ddd", "model"])[MET].mean().unstack("model") * 100).round(1).to_string())
    Y = yardsticks(A.load_dir("data_v11")); Y.to_csv("ddd_yardsticks_v11.csv", index=False)
    print("\nDDD vs DDD (%):"); print((Y.set_index(["path", "ref", "other"]) * 100).round(2).to_string())
    # surrogate vs DDD on the same runs: for every run that has a DDD twin on another network, the twin's curve is
    # used as a "prediction" with the same error formula as the surrogate (mean over the other networks)
    Ym = Y.groupby(["path", "ref"])[MET].mean().reset_index()
    pk = lambda r: "_".join((r["family"], r["rate"], r["rho0"], f'{r["target"]:g}MPa'))
    rows = []
    base = P[~P.set.str.contains("rotated")]
    for r in A.load_dir("data_v11"):
        y = Ym[(Ym.path == pk(r)) & (Ym.ref == r["seed"])]
        m = base[(base.stem == r["stem"]) & (base.seed_ddd == r["seed"])]
        if len(y) and len(m):
            rows.append(dict(set=m.set.iloc[0], stem=r["stem"], seed=r["seed"],
                             **{f"DDD_{k}": 100 * y[k].iloc[0] for k in MET},
                             **{f"{mod}_{k}": 100 * m[m.model == mod][k].mean() for mod in P.model.unique() for k in MET}))
    C = pd.DataFrame(rows); C.to_csv("surrogate_vs_ddd_twins_v11.csv", index=False)
    print("\nsurrogate vs DDD twin on another network, same runs (%):")
    print(C.round(1).to_string(index=False))
    print(C.groupby("set")[[c for c in C.columns if c.endswith(("ep_all", "rho"))]].mean().round(1).to_string())
