
import json, os, time, platform
import numpy as np, pandas as pd, torch
import ann_orient as A

SEEDS = (42, 75, 120)
MD = lambda s: f"models_v11/full_noaug_s{s}"
torch.set_num_threads(1)
out = {}


def rollout_full(dp, rho, runs, st, ddd_rho=False):
    """ann_orient.rollout, also returning D^p and the plastic power sigma:D^p; ddd_rho feeds the DDD log10 rho
    to DpNet (RhoNet still integrates its own density, which is what is scored)."""
    R, N = len(runs), len(runs[0]["ep"])
    Xb = np.stack([A.features(r) for r in runs])
    Xb = A.rotate_runs(Xb, [A.canonical_rotation(Xb[i, 0, 6:12]) for i in range(R)])     # identity for these runs
    dts = np.array([r["dt"] for r in runs])
    ep, lr, P = np.zeros((R, N)), np.zeros((R, N)), np.zeros((R, N))
    ep[:, 0], lr[:, 0] = Xb[:, 0, 14], Xb[:, 0, 13]
    for k in range(N):
        x = Xb[:, k, :].copy(); x[:, 14] = ep[:, k]; x[:, 13] = lr[:, k]
        xd = x.copy()
        if ddd_rho:
            xd[:, 13] = Xb[:, k, 13]
        with torch.no_grad():
            d5 = dp(torch.tensor(A.norm(xd, st["EP_MAX"]))).numpy().astype(np.float64) * st["Y_dp_std"]
            rate = rho(torch.tensor(A.norm(x, st["EP_MAX"]))).numpy()[:, 0].astype(np.float64) * st["Y_rho_std"]
        d6 = np.column_stack([d5[:, 0], d5[:, 1], -(d5[:, 0] + d5[:, 1]), d5[:, 2], d5[:, 3], d5[:, 4]])
        s = x[:, :6]
        P[:, k] = (s[:, :3] * d6[:, :3]).sum(1) + 2 * (s[:, 3:] * d6[:, 3:]).sum(1)
        if k + 1 < N:
            ep[:, k + 1] = ep[:, k] + A.eps_rate(d6) * dts
            lr[:, k + 1] = lr[:, k] + rate * dts
    return ep, lr, P


def per_run(runs, ep, lr):
    rows = []
    for i, r in enumerate(runs):
        et, rt = r["ep"], 10 ** r["log10rho"]; m = et >= A.EP_FLOOR
        e = np.abs(ep[i] - et) / np.maximum(np.abs(et), 1e-30); er = np.abs(10 ** lr[i] - rt) / rt
        rows.append(dict(stem=r["stem"], seed_ddd=r["seed"], ep_all=e.mean(), ep_floor=e[m].mean(),
                         ep_by_final=np.mean(np.abs(ep[i] - et)) / abs(et[-1]), ep_max=e[m].max(),
                         rho=er.mean(), rho_max=er.max()))
    return pd.DataFrame(rows)


runs = A.load_dir("data_v11"); sp = A.split(runs, "all", "v11")
SETS = {k: [runs[i] for i in sp[k]] for k in ("val", "test", "interp", "realization", "test111")}
SETS["train111"] = [runs[i] for i in sp["train"] if runs[i]["family"] == "111"]

#submitted split: does a test run share its stress ramp with a training run?
paper_test = [(40, "4e13", "1.43e12"), (40, "6e13", "1.43e12"), (40, "8e13", "1.43e12"), (40, "6e13", "2.055e12"),
              (40, "6e13", "9.5668e11"), (30, "8e13", "2.055e12"), (50, "8e13", "9.5668e11"), (55, "8e13", "1.43e12")]
paper_val = [(30, "4e13", "1.43e12"), (40, "4e13", "9.5668e11"), (50, "6e13", "2.055e12"), (55, "6e13", "9.5668e11")]
held = set(paper_test) | set(paper_val)
s1234 = [r for r in runs if r["seed"] == 1234 and r["family"] in ("001u", "001s") and r["rate"] in ("4e13", "6e13", "8e13")]
by = {(r["family"], r["target"], r["rate"], r["rho0"]): r for r in s1234}
rows = []
for (T, rate, rho0) in paper_test:
    for fam in ("001u", "001s"):
        t = by[(fam, T, rate, rho0)]
        tr = [by[k] for k in by if k[0] == fam and k[2] == rate and k[3] == rho0 and k[1] > T and (k[1], rate, rho0) not in held]
        if not tr:
            rows.append(dict(test=t["stem"], train_superset="none")); continue
        o = max(tr, key=lambda r: r["target"])
        ep = np.interp(t["t"], o["t"], o["ep"])[None]; lr = np.interp(t["t"], o["t"], o["log10rho"])[None]
        e = A.errors([t], ep, lr).iloc[0]
        rows.append(dict(test=t["stem"], train_superset=o["stem"], ddd_ep_all=100 * e.ep_all, ddd_rho=100 * e.rho))
O = pd.DataFrame(rows); O.to_csv("paper_split_overlap.csv", index=False)
out["paper_split"] = dict(n_test=len(O), n_contained=int((O.train_superset != "none").sum()),
                          mean_ddd_ep=float(O.ddd_ep_all.mean()), mean_ddd_rho=float(O.ddd_rho.mean()))

#per-run errors, DDD-rho diagnostic, plastic power
tabs, diag, negP, totP = [], [], 0, 0
for s in SEEDS:
    dp, rho, st = A.load_model(MD(s))
    for name, rr in SETS.items():
        ep, lr, P = rollout_full(dp, rho, rr, st)
        d = per_run(rr, ep, lr); d["set"] = name; d["train_seed"] = s; tabs.append(d)
        negP += int((P[:, 1:] < 0).sum()); totP += P[:, 1:].size
        if name in ("test", "test111", "realization"):
            ep2, lr2, _ = rollout_full(dp, rho, rr, st, ddd_rho=True)
            d2 = per_run(rr, ep2, lr2); d2["set"] = name; d2["train_seed"] = s; diag.append(d2)
T = pd.concat(tabs); D = pd.concat(diag)
T.to_csv("per_run_v11_all.csv", index=False)
g = T.groupby(["set", "stem", "seed_ddd"])[["ep_all", "ep_max", "rho", "rho_max"]].agg(["mean", "std"]) * 100
g.round(2).to_csv("per_run_v11_table.csv")
seedmean = T.groupby(["set", "train_seed"])[["ep_all", "ep_floor", "ep_by_final", "ep_max", "rho", "rho_max"]].mean()
out["sets"] = {k: {m: [float(100 * v.mean()), float(100 * v.std())] for m, v in seedmean.loc[k].items()}
               for k in SETS}
dm = D.groupby(["set", "train_seed"])["ep_all"].mean()
out["ddd_rho_diag_ep_all"] = {k: [float(100 * dm.loc[k].mean()), float(100 * dm.loc[k].std())] for k in ("test", "test111", "realization")}
out["plastic_power_negative_steps"] = [negP, totP]

# grid dependence (resample to 500 / 2000 points)
for n in (500, 2000):
    A.resample.__defaults__ = (n,)
    rn = A.load_dir("data_v11"); spn = A.split(rn, "all", "v11")
    vals = {"test": [], "test111": []}
    for s in SEEDS:
        dp, rho, st = A.load_model(MD(s))
        for name, key in (("test", "test"), ("test111", "test111")):
            rr = [rn[i] for i in spn[key]]
            ep, lr = A.rollout(dp, rho, rr, st)
            vals[name].append(A.errors(rr, ep, lr)[["ep_all", "rho"]].mean().values * 100)
    out[f"grid_{n}"] = {k: dict(ep_all=[float(np.mean([v[0] for v in x])), float(np.std([v[0] for v in x], ddof=1))],
                                rho=[float(np.mean([v[1] for v in x])), float(np.std([v[1] for v in x], ddof=1))])
                        for k, x in vals.items()}
A.resample.__defaults__ = (A.N_RESAMPLE,)

# one-step R2, seed 42
dp, rho, st = A.load_model(MD(42))
names = ["Dxx", "Dyy", "Dzz", "Dyz", "Dxz", "Dxy"]
r2 = {}
for name, idx in (("train", sp["train"]), ("val", sp["val"]), ("test001", sp["test"]), ("test111", sp["test111"])):
    X, Ydp, Yr = A.assemble(runs, idx)
    with torch.no_grad():
        p5 = dp(torch.tensor(A.norm(X, st["EP_MAX"]))).numpy().astype(np.float64) * st["Y_dp_std"]
        pr = rho(torch.tensor(A.norm(X, st["EP_MAX"]))).numpy()[:, 0].astype(np.float64) * st["Y_rho_std"]
    D6 = np.vstack([runs[i]["Dp"] for i in idx]); D6[:, 2] = -(D6[:, 0] + D6[:, 1])
    P6 = np.column_stack([p5[:, 0], p5[:, 1], -(p5[:, 0] + p5[:, 1]), p5[:, 2], p5[:, 3], p5[:, 4]])
    ssr = ((D6 - P6) ** 2).sum(0); sst = ((D6 - D6.mean(0)) ** 2).sum(0)
    r2[name] = {**{n_: float(1 - a / b) for n_, a, b in zip(names, ssr, sst)},
                "unweighted": float(np.mean(1 - ssr / sst)), "variance_weighted": float(1 - ssr.sum() / sst.sum()),
                "rho_net": float(1 - ((Yr[:, 0] - pr) ** 2).sum() / ((Yr[:, 0] - Yr[:, 0].mean()) ** 2).sum())}
out["r2_seed42"] = r2

# best epochs
out["best_epoch"] = {s: {n_: json.load(open(f"{MD(s)}/history.json"))[n_]["best_epoch"] for n_ in ("dp", "rho")} for s in SEEDS}

# runtime of one 1000-point rollout (interpolation uniaxial run), single thread, after one warm-up
r = [x for x in SETS["interp"] if x["family"] == "001u"]
A.rollout(dp, rho, r, st); ts = []
for _ in range(10):
    t0 = time.perf_counter(); A.rollout(dp, rho, r, st); ts.append(time.perf_counter() - t0)
cpu = [l for l in open("/proc/cpuinfo") if l.startswith("model name")] if os.path.exists("/proc/cpuinfo") else []
out["runtime_s"] = [float(np.mean(ts)), float(np.std(ts, ddof=1)), cpu[0].split(":")[1].strip() if cpu else platform.processor()]

json.dump(out, open("diagnostics_v11.json", "w"), indent=1)
print(json.dumps(out, indent=1))
print(O.round(2).to_string(index=False))
