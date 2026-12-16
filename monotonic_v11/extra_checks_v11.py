
import json
import numpy as np, pandas as pd, torch
import ann_orient as A

runs = A.load_dir("data_v11"); sp = A.split(runs, "all", "v11")
out = {}

tr = [runs[i] for i in sp["train"]]
Y = np.vstack([r["Dp"][:, [0, 1, 3, 4, 5]] for r in tr])
out["n_runs"] = {k: len(v) for k, v in sp.items()}
out["n_train_samples"] = int(len(Y))
out["s_bar"] = float(np.sqrt(np.mean(Y.std(0) ** 2)))

out["below_floor_test001"] = {}
fr = [np.mean(runs[i]["ep"] < A.EP_FLOOR) for i in sp["test"]]
out["below_floor_test001"] = dict(mean=100 * float(np.mean(fr)), min=100 * float(min(fr)), max=100 * float(max(fr)))

out["trace_over_norm_pct"] = 100 * float(np.mean([np.mean(np.abs(r["Dp"][:, :3].sum(1)) /
                                        np.linalg.norm(r["Dp"], axis=1).clip(1e-30)) for r in runs]))

num = den = 0.0
for r in tr:
    y = r["rho_rate"]; m = np.convolve(y, np.ones(21) / 21, "same")
    num += ((y - m) ** 2).sum(); den += ((y - y.mean()) ** 2).sum()
out["moving_average_21_R2_train"] = float(1 - num / den)
te = [runs[i] for i in sp["test"]]
out["constant_rho_baseline_test001_pct"] = 100 * float(np.mean(
    [np.mean(np.abs(10 ** r["log10rho"][0] - 10 ** r["log10rho"]) / 10 ** r["log10rho"]) for r in te]))

X, _, _ = A.assemble(runs, sp["test"])
D6 = np.vstack([r["Dp"] for r in te]); D6[:, 2] = -(D6[:, 0] + D6[:, 1])
r2 = {}
for var, root in (("full", "models_v11/full_noaug_s"), ("ep", "models_v11_abl/ep_s"),
                  ("rho", "models_v11_abl/rho_s"), ("both", "models_v11_abl/both_s")):
    v = []
    for s in (42, 75, 120):
        dp, _, st = A.load_model(f"{root}{s}")
        with torch.no_grad():
            p5 = dp(torch.tensor(A.norm(X, st["EP_MAX"]))).numpy().astype(np.float64) * st["Y_dp_std"]
        P6 = np.column_stack([p5[:, 0], p5[:, 1], -(p5[:, 0] + p5[:, 1]), p5[:, 2], p5[:, 3], p5[:, 4]])
        v.append(1 - ((D6 - P6) ** 2).sum() / ((D6 - D6.mean(0)) ** 2).sum())
    r2[var] = dict(mean=float(np.mean(v)), per_seed=[float(x) for x in v])
A.KEEP[:] = list(range(15))
out["r2_variance_weighted_test001"] = r2

lab = {i: k for k, v in sp.items() for i in v}
pd.DataFrame([dict(file=r["stem"], seed=r["seed"], family=r["family"], target_MPa=r["target"], rate=r["rate"],
                   rho0_label=r["rho0"], rho0_measured=10 ** r["log10rho"][0], set=lab.get(i, "-"))
              for i, r in enumerate(runs)]).to_csv("split_manifest_v11.csv", index=False)
json.dump(out, open("extra_checks_v11.json", "w"), indent=1)
print(json.dumps(out, indent=1))
