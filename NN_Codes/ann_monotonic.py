

# DpNet + RhoNet surrogate for stress-controlled DDD loading.


import argparse, json, os, re, time, zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.interpolate import interp1d

N_RESAMPLE = 1000
STRESS_SCALE, LOGRHO_SHIFT, SDOT_LOG_SHIFT = 55.0e6, 12.0, 13.76
DP_HIDDEN, RHO_HIDDEN, DROPOUT = [128, 256, 128, 64], [128, 128, 64, 32], 0.05
BATCH_SIZE, MAX_EPOCHS, LR_INIT, T0, T_MULT, LR_MIN = 512, 2500, 3e-4, 100, 2, 1e-6
ES_PATIENCE, WEIGHT_DECAY, GRAD_CLIP, INPUT_NOISE_STD, HUBER_DELTA = 250, 1e-4, 5.0, 0.01, 1.0
EP_FLOOR = 2e-5

LP_COLS = ["Lpxx", "Lpxy", "Lpxz", "Lpyx", "Lpyy", "Lpyz", "Lpzx", "Lpzy", "Lpzz"]
SIG_COLS = ["s_xx(Pa)", "s_yy(Pa)", "s_zz(Pa)", "s_yz(Pa)", "s_zx(Pa)", "s_xy(Pa)"]
EP_COL, RHO_COL = "ep_eq(-)", "density(1/m^2)"

# base feature order (as in v8): 6 stresses, sigma_dot, log10rho, loading, ep_eq
BASE = ["s_xx", "s_yy", "s_zz", "s_yz", "s_zx", "s_xy", "sigma_dot", "log10rho", "loading", "ep"]

TEST_CELL_SPECS = [(40, "4e13", "1.43e12"), (40, "6e13", "1.43e12"), (40, "8e13", "1.43e12"),
                   (40, "6e13", "2.055e12"), (40, "6e13", "9.5668e11"), (30, "8e13", "2.055e12"),
                   (50, "8e13", "9.5668e11"), (55, "8e13", "1.43e12")]
VAL_CELL_SPECS = [(30, "4e13", "1.43e12"), (40, "4e13", "9.5668e11"),
                  (50, "6e13", "2.055e12"), (55, "6e13", "9.5668e11")]


# data pipeline 
def parse_filename(name):
    stem = Path(name).stem
    loading = 0 if re.search(r'(?i)uniaxial', stem) else 1 if re.search(r'(?i)shear', stem) else -1
    nums = [float(x) for x in re.findall(r'[\d]+(?:\.[\d]+)?(?:e[+-]?[\d]+)?', stem, re.IGNORECASE)]
    target = sdot = rho0 = None
    for n in nums:
        if 10 <= n <= 200 and target is None:
            target = n * 1e6
        elif 1e12 <= n <= 1e14 and sdot is None:
            sdot = n
        elif 1e10 <= n <= 1e13 and rho0 is None:
            rho0 = n
    return dict(stem=stem, loading=loading, sigma_dot=sdot, rho0=rho0, cell_key=(target, sdot, rho0))


def resample_run(df, meta, n_points):
    t = df["time(s)"].values.astype(float)
    t_new = np.linspace(t[0], t[-1], n_points)
    dt = t_new[1] - t_new[0]

    def interp(cols):
        arr = df[cols].values.astype(float)
        return np.column_stack([interp1d(t, arr[:, j], kind="linear", bounds_error=False,
                                         fill_value=(arr[0, j], arr[-1, j]))(t_new)
                                for j in range(arr.shape[1])])

    rho = np.maximum(interp([RHO_COL]).reshape(-1), 1e6)
    log10rho = np.log10(rho)
    dl = np.zeros(n_points)
    dl[:-1] = log10rho[1:] - log10rho[:-1]
    dl[-1] = dl[-2]
    Lp = interp(LP_COLS).reshape(-1, 3, 3)
    D = 0.5 * (Lp + Lp.transpose(0, 2, 1))
    Dp = np.stack([D[:, 0, 0], D[:, 1, 1], D[:, 2, 2], D[:, 1, 2], D[:, 0, 2], D[:, 0, 1]], axis=1)
    return dict(sig=interp(SIG_COLS), ep=interp([EP_COL]).reshape(-1), log10rho=log10rho,
                rho_rate=dl / dt, Dp=Dp, dt=dt, stem=meta["stem"], loading=float(meta["loading"]),
                sigma_dot=meta["sigma_dot"], cell_key=meta["cell_key"])


def _find_cell(keys, target_mpa, rate_str, rho0_str):
    rate = {"4e13": 4e13, "6e13": 6e13, "8e13": 8e13}[rate_str]
    rho0 = {"1.43e12": 1.43e12, "2.055e12": 2.055e12, "9.5668e11": 9.5668e11}[rho0_str]
    for k in keys:
        if abs(k[0] - target_mpa * 1e6) < 1 and abs(k[1] - rate) / rate < 1e-6 and abs(k[2] - rho0) / rho0 < 1e-3:
            return k


def cell_grouped_split(runs):
    cells = defaultdict(list)
    for i, r in enumerate(runs):
        cells[r["cell_key"]].append(i)
    test_k = [_find_cell(cells, *s) for s in TEST_CELL_SPECS]
    val_k = [_find_cell(cells, *s) for s in VAL_CELL_SPECS]
    test = [i for k in test_k for i in cells[k]]
    val = [i for k in val_k for i in cells[k]]
    train = [i for i in range(len(runs)) if i not in set(test) | set(val)]
    assert (len(train), len(val), len(test)) == (44, 8, 16)
    return train, val, test


def load_runs(zip_path, n_points=N_RESAMPLE):
    runs = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(n for n in zf.namelist() if n.lower().endswith(".csv") and not n.startswith("__")):
            with zf.open(name) as f:
                df = pd.read_csv(f, comment="#")
            df.columns = [c.strip() for c in df.columns]
            runs.append(resample_run(df, parse_filename(name), n_points))
    return runs


def base_features(r):
    n = len(r["ep"])
    return np.column_stack([r["sig"], np.full(n, r["sigma_dot"]), r["log10rho"],
                            np.full(n, r["loading"]), r["ep"]])


def assemble(runs, idx):
    X = np.vstack([base_features(runs[i]) for i in idx]).astype(np.float32)
    dt = np.concatenate([np.full(len(runs[i]["ep"]), runs[i]["dt"]) for i in idx]).astype(np.float32)
    Ydp = np.vstack([runs[i]["Dp"][:, [0, 1, 3, 4, 5]] for i in idx]).astype(np.float32)
    Yrho = np.concatenate([runs[i]["rho_rate"] for i in idx]).astype(np.float32)[:, None]
    return X, dt, Ydp, Yrho


#  features 
class Features:
    def __init__(self, drop, use_dt, EP_MAX, dt_mu, dt_sd):
        removed = {"none": [], "ep": ["ep"], "rho": ["log10rho"], "both": ["log10rho", "ep"]}[drop]
        self.cols = [c for c in BASE if c not in removed]
        self.use_dt, self.EP_MAX, self.dt_mu, self.dt_sd = use_dt, EP_MAX, dt_mu, dt_sd
        self.load_col = self.cols.index("loading")

    def norm(self, Xb, dt, rho_net):
        X = Xb.astype(np.float64).copy()
        X[:, :6] /= STRESS_SCALE
        X[:, 6] = np.log10(np.abs(X[:, 6]) + 1e-40) - SDOT_LOG_SHIFT
        X[:, 7] -= LOGRHO_SHIFT
        X[:, 8] = 2.0 * X[:, 8] - 1.0
        X[:, 9] /= (self.EP_MAX + 1e-40)
        X = X[:, [BASE.index(c) for c in self.cols]]
        if rho_net and self.use_dt:
            X = np.column_stack([X, (np.log10(np.maximum(np.asarray(dt, np.float64), 1e-40)) - self.dt_mu) / (self.dt_sd + 1e-40)])
        return X.astype(np.float32)

    def no_noise(self, rho_net):
        return [self.load_col] + ([len(self.cols)] if rho_net and self.use_dt else [])


def mlp(in_dim, out_dim, hidden):
    layers, prev = [], in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.SiLU(), nn.Dropout(DROPOUT)]
        prev = h
    net = nn.Sequential(*layers, nn.Linear(prev, out_dim))
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    return net


def make_loss(Y_std, delta=HUBER_DELTA):
    w = 1.0 / (np.asarray(Y_std, np.float32).reshape(-1) + 1e-40)
    w = torch.tensor(w / w.sum() * len(w), dtype=torch.float32)
    huber = nn.HuberLoss(reduction="none", delta=delta)
    return lambda p, y: (huber(p, y) * w).mean() / delta  

def train(net, Xtr, Ytr, Xva, Yva, loss_fn, no_noise, name):
    Xtr, Ytr, Xva, Yva = (torch.tensor(a) for a in (Xtr, Ytr, Xva, Yva))
    mask = torch.ones(Xtr.shape[1])
    mask[no_noise] = 0.0
    opt = torch.optim.Adam(net.parameters(), lr=LR_INIT, weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=T0, T_mult=T_MULT, eta_min=LR_MIN)
    hist, best, best_state, wait, t0 = dict(train=[], val=[], lr=[]), np.inf, None, 0, time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        net.train()
        tot, nb = 0.0, 0
        for b in torch.randperm(len(Xtr)).split(BATCH_SIZE):
            xb = Xtr[b] + torch.randn(len(b), Xtr.shape[1]) * INPUT_NOISE_STD * mask
            loss = loss_fn(net(xb), Ytr[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        net.eval()
        with torch.no_grad():
            va = float(np.mean([loss_fn(net(Xva[b]), Yva[b]).item()
                                for b in torch.arange(len(Xva)).split(BATCH_SIZE)]))
        sch.step(epoch - 1)  
        hist["train"].append(tot / nb), hist["val"].append(va), hist["lr"].append(opt.param_groups[0]["lr"])
        if va < best:
            best, wait, hist["best_epoch"] = va, 0, epoch
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
        if epoch == 1 or epoch % 100 == 0:
            print(f"  [{name}] epoch {epoch:4d} train={tot/nb:.5f} val={va:.5f} best={best:.5f} "
                  f"wait={wait} {time.time()-t0:.0f}s", flush=True)
        if wait >= ES_PATIENCE:
            break
    net.load_state_dict(best_state)
    print(f"  [{name}] stop at {epoch}, best val={best:.5f} @ epoch {hist['best_epoch']}", flush=True)
    return net.eval(), hist


#  evaluation
def predict(net, X):
    with torch.no_grad():
        return net(torch.tensor(X)).numpy().astype(np.float64)


def eps_rate(D6):
    xx, yy, zz, yz, xz, xy = D6.T
    return np.sqrt(2.0 / 3.0 * (xx**2 + yy**2 + zz**2 + 2 * (xy**2 + xz**2 + yz**2)))


def to6(D5):
    return np.column_stack([D5[:, 0], D5[:, 1], -(D5[:, 0] + D5[:, 1]), D5[:, 2], D5[:, 3], D5[:, 4]])


def power(sig, D6):  # sigma : Dp, off-diagonal terms counted twice
    return (sig[:, 0] * D6[:, 0] + sig[:, 1] * D6[:, 1] + sig[:, 2] * D6[:, 2]
            + 2 * (sig[:, 3] * D6[:, 3] + sig[:, 4] * D6[:, 4] + sig[:, 5] * D6[:, 5]))


def rollout(dp, rho, F, runs, Ydp_std, Yrho_std, mode):
    """Batched over runs (all with the same number of points). mode 'A': DDD density fed
    to DpNet; mode 'B': fully coupled. Returns ep_pred, log10rho_pred, Dp6_pred of shape (R, N[,6])."""
    R, N = len(runs), len(runs[0]["ep"])
    Xb = np.stack([base_features(r) for r in runs])           # (R, N, 10)
    dts = np.array([r["dt"] for r in runs])
    ep, lr = np.zeros((R, N)), np.zeros((R, N))
    ep[:, 0], lr[:, 0] = Xb[:, 0, 9], Xb[:, 0, 7]
    D6 = np.zeros((R, N, 6))
    for k in range(N):
        x = Xb[:, k, :].copy()
        x[:, 9] = ep[:, k]
        x[:, 7] = lr[:, k] if mode == "B" else Xb[:, k, 7]
        d6 = to6(predict(dp, F.norm(x, dts, False)) * Ydp_std)
        D6[:, k] = d6
        xr = x.copy()
        xr[:, 7] = lr[:, k]
        rate = predict(rho, F.norm(xr, dts, True))[:, 0] * Yrho_std
        if k + 1 < N:
            ep[:, k + 1] = ep[:, k] + eps_rate(d6) * dts
            lr[:, k + 1] = lr[:, k] + rate * dts
    return ep, lr, D6


def rollout_errors(runs, ep, lr):
    rows = []
    for i, r in enumerate(runs):
        et, rt = r["ep"], 10 ** r["log10rho"]
        e = np.abs(ep[i] - et) / np.maximum(np.abs(et), 1e-30)
        m = et >= EP_FLOOR
        er = np.abs(10 ** lr[i] - rt) / rt
        rows.append(dict(stem=r["stem"], ep_mean_nofloor=e.mean(), ep_mean_floor=e[m].mean(),
                         ep_mean_by_final=np.mean(np.abs(ep[i] - et)) / abs(et[-1]),
                         ep_max_floor=e[m].max(), ep_final=abs(ep[i, -1] - et[-1]) / abs(et[-1]),
                         rho_mean=er.mean(), rho_max=er.max()))
    return pd.DataFrame(rows)


def power_stats(P):
    pos, neg = P[P > 0], P[P < 0]
    return dict(frac_neg=float((P < 0).mean()),
                maxneg_over_medpos=float(np.abs(neg).max() / np.median(pos)) if len(neg) else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--drop", default="none", choices=["none", "ep", "rho", "both"])
    ap.add_argument("--dt", type=int, default=0)
    ap.add_argument("--dploss", default="phys", choices=["std_w", "std", "common", "phys"],
                    help="std_w: per-component std scaling + 1/std weights (v8 main term); "
                         "std: per-component std scaling, equal weights; "
                         "common: one common scale for all components, equal weights; "
                         "phys: as common, with Huber delta = 1 s^-1 (L1-like, v8's effective loss)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(1)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    runs = load_runs(a.zip)
    itr, iva, ite = cell_grouped_split(runs)
    (Xtr, dttr, Ytr_dp, Ytr_rho), (Xva, dtva, Yva_dp, Yva_rho), (Xte, dtte, Yte_dp, Yte_rho) = \
        (assemble(runs, i) for i in (itr, iva, ite))

    Ydp_std = Ytr_dp.std(axis=0).astype(np.float64)
    if a.dploss in ("common", "phys"):
        Ydp_std = np.full(5, np.sqrt(np.mean(Ydp_std ** 2)))
    Yrho_std = float(Ytr_rho.std())
    EP_MAX = float(Xtr[:, 9].max())
    dl = np.log10(np.maximum(dttr, 1e-40))
    F = Features(a.drop, bool(a.dt), EP_MAX, float(dl.mean()), float(dl.std()))
    stats = dict(Y_dp_std=Ydp_std.tolist(), Y_rho_std=Yrho_std, EP_MAX=EP_MAX, DT_LOG_MEAN=F.dt_mu,
                 DT_LOG_STD=F.dt_sd, inputs_dp=F.cols, inputs_rho=F.cols + (["dt"] if a.dt else []),
                 seed=a.seed, drop=a.drop, use_dt=a.dt, dploss=a.dploss, test_runs=[runs[i]["stem"] for i in ite])
    json.dump(stats, open(f"{a.out}/stats.json", "w"), indent=1)

    nd = lambda X, dt, rn: F.norm(X, dt, rn)
    dp = mlp(len(F.cols), 5, DP_HIDDEN)
    print(f"DpNet inputs={F.cols} params={sum(p.numel() for p in dp.parameters())}", flush=True)
    dp, hdp = train(dp, nd(Xtr, dttr, False), (Ytr_dp / Ydp_std).astype(np.float32),
                    nd(Xva, dtva, False), (Yva_dp / Ydp_std).astype(np.float32),
                    make_loss(Ydp_std if a.dploss == "std_w" else np.ones(5),
                              1.0 / Ydp_std[0] if a.dploss == "phys" else HUBER_DELTA), F.no_noise(False), "dp")
    rho = mlp(len(F.cols) + int(bool(a.dt)), 1, RHO_HIDDEN)
    print(f"RhoNet params={sum(p.numel() for p in rho.parameters())} dt_input={bool(a.dt)}", flush=True)
    rho, hrho = train(rho, nd(Xtr, dttr, True), (Ytr_rho / Yrho_std).astype(np.float32),
                      nd(Xva, dtva, True), (Yva_rho / Yrho_std).astype(np.float32),
                      nn.HuberLoss(delta=HUBER_DELTA), F.no_noise(True), "rho")
    torch.save(dp.state_dict(), f"{a.out}/dpnet.pt")
    torch.save(rho.state_dict(), f"{a.out}/rhonet.pt")
    json.dump(dict(dp=hdp, rho=hrho), open(f"{a.out}/history.json", "w"))

    # one-step accuracy
    res = dict(dp_best_epoch=hdp["best_epoch"], rho_best_epoch=hrho["best_epoch"])
    for split, X, dt, Ydp, Yrho in [("train", Xtr, dttr, Ytr_dp, Ytr_rho), ("val", Xva, dtva, Yva_dp, Yva_rho),
                                    ("test", Xte, dtte, Yte_dp, Yte_rho)]:
        p6, t6 = to6(predict(dp, nd(X, dt, False)) * Ydp_std), to6(Ydp.astype(np.float64))
        ssr, sst = ((t6 - p6) ** 2).sum(0), ((t6 - t6.mean(0)) ** 2).sum(0)
        res[f"r2_{split}"] = (1 - ssr / sst).tolist()
        res[f"r2w_{split}"] = float(1 - ssr.sum() / sst.sum())
        pr = predict(rho, nd(X, dt, True))[:, 0] * Yrho_std
        res[f"rho_r2_{split}"] = float(1 - ((Yrho[:, 0] - pr) ** 2).sum() / ((Yrho[:, 0] - Yrho[:, 0].mean()) ** 2).sum())
        if split == "test":
            rms = np.sqrt((t6 ** 2).mean(0))
            res["test_rms"], res["test_mae"] = rms.tolist(), np.abs(t6 - p6).mean(0).tolist()
            res["test_mae_over_rms"] = (np.abs(t6 - p6).mean(0) / rms).tolist()

    # rollouts on the 1000-point grid
    test_runs = [runs[i] for i in ite]
    sig = np.stack([r["sig"] for r in test_runs])
    for mode in ["A", "B"]:
        ep, lr, D6 = rollout(dp, rho, F, test_runs, Ydp_std, Yrho_std, mode)
        df = rollout_errors(test_runs, ep, lr)
        df.to_csv(f"{a.out}/rollout_mode{mode}_per_run.csv", index=False)
        res[f"mode{mode}"] = df.drop(columns="stem").mean().to_dict()
        if mode == "B":
            np.savez_compressed(f"{a.out}/rollout_modeB.npz", ep=ep, log10rho=lr, D6=D6,
                                stems=[r["stem"] for r in test_runs])
            res["power_pred"] = power_stats(power(sig.reshape(-1, 6), D6.reshape(-1, 6)))
    res["power_ddd_grid"] = power_stats(power(sig.reshape(-1, 6), np.vstack([r["Dp"] for r in test_runs])))

    # grid-dependence check: same test runs resampled on other grids
    for n in [500, 2000]:
        rr = load_runs(a.zip, n)
        rr = [rr[i] for i in ite]
        ep, lr, _ = rollout(dp, rho, F, rr, Ydp_std, Yrho_std, "B")
        res[f"modeB_N{n}"] = rollout_errors(rr, ep, lr).drop(columns="stem").mean().to_dict()

    json.dump(res, open(f"{a.out}/results.json", "w"), indent=1)
    b = res["modeB"]
    print(f"RESULT seed={a.seed} drop={a.drop} dt={a.dt} dploss={a.dploss} | ModeB ep={100*b['ep_mean_nofloor']:.2f}% "
          f"(floor {100*b['ep_mean_floor']:.2f}%) rho={100*b['rho_mean']:.2f}% | ModeA ep="
          f"{100*res['modeA']['ep_mean_nofloor']:.2f}%", flush=True)


if __name__ == "__main__":
    main()
