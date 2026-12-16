

import argparse, glob, json, os, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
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
INPUTS = ["s_xx", "s_yy", "s_zz", "s_yz", "s_zx", "s_xy", "d_xx", "d_yy", "d_zz", "d_yz", "d_zx", "d_xy",
          "log10_rate", "log10rho", "ep"]
NO_NOISE = list(range(6, 12))                      # rate direction is exact per run (as v9's loading flag)
KEEP = list(range(15))                             # input columns fed to the networks; state-variable ablation drops 13/14

# loading paths (family, rate in Pa/s, rho0 label) held out; seed 1234 unless stated
TEST_PATHS = [("001u", "6e13", "1.43e12"), ("001s", "6e13", "1.43e12"), ("111", "10.8e13", "1.238e12")]
VAL_PATHS = [("001u", "8e13", "2.055e12"), ("001s", "4e13", "9.5668e11")]
INTERP = [("001u", "7.2e13", "1.238e12"), ("001s", "7.2e13", "1.238e12")]



def parse(stem):
    p = stem.split("_")                       # e.g. Uniaxial_40Mpa_8e13_1.43e12[_s99], U111_60Mpa_9e13_1.43e12_s1234
    fam = {"uniaxial": "001u", "shear": "001s", "u111": "111"}[p[0].lower()]
    seed = int(p[4][1:]) if len(p) > 4 else 1234
    return dict(stem=stem, family=fam, target=float(p[1][:-3]), rate=p[2], rho0=p[3], seed=seed,
                path=(fam, p[2], p[3], seed))


def resample(df, meta, n=N_RESAMPLE):
    t = df["time(s)"].values.astype(float)
    tn = np.linspace(t[0], t[-1], n)
    dt = tn[1] - tn[0]
    f = lambda cols: np.column_stack([interp1d(t, df[c].values.astype(float), bounds_error=False,
                                               fill_value=(df[c].values[0], df[c].values[-1]))(tn) for c in cols])
    lr = np.log10(np.maximum(f([RHO_COL])[:, 0], 1e6))
    rr = np.zeros(n); rr[:-1] = np.diff(lr); rr[-1] = rr[-2]
    Lp = f(LP_COLS).reshape(-1, 3, 3); D = 0.5 * (Lp + Lp.transpose(0, 2, 1))
    Dp = np.stack([D[:, 0, 0], D[:, 1, 1], D[:, 2, 2], D[:, 1, 2], D[:, 0, 2], D[:, 0, 1]], 1)
    sig = f(SIG_COLS)
    tt = df["time(s)"].values; S = df[SIG_COLS].values
    sdot = (S * tt[:, None]).sum(0) / (tt ** 2).sum()          # constant-rate ramp: least-squares slope
    vm = vm6(sdot)
    return dict(meta, sig=sig, ep=f([EP_COL])[:, 0], log10rho=lr, rho_rate=rr / dt, Dp=Dp, dt=dt, t=tn,
                d=sdot / vm, log10_rate=np.log10(vm))


def vm6(v):                                       # von Mises magnitude of a Voigt symmetric tensor
    xx, yy, zz, yz, zx, xy = v
    return np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3 * (yz ** 2 + zx ** 2 + xy ** 2))


def load_dir(data_dir):
    runs = []
    for f in sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)):
        stem = Path(f).stem
        if not stem.lower().startswith(("uniaxial", "shear", "u111")):
            continue
        df = pd.read_csv(f, comment="#"); df.columns = [c.strip() for c in df.columns]
        runs.append(resample(df, parse(stem)))
    return runs


def split(runs, family, version="v10"):
    """v10: every seed != 1234 run is a new-network test run.
    v11: seed 99 is a second training network; seed 7 is the untouched new-network test; the [111] test path
    (10.8e13, 1.238e12) is tested on all its networks (seeds 1234, 99, 7). Grouping by path is kept: a seed-99 run
    on a validation, test or interpolation path goes to that set, never to training."""
    test_p, val_p = (VAL_PATHS, TEST_PATHS[:2]) if version == "v11d" else (TEST_PATHS, VAL_PATHS)
    key = lambda r: (r["family"], r["rate"], r["rho0"])
    s = dict(train=[], val=[], test=[], interp=[], realization=[], test111=[])
    for i, r in enumerate(runs):
        k = key(r)
        if k == TEST_PATHS[2] and (version in ("v11", "v11d") or r["seed"] == 1234):
            s["test111"].append(i)
        elif r["seed"] == 7 or (version == "v10" and r["seed"] != 1234):
            s["realization"].append(i)
        elif k in INTERP:
            s["interp"].append(i)
        elif k in test_p or k == TEST_PATHS[2]:
            s["test"].append(i)
        elif k in val_p:
            s["val"].append(i)
        elif r["family"] == "111" and family == "001":
            continue
        else:
            s["train"].append(i)
    return s


def features(r):
    n = len(r["ep"])
    return np.column_stack([r["sig"], np.tile(r["d"], (n, 1)), np.full(n, r["log10_rate"]),
                            r["log10rho"], r["ep"]])


def assemble(runs, idx):
    X = np.vstack([features(runs[i]) for i in idx])
    Ydp = np.vstack([runs[i]["Dp"][:, [0, 1, 3, 4, 5]] for i in idx])
    Yrho = np.concatenate([runs[i]["rho_rate"] for i in idx])[:, None]
    return X, Ydp, Yrho


def norm(X, EP_MAX):
    X = np.asarray(X, np.float64).copy()
    X[:, :6] /= STRESS_SCALE
    X[:, 12] -= SDOT_LOG_SHIFT
    X[:, 13] -= LOGRHO_SHIFT
    X[:, 14] /= EP_MAX
    return X[:, KEEP].astype(np.float32)


# cube symmetry
def cube_rotations():
    import itertools
    Q = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3))
            for i, (j, s) in enumerate(zip(perm, signs)):
                M[i, j] = s
            if np.isclose(np.linalg.det(M), 1.0):
                Q.append(M)
    return np.array(Q)                                # 24 proper rotations


def canonical_rotation(d):
    """Cube rotation that maps the rate direction d (Voigt) into the reference form used for training:
    the lexicographically largest (d_zz, d_xy, d_yz, d_zx, d_xx, d_yy) over the 24 rotations, identity preferred on ties.
    [001] tension along z, tau_xy shear and [111] tension are already in this form (identity)."""
    Qs = cube_rotations()
    Qs = np.concatenate([np.eye(3)[None], [q for q in Qs if not np.allclose(q, np.eye(3))]])
    T = np.array([[d[0], d[5], d[4]], [d[5], d[1], d[3]], [d[4], d[3], d[2]]])
    best, bestQ = None, None
    for q in Qs:
        R = q @ T @ q.T
        key = tuple(np.round([R[2, 2], R[0, 1], R[1, 2], R[0, 2], R[0, 0], R[1, 1]], 8))
        if best is None or key > best:
            best, bestQ = key, q
    return bestQ


def v2t(v):                                          
    xx, yy, zz, yz, zx, xy = [v[..., i] for i in range(6)]
    r0 = torch.stack([xx, xy, zx], -1); r1 = torch.stack([xy, yy, yz], -1); r2 = torch.stack([zx, yz, zz], -1)
    return torch.stack([r0, r1, r2], -2)


def t2v(T):
    return torch.stack([T[..., 0, 0], T[..., 1, 1], T[..., 2, 2], T[..., 1, 2], T[..., 0, 2], T[..., 0, 1]], -1)


def rotate(v, Q):                                     # Q (B,3,3), v (B,6): Q T Q^T
    return t2v(Q @ v2t(v) @ Q.transpose(1, 2))


def five_to_six(y):                                   # [xx,yy,yz,xz,xy] -> [xx,yy,zz,yz,zx,xy], trace-free
    return torch.stack([y[:, 0], y[:, 1], -(y[:, 0] + y[:, 1]), y[:, 2], y[:, 3], y[:, 4]], -1)


def augment(xb, yb, Qall, is_dp):
    Q = Qall[torch.randint(0, len(Qall), (len(xb),))]
    x = xb.clone()
    x[:, 0:6] = rotate(xb[:, 0:6], Q)
    x[:, 6:12] = rotate(xb[:, 6:12], Q)
    if is_dp:
        y6 = rotate(five_to_six(yb), Q)
        yb = y6[:, [0, 1, 3, 4, 5]]
    return x, yb


# model and training 
def mlp(in_dim, out_dim, hidden):
    layers, prev = [], in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.SiLU(), nn.Dropout(DROPOUT)]
        prev = h
    net = nn.Sequential(*layers, nn.Linear(prev, out_dim))
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    return net


def huber(delta):
    h = nn.HuberLoss(reduction="mean", delta=delta)
    return lambda p, y: h(p, y) / delta


def train(net, Xtr, Ytr, Xva, Yva, loss_fn, aug, is_dp, name):
    Xtr, Ytr, Xva, Yva = (torch.tensor(a) for a in (Xtr, Ytr, Xva, Yva))
    mask = torch.ones(Xtr.shape[1]); mask[NO_NOISE] = 0.0
    Qall = torch.tensor(cube_rotations(), dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=LR_INIT, weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=T0, T_mult=T_MULT, eta_min=LR_MIN)
    hist, best, best_state, wait, t0 = dict(train=[], val=[]), np.inf, None, 0, time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        net.train(); tot, nb = 0.0, 0
        for b in torch.randperm(len(Xtr)).split(BATCH_SIZE):
            xb, yb = Xtr[b], Ytr[b]
            if aug:
                xb, yb = augment(xb, yb, Qall, is_dp)
            xb = xb + torch.randn_like(xb) * INPUT_NOISE_STD * mask
            loss = loss_fn(net(xb), yb)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP); opt.step()
            tot, nb = tot + loss.item(), nb + 1
        net.eval()
        with torch.no_grad():
            va = float(np.mean([loss_fn(net(Xva[b]), Yva[b]).item() for b in torch.arange(len(Xva)).split(BATCH_SIZE)]))
        sch.step(epoch - 1)
        hist["train"].append(tot / nb); hist["val"].append(va)
        if va < best:
            best, wait, hist["best_epoch"] = va, 0, epoch
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
        if epoch == 1 or epoch % 100 == 0:
            print(f"  [{name}] epoch {epoch:4d} train={tot/nb:.5f} val={va:.5f} best={best:.5f} {time.time()-t0:.0f}s", flush=True)
        if wait >= ES_PATIENCE:
            break
    net.load_state_dict(best_state)
    print(f"  [{name}] stop at {epoch}, best val={best:.5f} @ {hist['best_epoch']}, {time.time()-t0:.0f}s", flush=True)
    return net.eval(), hist


# rollout (Algorithm 1) and errors 
def eps_rate(D6):
    xx, yy, zz, yz, xz, xy = D6.T
    return np.sqrt(2.0 / 3.0 * (xx**2 + yy**2 + zz**2 + 2 * (xy**2 + xz**2 + yz**2)))


def rotate_runs(Xb, Qs):
    """Rotate sigma and d of each run i by Qs[i] (3x3)."""
    for c in (slice(0, 6), slice(6, 12)):
        for i, Q in enumerate(Qs):
            T = v2t(torch.tensor(Xb[i, :, c]))
            Xb[i, :, c] = t2v(torch.tensor(Q, dtype=T.dtype) @ T @ torch.tensor(Q.T, dtype=T.dtype)).numpy()
    return Xb


def rollout(dp, rho, runs, st, Q=None, canon=False):
    """Fully coupled rollout. Q (3x3) optionally rotates sigma and d of every run (symmetry test). canon=True first maps
    each run into the reference frame (canonical_rotation of its rate direction); eps_eq and rho are frame-invariant."""
    R, N = len(runs), len(runs[0]["ep"])
    Xb = np.stack([features(r) for r in runs])
    if Q is not None:
        Xb = rotate_runs(Xb, [Q] * R)
    if canon:
        Xb = rotate_runs(Xb, [canonical_rotation(Xb[i, 0, 6:12]) for i in range(R)])
    dts = np.array([r["dt"] for r in runs])
    ep, lr = np.zeros((R, N)), np.zeros((R, N))
    ep[:, 0], lr[:, 0] = Xb[:, 0, 14], Xb[:, 0, 13]
    for k in range(N):
        x = Xb[:, k, :].copy(); x[:, 14] = ep[:, k]; x[:, 13] = lr[:, k]
        xn = torch.tensor(norm(x, st["EP_MAX"]))
        with torch.no_grad():
            d5 = dp(xn).numpy().astype(np.float64) * st["Y_dp_std"]
            rate = rho(xn).numpy()[:, 0].astype(np.float64) * st["Y_rho_std"]
        d6 = np.column_stack([d5[:, 0], d5[:, 1], -(d5[:, 0] + d5[:, 1]), d5[:, 2], d5[:, 3], d5[:, 4]])
        if k + 1 < N:
            ep[:, k + 1] = ep[:, k] + eps_rate(d6) * dts
            lr[:, k + 1] = lr[:, k] + rate * dts
    return ep, lr


def errors(runs, ep, lr):
    rows = []
    for i, r in enumerate(runs):
        et, rt = r["ep"], 10 ** r["log10rho"]
        e = np.abs(ep[i] - et) / np.maximum(np.abs(et), 1e-30); m = et >= EP_FLOOR
        rows.append(dict(stem=r["stem"], ep_all=e.mean(), ep_floor=e[m].mean(),
                         ep_by_final=np.mean(np.abs(ep[i] - et)) / abs(et[-1]),
                         ep_final=abs(ep[i, -1] - et[-1]) / abs(et[-1]),
                         rho=np.mean(np.abs(10 ** lr[i] - rt) / rt)))
    return pd.DataFrame(rows)


def load_model(out):
    global KEEP
    st = json.load(open(f"{out}/stats.json"))
    KEEP[:] = st.get("keep", list(range(15)))
    dp = mlp(len(KEEP), 5, DP_HIDDEN); dp.load_state_dict(torch.load(f"{out}/dpnet.pt")); dp.eval()
    rho = mlp(len(KEEP), 1, RHO_HIDDEN); rho.load_state_dict(torch.load(f"{out}/rhonet.pt")); rho.eval()
    return dp, rho, st


#main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--family", default="all", choices=["all", "001"])
    ap.add_argument("--aug", type=int, default=0)
    ap.add_argument("--eval_only", type=int, default=0)
    ap.add_argument("--split", default="v11", choices=["v10", "v11", "v11d"])
    ap.add_argument("--drop", default="none", choices=["none", "rho", "ep", "both"],
                    help="state-variable ablation: inputs log10 rho (13) and/or eps_eq (14) removed from both networks")
    a = ap.parse_args()
    KEEP[:] = [c for c in range(15) if c not in {"none": (), "rho": (13,), "ep": (14,), "both": (13, 14)}[a.drop]]
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(1); np.random.seed(a.seed); torch.manual_seed(a.seed)

    runs = load_dir(a.data)
    s = split(runs, a.family, a.split)
    print({k: len(v) for k, v in s.items()}, flush=True)

    if not a.eval_only:
        Xtr, Ytr_dp, Ytr_rho = assemble(runs, s["train"])
        Xva, Yva_dp, Yva_rho = assemble(runs, s["val"])
        std = Ytr_dp.std(0)
        sc = float(np.sqrt(np.mean(std ** 2)))                    # common Dp scale (v9 "phys")
        st = dict(Y_dp_std=sc, Y_rho_std=float(Ytr_rho.std()), EP_MAX=float(Xtr[:, 14].max()), inputs=INPUTS,
                  seed=a.seed, family=a.family, aug=a.aug, keep=list(KEEP), split=a.split, train=[runs[i]["stem"] + "_s%d" % runs[i]["seed"] for i in s["train"]],
                  val=[runs[i]["stem"] for i in s["val"]])
        json.dump(st, open(f"{a.out}/stats.json", "w"), indent=1)
        dp = mlp(len(KEEP), 5, DP_HIDDEN)
        print(f"DpNet in={len(KEEP)} params={sum(p.numel() for p in dp.parameters())}", flush=True)
        dp, hdp = train(dp, norm(Xtr, st["EP_MAX"]), (Ytr_dp / sc).astype(np.float32), norm(Xva, st["EP_MAX"]),
                        (Yva_dp / sc).astype(np.float32), huber(1.0 / sc), a.aug, True, "dp")
        rho = mlp(len(KEEP), 1, RHO_HIDDEN)
        print(f"RhoNet params={sum(p.numel() for p in rho.parameters())}", flush=True)
        rho, hrho = train(rho, norm(Xtr, st["EP_MAX"]), (Ytr_rho / st["Y_rho_std"]).astype(np.float32),
                          norm(Xva, st["EP_MAX"]), (Yva_rho / st["Y_rho_std"]).astype(np.float32),
                          huber(HUBER_DELTA), a.aug, False, "rho")
        torch.save(dp.state_dict(), f"{a.out}/dpnet.pt"); torch.save(rho.state_dict(), f"{a.out}/rhonet.pt")
        json.dump(dict(dp=hdp, rho=hrho), open(f"{a.out}/history.json", "w"))

    dp, rho, st = load_model(a.out)
    res, per = {}, []
    sets = dict(test001=s["test"], interp001=s["interp"], test111=s["test111"], realization=s["realization"],
                val=s["val"], train111=[i for i in s["train"] if runs[i]["family"] == "111"])
    for name, idx in sets.items():
        if not idx:
            continue
        rr = [runs[i] for i in idx]
        ep, lr = rollout(dp, rho, rr, st)
        df = errors(rr, ep, lr); df.insert(0, "set", name); df.insert(2, "seed_ddd", [r["seed"] for r in rr])
        per.append(df); res[name] = df.drop(columns=["set", "stem", "seed_ddd"]).mean().to_dict()
        np.savez_compressed(f"{a.out}/rollout_{name}.npz", ep=ep, log10rho=lr, stems=[r["stem"] for r in rr],
                            seeds=[r["seed"] for r in rr])
    # symmetry tests: the same unseen runs in a cube-equivalent frame. [001]: z->x, x->y, y->z (load along x, shear yz);
    # [111]: 90 deg about z (load along [-1 1 1]). Without and with canonicalisation (canon) at prediction time.
    Qx = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    Qz90 = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    for name, idx, Qr in [("test001", s["test"], Qx), ("test111", s["test111"], Qz90)]:
        rr = [runs[i] for i in idx]
        for canon in (False, True):
            ep, lr = rollout(dp, rho, rr, st, Q=Qr, canon=canon)
            tag = f"{name}_rotated" + ("_canon" if canon else "")
            df = errors(rr, ep, lr); df.insert(0, "set", tag); df.insert(2, "seed_ddd", [r["seed"] for r in rr])
            per.append(df); res[tag] = df.drop(columns=["set", "stem", "seed_ddd"]).mean().to_dict()
    pd.concat(per).to_csv(f"{a.out}/rollout_per_run.csv", index=False)
    json.dump(res, open(f"{a.out}/results.json", "w"), indent=1)
    for k, v in res.items():
        print(f"RESULT {k:16s} ep_all={100*v['ep_all']:6.2f}%  ep_floor={100*v['ep_floor']:6.2f}%  "
              f"ep_by_final={100*v['ep_by_final']:5.2f}%  rho={100*v['rho']:5.2f}%", flush=True)


if __name__ == "__main__":
    main()
