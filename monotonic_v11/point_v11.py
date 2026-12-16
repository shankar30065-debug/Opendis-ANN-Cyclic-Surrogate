import argparse, glob, os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from point_lib_v11 import AO, Model, MU, NU, E

PFAM = {'001u': [0, 0, 1, 0, 0, 0], '001s': [0, 0, 0, 0, 0, 1], '111': [1 / 3] * 6}     # Voigt [xx,yy,zz,yz,zx,xy]
W = np.array([1, 1, 1, 2, 2, 2.])                                                       # Voigt double contraction
def dot(a, b): return (a * b * W).sum(-1)
def compliance(sig):
    tr = sig[..., :3].sum(-1, keepdims=True)
    return np.concatenate([((1 + NU) * sig[..., :3] - NU * tr) / E, sig[..., 3:] / (2 * MU)], -1)
def rotv(v, Q):                                    # rotate Voigt vectors (n,6) by Q: Q T Q^T
    T = np.zeros(v.shape[:-1] + (3, 3)); idx = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    for k, (i, j) in enumerate(idx): T[..., i, j] = T[..., j, i] = v[..., k]
    R = Q @ T @ Q.T; return np.stack([R[..., i, j] for i, j in idx], -1)


def load(data, n=1000):
    """v11 runs resampled by ann_orient.resample (n points), plus the conjugate strain e_DDD and the DDD loaded stress s on the grid."""
    out = []
    for f in sorted(glob.glob(os.path.join(data, '**', '*.csv'), recursive=True)):
        stem = os.path.basename(f)[:-4]
        if not stem.lower().startswith(('uniaxial', 'shear', 'u111')): continue
        df = pd.read_csv(f, comment='#'); df.columns = [c.strip() for c in df.columns]
        r = AO.resample(df, AO.parse(stem), n)
        P = np.array(PFAM[r['family']]); assert np.allclose(r['d'] / np.abs(r['d']).max(), P / np.abs(P).max(), atol=1e-6), stem
        K = 1.0 / dot(P, compliance(P))
        t = df['time(s)'].values; Lp = df[AO.LP_COLS].values.reshape(-1, 3, 3); D = 0.5 * (Lp + Lp.transpose(0, 2, 1))
        Dp = np.stack([D[:, 0, 0], D[:, 1, 1], D[:, 2, 2], D[:, 1, 2], D[:, 0, 2], D[:, 0, 1]], 1)
        epP = np.cumsum(dot(P, Dp) * np.diff(np.r_[0.0, t]))           # P:eps^p, accumulated as DDD accumulates eps^p
        sP = dot(P, df[AO.SIG_COLS].values) / dot(P, P)                  # loaded stress s (sigma = s P)
        assert np.allclose(df[AO.SIG_COLS].values, sP[:, None] * P[None], atol=1e-3 * np.abs(sP).max()), stem
        r.update(P=P, K=K, s_ddd=np.interp(r['t'], t, sP), epP_ddd=np.interp(r['t'], t, epP))
        r['e'] = r['s_ddd'] / K + r['epP_ddd']
        out.append(r)
    return out


def point(M, runs, canon_Q=None, D_given=None, rr_given=None):
    
    R, N = len(runs), len(runs[0]['t'])
    P = np.array([r['P'] for r in runs]); d = np.array([r['d'] for r in runs]); K = np.array([r['K'] for r in runs])
    lrate = np.array([r['log10_rate'] for r in runs]); dt = np.array([r['dt'] for r in runs]); e = np.array([r['e'] for r in runs])
    if canon_Q is not None:
        P = np.array([rotv(p, Q) for p, Q in zip(P, canon_Q)]); d = np.array([rotv(x, Q) for x, Q in zip(d, canon_Q)])
    Qs = [AO.canonical_rotation(x) for x in d]                             # identity for every unrotated v11 run
    s, ep, lr, epP = (np.zeros((R, N)) for _ in range(4)); D = np.zeros((R, N, 6))
    s[:, 0] = [r['s_ddd'][0] for r in runs]; ep[:, 0] = [r['ep'][0] for r in runs]; lr[:, 0] = [r['log10rho'][0] for r in runs]
    epP[:, 0] = [r['epP_ddd'][0] for r in runs]
    for k in range(N - 1):
        if D_given is None:
            sig = s[:, k, None] * P
            x = np.column_stack([np.array([rotv(sig[i], Qs[i]) for i in range(R)]), np.array([rotv(d[i], Qs[i]) for i in range(R)]),
                                 lrate, lr[:, k], ep[:, k]])
            Dc, rr = M.rates(x); Dk = np.array([rotv(Dc[i], Qs[i].T) for i in range(R)])
        else:
            Dk, rr = D_given[:, k], rr_given[:, k]
        D[:, k] = Dk; pD = dot(P, Dk)
        s[:, k + 1] = s[:, k] + K * (e[:, k + 1] - e[:, k] - dt * pD)
        ep[:, k + 1] = ep[:, k] + dt * AO.eps_rate(Dk); lr[:, k + 1] = lr[:, k] + dt * rr; epP[:, k + 1] = epP[:, k] + dt * pD
    return dict(s=s, ep=ep, lr=lr, epP=epP, D=D, P=P)


def errors(runs, o):
    rows = []
    for i, r in enumerate(runs):
        sd, rt, et = r['s_ddd'], 10 ** r['log10rho'], r['ep']; m = sd > 5e6
        e_ep = np.abs(o['ep'][i] - et) / np.maximum(np.abs(et), 1e-30)
        pw = dot(o['s'][i, :-1, None] * o['P'][i], o['D'][i, :-1])
        q = np.diff(o['s'][i]) / r['dt'] * AO.vm6(o['P'][i]) / 10 ** r['log10_rate']                       # actual / label stress rate
        rows.append(dict(stem=r['stem'], net=r['seed'], s_err=100 * np.mean(np.abs(o['s'][i][m] - sd[m]) / sd[m]),
                         s_end_err=100 * (o['s'][i, -1] / sd[-1] - 1), rho_err=100 * np.mean(np.abs(10 ** o['lr'][i] - rt) / rt),
                         rho_end_err=100 * (10 ** o['lr'][i, -1] / rt[-1] - 1), ep_all=100 * e_ep.mean(),
                         ep_by_final=100 * np.mean(np.abs(o['ep'][i] - et)) / abs(et[-1]), epP_end_err=100 * (o['epP'][i, -1] / r['epP_ddd'][-1] - 1),
                         neg_power_steps=int((pw < 0).sum()), rate_ratio_median=float(np.median(q[m[1:]])) if m[1:].any() else np.nan))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--data', default='data_v11'); ap.add_argument('--models', default='models_v11'); ap.add_argument('--out', default='point_v11')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); pd.set_option('display.width', 250)
    runs = load(a.data); S = AO.split(runs, 'all', 'v11'); print({k: len(v) for k, v in S.items()})
    SETS = dict(test001=S['test'], interp001=S['interp'], test111=S['test111'], realization=S['realization'], val=S['val'], train=S['train'])
    M = {sd: Model(f'{a.models}/full_noaug_s{sd}') for sd in (42, 75, 120)}

    # 0. harness: DDD's own plastic rate along P (grid average of the DDD plastic strain) through the same update
    worst = 0.0
    for name, idx in SETS.items():
        rr = [runs[i] for i in idx]; Dg = np.zeros((len(rr), 1000, 6)); rg = np.zeros((len(rr), 1000))
        for j, r in enumerate(rr):
            pD = np.diff(r['epP_ddd']) / r['dt']; Dg[j, :-1] = pD[:, None] * r['P'] / dot(r['P'], r['P'])   # any D with P:D = pD
            rg[j, :-1] = np.diff(r['log10rho']) / r['dt']
        o = point(None, rr, D_given=Dg, rr_given=rg)
        worst = max(worst, max(np.max(np.abs(o['s'][j] - r['s_ddd'])) for j, r in enumerate(rr)))
        assert all(np.allclose(o['lr'][j], r['log10rho']) for j, r in enumerate(rr))
    CHK = dict(harness_max_dsig_MPa=worst / 1e6)
    print(f'0 harness: DDD plastic rate through the update returns the DDD stress to {worst / 1e6:.2e} MPa (93 runs), and the DDD density exactly')

    # 1. strain-driven point, every set, three seeds
    allrows, traj = [], {}
    for sd, Mo in M.items():
        for name, idx in SETS.items():
            rr = [runs[i] for i in idx]; o = point(Mo, rr); df = errors(rr, o); df.insert(0, 'set', name); df.insert(0, 'seed', sd); allrows.append(df)
            if name != 'train':
                for j, r in enumerate(rr): traj[f'{sd}|{r["stem"]}_s{r["seed"]}'] = np.c_[r['e'], o['s'][j], 10 ** o['lr'][j], o['ep'][j], r['s_ddd'], 10 ** r['log10rho'], r['ep']]
    A = pd.concat(allrows); A.to_csv(f'{a.out}/point_per_run.csv', index=False); np.savez_compressed(f'{a.out}/point_traj.npz', **traj)
    cols = ['s_err', 'rho_err', 'ep_all', 'ep_by_final']
    T = A.groupby(['set', 'seed'])[cols].mean().groupby('set').agg(['mean', 'std']).round(2)
    T.columns = [f'{c}_{s}' for c, s in T.columns]; T.to_csv(f'{a.out}/point_summary.csv'); print('1 strain-driven point (mean over runs; mean and std over seeds):'); print(T.to_string())
    print(f'  plastic power sigma:D^p < 0 in {A[A.set != "train"].neg_power_steps.sum()} of {len(A[A.set != "train"]) * 999} steps (held-out sets, 3 seeds)')
    q = A[A.set != 'train'].rate_ratio_median
    T2 = np.load(f'{a.out}/point_traj.npz'); smin = min(T2[k][:, 1].min() for k in T2.files)
    lastneg = max((np.where(T2[k][:, 1] < 0)[0].max() if (T2[k][:, 1] < 0).any() else -1) for k in T2.files)
    CHK.update(neg_power_steps=int(A[A.set != 'train'].neg_power_steps.sum()), steps=int(len(A[A.set != 'train']) * 999), min_stress_MPa=smin / 1e6,
               last_step_with_negative_stress=int(lastneg), rate_ratio_median=float(q.median()), rate_ratio_min=float(q.min()), rate_ratio_max=float(q.max()))
    print(f'  actual/label stress rate, median over the held-out runs: {q.median():.3f} (range {q.min():.3f}-{q.max():.3f})')
    print('  per run, held-out, mean over seeds:'); print(A[A.set != 'train'].groupby(['set', 'stem', 'net'])[['s_err', 's_end_err', 'rho_err', 'rho_end_err', 'ep_all', 'epP_end_err']].mean().round(2).to_string())

    # 2. time step: 4000-point grid vs 1000 on the held-out runs (seed 42)
    runs4 = load(a.data, 4000); ho = [i for k in ('test', 'interp', 'test111', 'realization', 'val') for i in S[k]]
    o1 = point(M[42], [runs[i] for i in ho]); o4 = point(M[42], [runs4[i] for i in ho])
    dmax = max(np.max(np.abs(np.interp(runs[i]['t'], runs4[i]['t'], o4['s'][j]) - o1['s'][j])) / runs[i]['s_ddd'].max() for j, i in enumerate(ho))
    drho = max(abs(o4['lr'][j, -1] - o1['lr'][j, -1]) * np.log(10) for j in range(len(ho)))
    CHK.update(dt_max_dsig_pct=100 * dmax, dt_max_drho_end_pct=100 * drho)
    print(f'2 time step (seed 42, 23 held-out runs): 4000 vs 1000 points, max |d s|/s_max = {100 * dmax:.3f} %, max end |d rho|/rho = {100 * drho:.3f} %')

    # 3. cube symmetry: the [001] test loads applied along x (z->x, x->y, y->z) and the [111] test loads along [-1 1 1]
    Qx = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]); Qz = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    for name, Q in (('test', Qx), ('test111', Qz)):
        rr = [runs[i] for i in S[name]]; o0 = point(M[42], rr); oq = point(M[42], rr, canon_Q=[Q] * len(rr))
        CHK[f'symmetry_{name}_max_dsig_MPa'] = float(np.max(np.abs(oq['s'] - o0['s'])) / 1e6); CHK[f'symmetry_{name}_max_dlog10rho'] = float(np.max(np.abs(oq['lr'] - o0['lr'])))
        print(f'3 symmetry, {name} rotated (seed 42): max |d s| = {np.max(np.abs(oq["s"] - o0["s"])) / 1e6:.2e} MPa, max |d log10 rho| = {np.max(np.abs(oq["lr"] - o0["lr"])):.2e}')
    json.dump(CHK, open(f'{a.out}/point_checks_v11.json', 'w'), indent=1)
    print('written to', a.out)
