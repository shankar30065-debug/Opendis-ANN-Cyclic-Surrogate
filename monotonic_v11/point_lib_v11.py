
import sys, types, zipfile, pickle, json, os
import numpy as np
_t = types.ModuleType('torch'); _t.nn = types.ModuleType('torch.nn'); _t.nn.Module = object     # stub: ann_orient's data code needs no torch
sys.modules.setdefault('torch', _t); sys.modules.setdefault('torch.nn', _t.nn)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ann_orient as AO

MU, NU = 54.6e9, 0.324                         # DDD elastic constants (isotropic)
E = 2 * MU * (1 + NU)


def load_pt(path):
    z = zipfile.ZipFile(path); root = z.namelist()[0].split('/')[0]
    class St:
        def __init__(s, *a): pass
    class OD(dict): pass
    def rebuild(storage, off, size, stride, *a):
        arr = np.frombuffer(storage, dtype=np.float32)
        return np.lib.stride_tricks.as_strided(arr[off:], shape=size, strides=[4 * s for s in stride]).copy()
    class U(pickle.Unpickler):
        def find_class(s, mod, name):
            if name == '_rebuild_tensor_v2': return rebuild
            if name == 'OrderedDict': return OD
            if name.endswith('Storage'): return St
            return super().find_class(mod, name)
        def persistent_load(s, pid): return z.read(f'{root}/data/{pid[2]}')
    return U(z.open(f'{root}/data.pkl')).load()


def fwd(P, x):                                  
    h = x.astype(np.float32)
    for i, (W, b) in enumerate(P):
        h = h @ W.T + b
        if i < len(P) - 1: h = h / (np.float32(1) + np.exp(-h))
    return h


class Model:
    def __init__(s, d):
        s.st = json.load(open(f'{d}/stats.json')); assert s.st.get('keep', list(range(15))) == list(range(15))
        P = lambda f: (lambda sd: [(sd[f'{i}.weight'], sd[f'{i}.bias']) for i in sorted({int(k.split('.')[0]) for k in sd})])(load_pt(f'{d}/{f}'))
        s.dp, s.rho = P('dpnet.pt'), P('rhonet.pt')

    def rates(s, X):                            # X (n,15) physical inputs -> D6 (Voigt xx,yy,zz,yz,zx,xy), d log10 rho/dt
        xn = AO.norm(np.atleast_2d(X), s.st['EP_MAX'])
        d5 = fwd(s.dp, xn).astype(np.float64) * s.st['Y_dp_std']
        r = fwd(s.rho, xn)[:, 0].astype(np.float64) * s.st['Y_rho_std']
        return np.column_stack([d5[:, 0], d5[:, 1], -(d5[:, 0] + d5[:, 1]), d5[:, 2], d5[:, 3], d5[:, 4]]), r


def rollout_stress(M, runs):
    """ann_orient.rollout (Algorithm 1, stress-driven), numpy copy: sigma prescribed, eps_eq and log10 rho integrated."""
    R, N = len(runs), len(runs[0]['ep'])
    Xb = np.stack([AO.features(r) for r in runs]); dts = np.array([r['dt'] for r in runs])
    ep, lr = np.zeros((R, N)), np.zeros((R, N)); ep[:, 0], lr[:, 0] = Xb[:, 0, 14], Xb[:, 0, 13]
    for k in range(N):
        x = Xb[:, k].copy(); x[:, 14] = ep[:, k]; x[:, 13] = lr[:, k]
        D6, rr = M.rates(x)
        if k + 1 < N: ep[:, k + 1] = ep[:, k] + AO.eps_rate(D6) * dts; lr[:, k + 1] = lr[:, k] + rr * dts
    return ep, lr
