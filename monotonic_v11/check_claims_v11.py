# Compares every model number quoted in the paper with the files written by the other scripts.
#   python check_claims_v11.py      (after ann_orient.py --eval_only 1 for all 12 models, diagnostics_v11.py,
#                                    ablation_v11.py, evaluate_v11.py and extra_checks_v11.py)
# A claim passes when the recomputed value, rounded as in the paper, equals the printed value.
import json, sys
import numpy as np, pandas as pd

SEEDS = (42, 75, 120)
res = {s: json.load(open(f"models_v11/full_noaug_s{s}/results.json")) for s in SEEDS}
abl = {(v, s): json.load(open(f"models_v11_abl/{v}_s{s}/results.json")) for v in ("ep", "rho", "both") for s in SEEDS}
D = json.load(open("diagnostics_v11.json")); X = json.load(open("extra_checks_v11.json"))
T = pd.read_csv("per_run_v11_table.csv", header=[0, 1], index_col=[0, 1, 2])
C = pd.read_csv("surrogate_vs_ddd_twins_v11.csv")
rows = []


def claim(where, paper, value, dec):
    ok = abs(round(float(value), dec) - paper) < 0.5 * 10 ** -dec + 1e-9
    rows.append(dict(where=where, paper=paper, recomputed=round(float(value), dec + 2), ok=ok))


def ms(get, sets=SEEDS):                       # mean and sample std over training seeds, in %
    v = np.array([100 * get(s) for s in sets]); return v.mean(), v.std(ddof=1)


def both(where, get, m, s, dec=2):
    a, b = ms(get); claim(where + " mean", m, a, dec); claim(where + " std", s, b, dec)


# Table 12 (full surrogate), Sec. 5.7 and abstract: unseen [001] paths; per-seed values are checks, not printed in the paper
for s, e, f, fi, r in ((42, 11.98, 11.78, 2.10, 2.50), (75, 10.79, 10.60, 2.22, 2.41), (120, 12.96, 12.97, 2.49, 2.34)):
    for k, p in (("ep_all", e), ("ep_floor", f), ("ep_by_final", fi), ("rho", r)):
        claim(f"per-seed check (not printed) seed {s} {k}", p, 100 * res[s]["test001"][k], 2)
for k, m, s in (("ep_all", 11.91, 1.08), ("ep_floor", 11.78, 1.19), ("ep_by_final", 2.27, 0.20), ("rho", 2.42, 0.08)):
    both(f"Table 12 / Sec. 5.7 {k}", lambda q, k=k: res[q]["test001"][k], m, s)
# other sets
for st, k, m, s in (("val", "ep_all", 6.89, 1.48), ("val", "rho", 1.98, 0.06), ("realization", "ep_all", 9.96, 1.09),
                    ("realization", "rho", 2.64, 0.11), ("test111", "ep_all", 13.06, 1.94), ("test111", "rho", 2.31, 0.17),
                    ("interp001", "ep_all", 13.60, 0.66)):
    both(f"{st} {k}", lambda q, st=st, k=k: res[q][st][k], m, s)
claim("Table S1 train111 ep_all mean", 11.50, ms(lambda q: res[q]["train111"]["ep_all"])[0], 2)
# Sec. 5.6 equivariance
both("rotated [001] without frame", lambda q: res[q]["test001_rotated"]["ep_all"], 54.87, 1.85)
for q in SEEDS:
    for st in ("test001", "test111"):
        for k in ("ep_all", "rho"):
            claim(f"equivariance check (not printed): {st}_rotated_canon = {st}, seed {q}, {k}", round(100 * res[q][st][k], 6),
                  100 * res[q][f"{st}_rotated_canon"][k], 6)
claim("rotated [111] without frame, seed 42, ep", 39.6, 100 * res[42]["test111_rotated"]["ep_all"], 1)
claim("rotated [111] without frame, seed 42, rho", 20.3, 100 * res[42]["test111_rotated"]["rho"], 1)
claim("rotated [111] with frame, seed 42, ep", 15.3, 100 * res[42]["test111_rotated_canon"]["ep_all"], 1)
claim("rotated [111] with frame, seed 42, rho", 2.1, 100 * res[42]["test111_rotated_canon"]["rho"], 1)
# Sec. 5.7 diagnostics
for name, key, i, p in (("DDD density fed to DpNet", "ddd_rho_diag_ep_all", 0, 12.31),
                        ("DDD density fed to DpNet std", "ddd_rho_diag_ep_all", 1, 1.09)):
    claim(name, p, D[key]["test"][i], 2)
for n, m1, s1, m2, s2 in ((500, 12.04, 1.08, 2.48, 0.08), (2000, 11.84, 1.09, 2.39, 0.08)):
    g = D[f"grid_{n}"]["test"]
    claim(f"grid {n} ep mean", m1, g["ep_all"][0], 2); claim(f"grid {n} ep std", s1, g["ep_all"][1], 2)
    claim(f"grid {n} rho mean", m2, g["rho"][0], 2); claim(f"grid {n} rho std", s2, g["rho"][1], 2)
claim("negative plastic power steps", 0, D["plastic_power_negative_steps"][0], 0)
claim("plastic power steps checked", 104895, D["plastic_power_negative_steps"][1], 0)
claim("largest [001] test error (uniaxial 30 MPa)", 16.0,
      T.loc[("test", "Uniaxial_30Mpa_6e13_1.43e12", 1234), ("ep_all", "mean")], 1)
# Table 9 and Sec. 5.2
paper_r2 = {"train": [0.968, 0.944, 0.971, 0.930, 0.930, 0.981, 0.954, 0.967, 0.665],
            "val": [0.977, 0.982, 0.986, -0.444, 0.678, 0.883, 0.677, 0.978, None],
            "test001": [0.974, 0.879, 0.950, -0.204, 0.401, 0.968, 0.661, 0.943, 0.676],
            "test111": [-0.622, 0.258, -0.039, 0.979, 0.982, 0.979, 0.423, 0.716, 0.619]}
keys = ["Dxx", "Dyy", "Dzz", "Dyz", "Dxz", "Dxy", "unweighted", "variance_weighted", "rho_net"]
for st, vals in paper_r2.items():
    for k, p in zip(keys, vals):
        if p is not None:
            claim(f"Table 9 R2 {st} {k}", p, D["r2_seed42"][st][k], 3)
for s, p in ((42, 65), (75, 103), (120, 103)):
    claim(f"best epoch DpNet seed {s}", p, D["best_epoch"][str(s)]["dp"], 0)
claim("best epoch RhoNet seed 42", 438, D["best_epoch"]["42"]["rho"], 0)
claim("21-point moving average R2 (%)", 75, 100 * X["moving_average_21_R2_train"], 0)
claim("constant-density baseline (%)", 22.4, X["constant_rho_baseline_test001_pct"], 1)
claim("s_bar (1/s)", 1985, X["s_bar"], 0)
claim("training samples", 70000, X["n_train_samples"], 0)
claim("Sec. 4.9 points below floor, mean (%; quoted as about 9 %)", 8.8, X["below_floor_test001"]["mean"], 1)
claim("points below floor, min (%)", 4.8, X["below_floor_test001"]["min"], 1)
claim("points below floor, max (%)", 15.1, X["below_floor_test001"]["max"], 1)
claim("trace / |Dp| below 0.2 %", 1, X["trace_over_norm_pct"] < 0.2, 0)
for k, p in (("train", 70), ("val", 8), ("test", 8), ("interp", 2), ("realization", 2), ("test111", 3)):
    claim(f"runs in {k}", p, X["n_runs"][k], 0)
# Table 10
for stem, vals in (("Uniaxial_45Mpa_7.2e13_1.238e12", (11.09, 1.97, 19.87, 4.09, 1.46, 0.50, 5.04, 1.39)),
                   ("shear_45Mpa_7.2e13_1.238e12", (16.11, 0.65, 24.97, 1.69, 1.61, 0.13, 9.40, 1.01))):
    r = T.loc[("interp", stem, 1234)]
    for (m, s), p in zip([(a, b) for a in ("ep_all", "ep_max", "rho", "rho_max") for b in ("mean", "std")], vals):
        claim(f"Table 10 {stem.split('_')[0]} {m} {s}", p, r[(m, s)], 2)
# Table 11
for stem, seed, p in (("U111_60Mpa_10.8e13_1.238e12_s1234", 1234, (13.9, 1.2, 13.2, 4.1)),
                      ("U111_60Mpa_10.8e13_1.238e12_s7", 7, (13.2, 4.1, 26.1, 3.2)),
                      ("U111_60Mpa_10.8e13_1.238e12_s99", 99, (12.0, 1.6, 13.2, 3.3)),
                      ("Uniaxial_40Mpa_8e13_1.43e12_s7", 7, (9.9, 2.6, 9.5, 6.2)),
                      ("shear_40Mpa_8e13_1.43e12_s7", 7, (10.0, 2.6, 10.7, 6.8))):
    r = C[(C.stem == stem) & (C.seed == seed)].iloc[0]
    for k, v in zip(("v11_ep_all", "v11_rho", "DDD_ep_all", "DDD_rho"), p):
        claim(f"Table 11 {stem} {k}", v, r[k], 1)
y = C[C.set == "test111"]; z = C[C.set == "realization"]
claim("DDD between networks, [111], ep", 17.5, y.DDD_ep_all.mean(), 1)
claim("DDD between networks, [111], rho", 3.5, y.DDD_rho.mean(), 1)
claim("DDD between networks, seed 7, ep", 10.1, z.DDD_ep_all.mean(), 1)
claim("DDD between networks, seed 7, rho", 6.5, z.DDD_rho.mean(), 1)
# Table 12
for v, col in (("ep", (6.76, 0.12, 1.36, 0.12, 10.31, 1.90, 2.30, 0.15, 14.40, 1.17, 2.20, 0.02, 0.941)),
               ("rho", (13.63, 0.85, 10.92, 0.43, 7.14, 0.64, 2.43, 0.72, 12.99, 1.57, 3.21, 0.52, 0.933)),
               ("both", (15.05, 1.33, 11.09, 0.65, 9.56, 2.67, 1.98, 0.12, 15.75, 2.83, 2.87, 0.31, 0.937))):
    i = 0
    for st in ("val", "test001", "test111"):
        for k in ("ep_all", "rho"):
            a, b = ms(lambda q: abl[(v, q)][st][k])
            claim(f"Table 12 without {v} {st} {k} mean", col[i], a, 2); claim(f"Table 12 without {v} {st} {k} std", col[i + 1], b, 2)
            i += 2
    claim(f"Table 12 R2 without {v}", col[12], X["r2_variance_weighted_test001"][v]["mean"], 3)
claim("Table 12 R2 full", 0.946, X["r2_variance_weighted_test001"]["full"]["mean"], 3)

R = pd.DataFrame(rows); R.to_csv("check_claims_v11.csv", index=False)
print(f"{R.ok.sum()} of {len(R)} claims reproduced")
if not R.ok.all():
    print(R[~R.ok].to_string(index=False)); sys.exit(1)
