"""Plastic power P = sigma:Dp of the monotonic DDD runs (Section 3.4, Fig. 1).
Usage: python ddd_plastic_power.py SimulationCsvs.2721.zip [out_dir]"""
import sys, os, zipfile, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

def power(d):
    s = {c: d[f"s_{c}(Pa)"].values for c in ["xx", "yy", "zz", "yz", "zx", "xy"]}
    L = lambda a, b: d[f"Lp{a}{b}"].values
    D = lambda a, b: 0.5 * (L(a, b) + L(b, a))
    return (s["xx"]*D("x","x") + s["yy"]*D("y","y") + s["zz"]*D("z","z")
            + 2*(s["yz"]*D("y","z") + s["zx"]*D("z","x") + s["xy"]*D("x","y")))

zp = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "."
z = zipfile.ZipFile(zp); names = sorted(n for n in z.namelist() if n.endswith(".csv"))
neg = tot = 0; rows = []
for n in names:
    d = pd.read_csv(z.open(n)); P = power(d)
    neg += (P < 0).sum(); tot += len(P)
    rows.append((os.path.basename(n), (P < 0).sum(), -P.min() / np.median(P[P > 0]) if P.min() < 0 else 0.0))
r = pd.DataFrame(rows, columns=["run", "n_neg", "maxneg_over_medpos"])
print(f"runs {len(names)}  steps {tot}  P<0: {neg} ({100*neg/tot:.2f}%)")
print("median over runs of maxneg/medpos:", f"{r.maxneg_over_medpos.median():.1e}")
print(r.sort_values("maxneg_over_medpos").tail(3).to_string(index=False))

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                     "ytick.right": True, "pdf.fonttype": 42, "axes.linewidth": 0.8})
d = pd.read_csv(z.open([n for n in names if "shear_50Mpa_4e13_1.43e12" in n][0]))
fig, ax = plt.subplots(figsize=(3.5, 2.6))
ax.plot(d["time(s)"] * 1e6, power(d) / 1e12, "k-", lw=0.7)
ax.set_xlabel(r"$t$ ($\mu$s)"); ax.set_ylabel(r"$\boldsymbol{\sigma}:\mathbf{D}^p$ ($\times10^{12}$ W m$^{-3}$)")
ax.set_xlim(0, None); fig.tight_layout()
for e in ("pdf", "png"): fig.savefig(f"{out}/Fig1_plastic_power.{e}", dpi=300)
