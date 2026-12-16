
import glob, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ann_orient as A

VAR = {"full": ("models_v11/full_noaug_s", "#c0392b", "full: ℓρ and ε$^p_{eq}$"),
       "ep": ("models_v11_abl/ep_s", "#e59866", "without ε$^p_{eq}$"),
       "rho": ("models_v11_abl/rho_s", "#2e6da4", "without ℓρ"),
       "both": ("models_v11_abl/both_s", "#85b7e3", "without both")}
SEEDS = (42, 75, 120)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})

#  per-run errors of every model, labelled by initial density
rows = []
for v, (pre, _, _) in VAR.items():
    for s in SEEDS:
        d = pd.read_csv(f"{pre}{s}/rollout_per_run.csv"); d["variant"] = v; d["train_seed"] = s; rows.append(d)
P = pd.concat(rows)
P = P[~P.set.str.contains("rotated")]
runs = {(r["stem"], r["seed"]): r for r in A.load_dir("data_v11")}
P["rho0"] = [10 ** runs[(st, sd)]["log10rho"][0] / 1e12 for st, sd in zip(P.stem, P.seed_ddd)]
P["rho0_class"] = np.where(P.rho0 < 1.0, "low (0.89-0.96)", np.where(P.rho0 > 1.9, "high (2.02-2.06)", "intermediate (1.16-1.43)"))

# table: mean over runs per seed, then mean +- std over seeds
GROUPS = {"[001] unseen paths (test, rho0 1.43)": P.set == "test001",
          "[111] path, 3 networks (test, rho0 1.16-1.24)": P.set == "test111",
          "[001] seed-7 network (test, rho0 1.40)": P.set == "realization",
          "[001] rate/density (test, rho0 1.24)": P.set == "interp001",
          "held out, low rho0 0.89-0.96 (validation)": (P.set == "val") & (P.rho0 < 1.0),
          "held out, high rho0 2.02-2.06 (validation)": (P.set == "val") & (P.rho0 > 1.9)}
out = []
for g, m in GROUPS.items():
    for v in VAR:
        x = P[m & (P.variant == v)].groupby("train_seed")[["ep_all", "rho"]].mean() * 100
        out.append(dict(group=g, variant=v, n_runs=int((m & (P.variant == v) & (P.train_seed == 42)).sum()),
                        ep_mean=x.ep_all.mean(), ep_std=x.ep_all.std(ddof=1), rho_mean=x.rho.mean(), rho_std=x.rho.std(ddof=1)))
T = pd.DataFrame(out); T.to_csv("ablation_v11_table.csv", index=False)
pd.set_option("display.width", 200)
print(T.round(2).to_string(index=False))

# by density class (shows where the density input matters)
B = P.groupby(["variant", "set", "rho0_class", "train_seed"])[["ep_all", "rho"]].mean().groupby(["variant", "set", "rho0_class"]).mean() * 100
B.round(2).to_csv("ablation_by_rho0.csv")

# figure 1: errors by group and variant (dots = seeds)
os.makedirs("figs_ablation", exist_ok=True)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
labels = ["[001]\nunseen\npaths", "[111]\npath", "[001]\nseed 7", "[001]\nrate/\ndensity", "low ρ$_0$\n(val.)", "high ρ$_0$\n(val.)"]
for ax, met, yl in ((axs[0], "ep_all", "rollout error in ε$^p_{eq}$ (%)"), (axs[1], "rho", "rollout error in ρ (%)")):
    for i, (g, m) in enumerate(GROUPS.items()):
        for k, (v, (_, c, lab)) in enumerate(VAR.items()):
            y = P[m & (P.variant == v)].groupby("train_seed")[met].mean().values * 100
            x = i + (k - 1.5) * 0.19
            ax.scatter(np.full(len(y), x), y, s=8, color=c, alpha=0.6, lw=0)
            ax.plot([x - 0.08, x + 0.08], [y.mean()] * 2, color=c, lw=1.8, label=lab if i == 0 else None)
    ax.axvspan(3.5, 5.5, color="0.93", zorder=0)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=6.5); ax.set_ylabel(yl); ax.set_ylim(bottom=0)
axs[0].legend(loc="upper left", fontsize=6.5)
fig.tight_layout(); fig.savefig("figs_ablation/ablation_errors.png"); plt.close(fig)


# -figure 2: rollouts at the two density extremes (validation runs) and at the middle (test run), seed 42
def roll(v, setname, stem, seed):
    z = np.load(f"{VAR[v][0]}42/rollout_{setname}.npz")
    i = [k for k, (s_, sd) in enumerate(zip(z["stems"], z["seeds"])) if s_ == stem and sd == seed][0]
    return z["ep"][i], z["log10rho"][i]


cases = [("val", "shear_50Mpa_4e13_9.5668e11", 1234, "shear, 4×10$^7$ MPa/s, ρ$_0$ 0.957 (validation)"),
         ("test001", "Uniaxial_55Mpa_6e13_1.43e12", 1234, "uniaxial, 6×10$^7$ MPa/s, ρ$_0$ 1.43 (test)"),
         ("val", "Uniaxial_55Mpa_8e13_2.055e12", 1234, "uniaxial, 8×10$^7$ MPa/s, ρ$_0$ 2.055 (validation)")]
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6))
for j, (setname, stem, seed, title) in enumerate(cases):
    r = runs[(stem, seed)]; t = r["t"] * 1e6
    axs[0, j].plot(t, r["ep"] * 1e3, color="black", lw=1.6, label="DDD")
    axs[1, j].plot(t, 10 ** r["log10rho"] / 1e12, color="black", lw=1.6)
    for v in ("full", "rho", "both"):
        ep, lr = roll(v, setname, stem, seed)
        axs[0, j].plot(t, ep * 1e3, color=VAR[v][1], lw=1.0, ls="--", label=VAR[v][2])
        axs[1, j].plot(t, 10 ** lr / 1e12, color=VAR[v][1], lw=1.0, ls="--")
    axs[0, j].set_title(title, fontsize=7, loc="left"); axs[1, j].set_xlabel("t (µs)")
axs[0, 0].set_ylabel("ε$^p_{eq}$ (×10$^{-3}$)"); axs[1, 0].set_ylabel("ρ (×10$^{12}$ m$^{-2}$)")
axs[0, 0].legend(fontsize=6.5, loc="upper left")
fig.tight_layout(); fig.savefig("figs_ablation/ablation_rollouts_rho0.png"); plt.close(fig)
print("figures: figs_ablation/ablation_errors.png, figs_ablation/ablation_rollouts_rho0.png")
