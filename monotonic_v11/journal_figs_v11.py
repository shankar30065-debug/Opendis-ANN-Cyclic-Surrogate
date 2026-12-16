
import json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
import ann_orient as A

HERE = Path(__file__).resolve().parent
OUT = HERE / "journal_figs_v11"
W2 = 174 / 25.4                     # double-column width, inches
SEEDS = (42, 75, 120)
MAIN = HERE / "models_v11" / "full_noaug_s42"
# Okabe-Ito colours (colour-vision safe)
BLUE, ORANGE, PURPLE, VERM, GREY = "#0072B2", "#E69F00", "#CC79A7", "#D55E00", "0.55"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.handlelength": 2.2, "lines.solid_capstyle": "round",
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
EPS = r"$\varepsilon^{p}_{\mathrm{eq}}$"
RHO = r"$\rho$ ($10^{12}$ m$^{-2}$)"

RUNS = {(r["stem"], r["seed"]): r for r in A.load_dir(str(HERE / "data_v11"))}


def rollout(setname, stem, seed, model=MAIN):
    z = np.load(model / f"rollout_{setname}.npz")
    i = [k for k, (s, d) in enumerate(zip(z["stems"], z["seeds"])) if s == stem and d == seed][0]
    return z["ep"][i], z["log10rho"][i]


def axial_stress(r):                 # applied stress along the loading direction (MPa)
    return {"001u": r["sig"][:, 2], "001s": r["sig"][:, 5], "111": 3 * r["sig"][:, 2]}[r["family"]] / 1e6


def letter(ax, s, dx=-0.13):
    ax.text(dx, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def pair(ax_s, ax_r, r, setname, color, lw=1.3):
    """DDD (solid) and fully coupled surrogate rollout (dashed) of one run: stress and density against eps."""
    ep, lr = rollout(setname, r["stem"], r["seed"])
    s = axial_stress(r)
    ax_s.plot(r["ep"] * 100, s, color=color, lw=lw)
    ax_s.plot(ep * 100, s, color=color, lw=lw, ls=(0, (4, 2)))
    ax_r.plot(r["ep"] * 100, 10 ** r["log10rho"] / 1e12, color=color, lw=lw)
    ax_r.plot(ep * 100, 10 ** lr / 1e12, color=color, lw=lw, ls=(0, (4, 2)))


def style_keys(extra=()):
    return [Line2D([], [], color="0.2", lw=1.3, label="DDD"),
            Line2D([], [], color="0.2", lw=1.3, ls=(0, (4, 2)), label="Surrogate")] + list(extra)


def finish(axs):
    for ax in axs:
        ax.set_xlabel(EPS + " (%)")
        ax.margins(x=0.02, y=0.04)
        ax.set_xlim(left=0)


# Fig. 2: architecture
def fig2():
    fig, ax = plt.subplots(figsize=(W2, 2.55))
    ax.set_xlim(0, 100); ax.set_ylim(-3, 37); ax.axis("off")

    def box(x, y, w, h, text, fc="white", fs=7.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec="0.25", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.4)

    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.8, color="0.25",
                                     shrinkA=0, shrinkB=0))

    box(0.5, 6, 24.5, 26, "Inputs (15), crystal frame\n\n"
        r"stress $\boldsymbol{\sigma}$ (6) / 55 MPa" "\n"
        r"rate direction $\hat{\mathbf{d}}$ (6)" "\n"
        r"$\log_{10}|\dot{\boldsymbol{\sigma}}|_{vm}-13.76$" "\n"
        r"$\log_{10}\rho-12$" "\n" + EPS + r"$\,/\,\varepsilon_{\max}$", fs=7)
    ax.text(12.75, 7.2, r"$\hat{\mathbf{d}}=\dot{\boldsymbol{\sigma}}/|\dot{\boldsymbol{\sigma}}|_{vm}$",
            ha="center", va="bottom", fontsize=7, color="0.3")
    box(28, 13.5, 10, 11, "canonical\ncube frame\n" r"$\mathbf{Q}^{\ast}(\hat{\mathbf{d}})$", fc="#f2f2f2", fs=7)
    box(41.5, 21, 20, 10.5, "Plastic-flow network\n15–128–256–128–64–5\n76 549 parameters", fc="#dbe9f6", fs=7)
    box(41.5, 6.5, 20, 10.5, "Density network\n15–128–128–64–32–1\n28 929 parameters", fc="#fbe8cf", fs=7)
    box(65, 21, 17, 10.5, r"$\mathbf{D}^{p}$: 5 outputs" "\n" r"$D^{p}_{zz}=-D^{p}_{xx}-D^{p}_{yy}$" "\n"
        r"rotated back by $\mathbf{Q}^{\ast\mathrm{T}}$", fs=7)
    box(65, 6.5, 17, 10.5, r"$\mathrm{d}\log_{10}\rho/\mathrm{d}t$", fs=7)
    box(85.5, 9, 14, 20, "explicit\ntime step\n\n" + EPS + "\n" r"$\log_{10}\rho$", fs=7)
    arrow((25.4, 19), (27.6, 19))
    arrow((38.4, 20.5), (41.1, 26)); arrow((38.4, 17.5), (41.1, 12))
    arrow((61.9, 26.2), (64.6, 26.2)); arrow((61.9, 11.7), (64.6, 11.7))
    arrow((82.4, 25), (85.1, 22)); arrow((82.4, 13), (85.1, 16))
    ax.plot([92.5, 92.5, 12.75], [8.6, 1.5, 1.5], color="0.25", lw=0.8)
    arrow((12.75, 1.5), (12.75, 5.6))
    ax.text(52, 0.6, "state (" + EPS + r", $\log_{10}\rho$) fed back at every step: fully coupled rollout",
            ha="center", va="top", fontsize=7)
    ax.text(51.5, 35.5, "both networks: SiLU activation, dropout 0.05", ha="center", fontsize=7, color="0.3")
    return fig


# training histories (not a figure of the paper)
def fig5():
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3))
    for ax, net, title in ((axs[0], "dp", "Plastic-flow network"), (axs[1], "rho", "Density network")):
        for s in SEEDS:
            h = json.load(open(HERE / "models_v11" / f"full_noaug_s{s}" / "history.json"))[net]
            e = np.arange(1, len(h["train"]) + 1)
            ax.plot(e, h["train"], color=VERM, lw=0.8, alpha=0.85)
            ax.plot(e, h["val"], color="0.15", lw=0.8, alpha=0.85)
            ax.axvline(h["best_epoch"], color="0.5", lw=0.6, ls=":")
        ax.set_yscale("log"); ax.set_xlabel("Epoch"); ax.set_ylabel("Huber loss"); ax.set_title(title, loc="left")
        ax.set_xlim(left=0); ax.margins(y=0.05)
    axs[0].legend(handles=[Line2D([], [], color=VERM, lw=1, label="Training"),
                           Line2D([], [], color="0.15", lw=1, label="Validation"),
                           Line2D([], [], color="0.5", lw=0.8, ls=":", label="Selected epoch")],
                  loc="upper right")
    letter(axs[0], "a", -0.16); letter(axs[1], "b", -0.16)
    fig.tight_layout(w_pad=2.5)
    return fig


# Fig. 5: unseen [001] path
def fig6():
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6))
    ru, rs = RUNS[("Uniaxial_55Mpa_6e13_1.43e12", 1234)], RUNS[("shear_55Mpa_6e13_1.43e12", 1234)]
    pair(axs[0], axs[1], ru, "test001", BLUE); pair(axs[0], axs[1], rs, "test001", ORANGE)
    axs[0].set_ylabel("Applied stress (MPa)"); axs[1].set_ylabel(RHO); finish(axs)
    axs[0].legend(handles=style_keys([Line2D([], [], color=BLUE, lw=1.3, label=r"uniaxial, $\sigma_{zz}$"),
                                      Line2D([], [], color=ORANGE, lw=1.3, label=r"shear, $\tau_{xy}$")]),
                  loc="lower right")
    letter(axs[0], "a"); letter(axs[1], "b")
    fig.tight_layout(w_pad=2.5)
    return fig


# Fig. 6: unseen rate and density
def fig8():
    fig, axs = plt.subplots(2, 2, figsize=(W2, 4.4))
    ru, rs = RUNS[("Uniaxial_45Mpa_7.2e13_1.238e12", 1234)], RUNS[("shear_45Mpa_7.2e13_1.238e12", 1234)]
    pair(axs[0, 0], axs[0, 1], ru, "interp001", BLUE); pair(axs[1, 0], axs[1, 1], rs, "interp001", ORANGE)
    axs[0, 0].set_ylabel(r"$\sigma_{zz}$ (MPa)"); axs[1, 0].set_ylabel(r"$\tau_{xy}$ (MPa)")
    axs[0, 1].set_ylabel(RHO); axs[1, 1].set_ylabel(RHO)
    finish(axs.flat)
    axs[0, 0].set_title("Uniaxial", loc="left"); axs[1, 0].set_title("Pure shear", loc="left")
    axs[0, 0].legend(handles=style_keys(), loc="lower right")
    for ax, l in zip(axs.flat, "abcd"):
        letter(ax, l)
    fig.tight_layout(w_pad=2.5, h_pad=1.6)
    return fig


# Fig. 7: [111] path on three networks
def fig9():
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6))
    cols = {1234: BLUE, 99: ORANGE, 7: PURPLE}
    for sd, c in cols.items():
        pair(axs[0], axs[1], RUNS[(f"U111_60Mpa_10.8e13_1.238e12_s{sd}", sd)], "test111", c)
    axs[0].set_ylabel(r"Stress along [111] (MPa)"); axs[1].set_ylabel(RHO); finish(axs)
    axs[0].legend(handles=style_keys([Line2D([], [], color=c, lw=1.3, label=f"network seed {sd}")
                                      for sd, c in cols.items()]), loc="lower right")
    letter(axs[0], "a"); letter(axs[1], "b")
    fig.tight_layout(w_pad=2.5)
    return fig


# Fig. 8: seed-7 network
def fig10():
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6))
    for st, c in (("Uniaxial_40Mpa_8e13_1.43e12", BLUE), ("shear_40Mpa_8e13_1.43e12", ORANGE)):
        r = RUNS[(st, 1234)]
        axs[0].plot(r["ep"] * 100, axial_stress(r), color=GREY, lw=0.9, zorder=0)
        axs[1].plot(r["ep"] * 100, 10 ** r["log10rho"] / 1e12, color=GREY, lw=0.9, zorder=0)
        pair(axs[0], axs[1], RUNS[(st + "_s7", 7)], "realization", c)
    axs[0].set_ylabel("Applied stress (MPa)"); axs[1].set_ylabel(RHO); finish(axs)
    axs[0].legend(handles=style_keys([Line2D([], [], color=BLUE, lw=1.3, label=r"uniaxial $\sigma_{zz}$, seed 7"),
                                      Line2D([], [], color=ORANGE, lw=1.3, label=r"shear $\tau_{xy}$, seed 7"),
                                      Line2D([], [], color=GREY, lw=0.9, label="DDD, training network (seed 1234)")]),
                  loc="lower right")
    letter(axs[0], "a"); letter(axs[1], "b")
    fig.tight_layout(w_pad=2.5)
    return fig


FIGS = {"Fig2_architecture": fig2, "training_histories": fig5, "Fig5_unseen_path": fig6,
        "Fig6_unseen_rate_density": fig8, "Fig7_111_three_networks": fig9, "Fig8_seed7_network": fig10}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, make in FIGS.items():
        f = make(); f.savefig(OUT / f"{name}.pdf"); plt.close(f)
        print("saved", OUT / f"{name}.pdf")
