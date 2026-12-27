
import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'DejaVu Sans'], 'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic', 'mathtext.bf': 'Liberation Sans:bold', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
O = (sys.argv[1] if len(sys.argv) > 1 else 'point_v11').rstrip('/') + '/'; T = np.load(O + 'point_traj.npz'); E = pd.read_csv(O + 'point_per_run.csv')
COLS = [('(a) Uniaxial [001]', '$\\sigma_{zz}$ (MPa)', 'strain $\\varepsilon_{zz}$ (%)',
         [('Uniaxial_55Mpa_6e13_1.43e12_s1234', 'unseen path'), ('Uniaxial_45Mpa_7.2e13_1.238e12_s1234', 'unseen rate, $\\rho_0$'),
          ('Uniaxial_40Mpa_8e13_1.43e12_s7_s7', 'seed-7 network')]),
        ('(b) Pure shear [001]', '$\\tau_{xy}$ (MPa)', 'shear strain $\\gamma_{xy}$ (%)',
         [('shear_55Mpa_6e13_1.43e12_s1234', 'unseen path'), ('shear_45Mpa_7.2e13_1.238e12_s1234', 'unseen rate, $\\rho_0$'),
          ('shear_40Mpa_8e13_1.43e12_s7_s7', 'seed-7 network')]),
        ('(c) Uniaxial [111]', 'stress along [111] (MPa)', 'strain along [111] (%)',
         [('U111_60Mpa_10.8e13_1.238e12_s1234_s1234', 'seed 1234'), ('U111_60Mpa_10.8e13_1.238e12_s99_s99', 'seed 99'),
          ('U111_60Mpa_10.8e13_1.238e12_s7_s7', 'seed 7')])]
C = ['#0072B2', '#E69F00', '#CC79A7']; TXT = ['#0072B2', '#946200', '#A8457F']   # text shades with >= 4.5:1 contrast on white
fig, ax = plt.subplots(2, 3, figsize=(131 / 25.4, 4.2), sharex='col')
for c, (title, yl, xl, runs) in enumerate(COLS):
    for (key, lab), col in zip(runs, C):
        a = T[f'42|{key}']; x = 100 * a[:, 0]; stem, net = key.rsplit('_s', 1)
        q = E[(E.seed == 42) & (E.stem == stem) & (E.net == int(net))].iloc[0]
        ax[0, c].plot(x, a[:, 4] / 1e6, color=col, lw=1.2); ax[0, c].plot(x, a[:, 1] / 1e6, color=col, lw=1.2, ls=(0, (4, 2)), label=f'{lab}: {q.s_err:.1f} %')
        ax[1, c].plot(x, a[:, 5] / 1e12, color=col, lw=1.2); ax[1, c].plot(x, a[:, 2] / 1e12, color=col, lw=1.2, ls=(0, (4, 2)), label=f'{lab}: {q.rho_err:.1f} %')
    ax[0, c].set_title(title, loc='left', fontsize=8); ax[0, c].set(ylabel=yl); ax[1, c].set(xlabel=xl, ylabel='$\\rho$ ($10^{12}$ m$^{-2}$)')
    ax[0, c].legend(loc='lower right', title='stress error', title_fontsize=7.5, handlelength=0, handletextpad=0, borderaxespad=0.1, frameon=False)
    ax[1, c].legend(loc='upper left', title='density error', title_fontsize=7.5, handlelength=0, handletextpad=0, borderaxespad=0.1, frameon=False)
    for k in (0, 1):
        ax[k, c].set_xlim(left=0); ax[k, c].set_ylim(bottom=0)
        if k == 1: ax[k, c].set_ylim(top=1.6 * ax[k, c].get_ylim()[1])   # headroom for the density-error labels
        lg = ax[k, c].get_legend(); lg._legend_box.align = 'right' if k == 0 else 'left'
        for t, col in zip(lg.get_texts(), TXT): t.set_color(col)
        for h in lg.legend_handles: h.set_visible(False)
h = [plt.Line2D([], [], color='k', lw=1.2), plt.Line2D([], [], color='k', lw=1.2, ls=(0, (4, 2)))]
fig.legend(h, ['DDD', 'Surrogate, strain-driven update (seed 42)'], loc='lower center', ncol=2, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.8); fig.savefig(O + 'fig_v11_strain_driven_point.png', dpi=300); fig.savefig(O + 'fig_v11_strain_driven_point.pdf'); plt.close(fig)
print('ok')
