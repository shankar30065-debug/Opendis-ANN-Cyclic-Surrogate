
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
O = (sys.argv[1] if len(sys.argv) > 1 else 'point_v11').rstrip('/') + '/'; T = np.load(O + 'point_traj.npz'); E = pd.read_csv(O + 'point_per_run.csv')
COLS = [('(a) Uniaxial [001]', '$\\sigma_{zz}$ (MPa)', 'total strain $\\varepsilon_{zz}$ (%)',
         [('Uniaxial_55Mpa_6e13_1.43e12_s1234', 'unseen path, 6$\\times10^7$ MPa/s'), ('Uniaxial_45Mpa_7.2e13_1.238e12_s1234', 'unseen rate and $\\rho_0$'),
          ('Uniaxial_40Mpa_8e13_1.43e12_s7_s7', 'unseen network (seed 7)')]),
        ('(b) Pure shear [001]', '$\\tau_{xy}$ (MPa)', 'engineering shear strain $\\gamma_{xy}$ (%)',
         [('shear_55Mpa_6e13_1.43e12_s1234', 'unseen path, 6$\\times10^7$ MPa/s'), ('shear_45Mpa_7.2e13_1.238e12_s1234', 'unseen rate and $\\rho_0$'),
          ('shear_40Mpa_8e13_1.43e12_s7_s7', 'unseen network (seed 7)')]),
        ('(c) Uniaxial [111], unseen path', 'stress along [111] (MPa)', 'strain along [111] (%)',
         [('U111_60Mpa_10.8e13_1.238e12_s1234_s1234', 'network seed 1234'), ('U111_60Mpa_10.8e13_1.238e12_s99_s99', 'network seed 99'),
          ('U111_60Mpa_10.8e13_1.238e12_s7_s7', 'network seed 7')])]
C = ['#1b9e77', '#d95f02', '#7570b3']
fig, ax = plt.subplots(2, 3, figsize=(10.5, 6.2), sharex='col')
for c, (title, yl, xl, runs) in enumerate(COLS):
    for (key, lab), col in zip(runs, C):
        a = T[f'42|{key}']; x = 100 * a[:, 0]; stem, net = key.rsplit('_s', 1)
        q = E[(E.seed == 42) & (E.stem == stem) & (E.net == int(net))].iloc[0]
        ax[0, c].plot(x, a[:, 4] / 1e6, color=col, lw=1.6); ax[0, c].plot(x, a[:, 1] / 1e6, color=col, lw=1.6, ls=(0, (4, 2)), label=f'{lab}: {q.s_err:.1f} %')
        ax[1, c].plot(x, a[:, 5] / 1e12, color=col, lw=1.6); ax[1, c].plot(x, a[:, 2] / 1e12, color=col, lw=1.6, ls=(0, (4, 2)), label=f'{lab}: {q.rho_err:.1f} %')
    ax[0, c].set(title=title, ylabel=yl); ax[1, c].set(xlabel=xl, ylabel='$\\rho$ ($10^{12}$ m$^{-2}$)')
    ax[0, c].legend(fontsize=6.5, loc='lower right', title='stress error', title_fontsize=6.5, frameon=False)
    ax[1, c].legend(fontsize=6.5, loc='lower right', title='density error', title_fontsize=6.5, frameon=False)
    for k in (0, 1): ax[k, c].set_xlim(left=0); ax[k, c].set_ylim(bottom=0)
h = [plt.Line2D([], [], color='k', lw=1.6), plt.Line2D([], [], color='k', lw=1.6, ls=(0, (4, 2)))]
fig.legend(h, ['DDD', 'v11 surrogate as a strain-driven material point (explicit update, seed 42)'], loc='lower center', ncol=2, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(O + 'fig_v11_strain_driven_point.png', dpi=300); fig.savefig(O + 'fig_v11_strain_driven_point.pdf'); plt.close(fig)
print('ok')
