# Opendis-ANN-Surrogate

Code, data and trained models for

> A. Shankar, S. K. Shaw, R. Nayek, S. Chatterjee, *A constitutive surrogate for plastic flow and dislocation-density evolution learned from discrete dislocation dynamics*, Integrating Materials and Manufacturing Innovation (under revision).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shankar30065-debug/Opendis-ANN-Cyclic-Surrogate/blob/main/reproduce_v11.ipynb)

Two feed-forward networks are trained on OpenDiS (ExaDiS) discrete dislocation dynamics (DDD) runs of an FCC (copper-like) crystal in a 15 µm periodic cell:

- the plastic-flow network predicts five components of the plastic rate of deformation D^p; the sixth follows from plastic incompressibility, D^p_zz = −(D^p_xx + D^p_yy);
- the density network predicts d(log10 ρ)/dt.

Both receive the stress, the direction and magnitude of the stress rate in the crystal frame, log10 ρ and the equivalent plastic strain ε^p_eq. The two state variables are integrated from the predictions and fed back, so a whole loading path is reproduced from the initial state and the prescribed stress history. Loads related by the 24 rotations of the cube are mapped to one canonical frame, which makes the surrogate exactly equivariant under cubic symmetry.

## Reproducing the paper

Open `reproduce_v11.ipynb` in Jupyter (from the repository root) or in Colab (badge above). With the supplied weights it rolls out all 12 models, rebuilds every table, the ablation figures and the journal figures, and compares 199 values with the recomputed ones: the numbers quoted in the paper and the supplementary material, plus per-seed and equivariance checks with the recomputed values (`check_claims_v11.csv`). About 4 minutes on 2 CPU cores; no GPU.

The same from a terminal:

```bash
pip install -r requirements.txt
cd monotonic_v11
export PYTHONPATH=.
for m in models_v11/full_noaug_s{42,75,120} models_v11_abl/{ep,rho,both}_s{42,75,120}; do
  python ann_orient.py --data data_v11 --out $m --family all --aug 0 --split v11 --eval_only 1
done
python diagnostics_v11.py      # per-run errors, DDD-density diagnostic, grid dependence, plastic power, R2, epochs, runtime
python ablation_v11.py         # Table 12 errors, Table S-II, Figs. S-1 and S-2
python evaluate_v11.py         # DDD curve of another network used as a prediction (Table 11)
python extra_checks_v11.py     # loss scale, floor fraction, moving-average bound, constant-density baseline, R2 of Table 12, split manifest
python journal_figs_v11.py     # Figs. 2 and 5-8 and the training histories (vector PDF)
python check_claims_v11.py     # every model number of the paper; exits with 1 if any differs
```

Retraining from scratch (about 10 min per model on a CPU):

```bash
python ann_orient.py --data data_v11 --out models_v11/full_noaug_s42 --seed 42                 # model of record; seeds 42, 75, 120
python ann_orient.py --data data_v11 --out models_v11_abl/rho_s42 --seed 42 --drop rho         # ablation: --drop ep | rho | both
```

The defaults of `ann_orient.py` are those of the paper (`--split v11 --aug 0 --family all`). Retrained weights are not bit-identical to the supplied ones on another CPU or PyTorch build; the errors should agree with Table 12 (full surrogate) to within the spread over training seeds.

## Contents

```
reproduce_v11.ipynb            Jupyter / Colab notebook: reproduces Sections 4-5 (monotonic surrogate)
monotonic_v11/
  ann_orient.py                data, split, canonical frame, training, rollout, evaluation (--drop for the ablation)
  diagnostics_v11.py           Sec. 5.2-5.7 numbers  -> diagnostics_v11.json, per_run_v11_table.csv (Table S-I)
  ablation_v11.py              Table 12, Table S-II, Figs. S-1, S-2 -> ablation_v11_table.csv, figs_ablation/
  evaluate_v11.py              DDD reference between networks -> surrogate_vs_ddd_twins_v11.csv (Table 11)
  extra_checks_v11.py          remaining numbers of Sec. 4-5 -> extra_checks_v11.json, split_manifest_v11.csv
  journal_figs_v11.py          Figs. 2, 5-8 and training histories -> journal_figs_v11/*.pdf
  check_claims_v11.py          paper numbers vs recomputed values -> check_claims_v11.csv
  data_v11/                    93 monotonic DDD runs (raw OpenDiS output, one row per DDD step)
    seed1234_001/              68 runs on network 1234: uniaxial and pure shear along the cube axes (Table 2)
    interp_001/                2 runs at 7.2e7 MPa/s, rho0 = 1.238e12 m^-2, 45 MPa (Sec. 5.5)
    orient111_and_seed99/      14 runs: 8 [111] runs (7 on network 1234, 1 on 99) and 6 [001] runs on network 99
    revision2/                 9 runs: 7 [111] runs (6 on network 99, 1 on 7) and 2 [001] runs on network 7
  models_v11/full_noaug_s{42,75,120}/        model of record (dpnet.pt, rhonet.pt, stats.json, history.json, logs)
  models_v11_abl/{ep,rho,both}_s{42,75,120}/ models without eps_eq, without log10 rho, without both
NN_Codes/                      fully reversed surrogate (Sec. 4.12, 5.8) and DDD plots
  cyclicr_v1.ipynb             five-input and four-input models, Table 13, Fig. 9
  plot_fully_reversed.ipynb    DDD loop of the fully reversed run (Fig. 4)
  ddd_plastic_power.py         plastic power of the DDD data (Sec. 3.5, Fig. 1)
OpenDisCodes/                  DDD drivers (OpenDiS/ExaDiS)
data/
  fullyreversedcyclicloading9runs/   9 fully reversed runs
  Interpolation Cases/10mpa_1cycles_2e13csv_1.238e12.csv   external test run of the fully reversed surrogate
figures/                       figures of the paper
supplementary/                 Supplementary Material
```

Monotonic file names: `<Mode>_<target>Mpa_<rate in Pa/s>_<rho0 label in m^-2>[_s<network seed>].csv`; without `_s` the network is seed 1234. `U111` is uniaxial loading along [111] (stress rotated into the crystal frame, cell unrotated). The rho0 label is that of the seed-1234 network with the same number of lines; every rollout starts from the density measured in its own file. The split (70 training, 8 validation, 15 test runs) is written to `monotonic_v11/split_manifest_v11.csv`.

Columns: `step, time(s), dt(s), strain_eq, sigma_vm(Pa), s_xx(Pa), s_yy(Pa), s_zz(Pa), s_yz(Pa), s_zx(Pa), s_xy(Pa), density(1/m^2), Lpxx … Lpzz, epdot_eq(1/s), ep_eq(-)`.

## Main results (supplied weights, mean ± std over training seeds 42, 75, 120)

| Held-out set | ε^p_eq | ρ |
|---|---|---|
| unseen [001] paths (8 runs) | 11.91 ± 1.08 % | 2.42 ± 0.08 % |
| unseen rate and initial density (2 runs) | 13.60 ± 0.66 % | 1.54 ± 0.25 % |
| [111] path on three networks (3 runs) | 13.06 ± 1.94 % | 2.31 ± 0.17 % |
| independent network, seed 7 (2 runs) | 9.96 ± 1.09 % | 2.64 ± 0.11 % |

The DDD curve of the same path on another network differs from the run by 17.5 % ([111]) and 10.1 % (seed 7) in ε^p_eq.

Fully reversed surrogate (Table 13): errors on the external test run (2e7 MPa/s, ρ0 = 1.238e12 m^-2), seeds 42, 75 and 100.

| Inputs | ε^p_eq | ε^p_yy | ρ |
|---|---|---|---|
| with ε^p_yy (5 inputs) | 4.90 ± 0.61 % | 8.44 ± 0.65 % | 1.64 ± 0.21 % |
| without ε^p_yy (4 inputs) | 6.36 ± 0.45 % | 10.94 ± 0.91 % | 1.08 ± 0.57 % |

To run it, open `NN_Codes/cyclicr_v1.ipynb` with `fullyreversedcyclicloading9runs.zip` (zip of `data/fullyreversedcyclicloading9runs/fullyreversedcyclicloading`) and `10mpa_1cycles_2e13csv_1.238e12.csv` in the working directory; run the five-input cell for `SEED` = 42, 75 and 100, then the plotting cell (seed 75).

Fig. 1: `cd monotonic_v11/data_v11 && zip -qr ../../seed1234.zip seed1234_001 && cd ../.. && python NN_Codes/ddd_plastic_power.py seed1234.zip figures`.

## Strain-driven material-point update (Sections 4.11 and 5.10)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shankar30065-debug/Opendis-ANN-Cyclic-Surrogate/blob/main/reproduce_point_v11.ipynb)

The trained v11 networks, unchanged, are used as the material-point update of an explicit, strain-driven scheme
(Algorithm 2): at each step the networks give the plastic rate of deformation and d log10 ρ/dt from the current
stress and state, and Hooke's law turns the elastic part of the imposed strain increment into the new stress.
Each validation and test run is driven by its own DDD strain history, and the computed stress and density are
compared with DDD. No PyTorch is needed (the `.pt` weights are read directly); about 30 s on 2 CPU cores.

```
cd monotonic_v11
export PYTHONPATH=.
python point_v11.py                  # integrator check, Algorithm 2 on all runs and seeds, time step, symmetry -> point_v11/
python point_fig_v11.py              # Fig. 10 -> point_v11/fig_v11_strain_driven_point.{pdf,png}
python point_check_claims_v11.py     # 80 numbers quoted in the paper and 92 per-run values vs recomputed -> point_check_claims_v11.csv
```

```
reproduce_point_v11.ipynb          Jupyter / Colab notebook for this section
monotonic_v11/
  point_lib_v11.py                 torch-free reader of the v11 weights; uses ann_orient.py's data, feature and normalisation code
  point_v11.py                     Algorithm 2 and its checks -> point_per_run.csv, point_summary.csv, point_traj.npz, point_checks_v11.json
  point_fig_v11.py                 Fig. 10
  point_check_claims_v11.py        Table 14, Fig. 10 and Sec. 5.10 (80 numbers) and the per-run errors (92 values, not printed in the paper) vs recomputed values
```

## Citation

If you use this code or data, please cite the paper above.
