# Opendis-ANN-Surrogate

Code and data for

> A. Shankar, S. K. Shaw, R. Nayek, S. Chatterjee, *A constitutive surrogate for plastic flow and dislocation-density evolution learned from discrete dislocation dynamics: monotonic loading and an extension to load reversal* (submitted).

Two feed-forward networks are trained on OpenDiS discrete dislocation dynamics (DDD) runs of an FCC (copper-like) crystal in a 15 µm periodic cell:

- **DpNet** predicts five components of the plastic rate of deformation D^p; the sixth follows from plastic incompressibility, D^p_zz = −(D^p_xx + D^p_yy).
- **RhoNet** predicts d(log10 ρ)/dt.

The equivalent plastic strain ε^p_eq and log10 ρ (and, under load reversal, the signed axial plastic strain ε^p_yy) are integrated from the predictions and fed back as inputs. A whole loading path is thus reproduced from the initial state and the prescribed stress history.

## Contents

```
OpenDisCodes/
  OpenDisPaperCodes.ipynb        DDD drivers (OpenDiS/ExaDiS): cell 1 monotonic stress-controlled loading,
                                 cell 2 fully reversed stress-controlled cycling (set num_cycles = 1 for the paper runs)
NN_Codes/
  ann_monotonic.py               monotonic surrogate: data, split, training, rollout, evaluation, ablations
  Ann_Monotonicrunfile.ipynb     Colab cells used to run ann_monotonic.py and the 45 MPa interpolation test
  cyclicr_v1.ipynb               fully reversed surrogate: five-input model, four-input model, Fig. 9
  eval_val.py                    validation-set rollout errors used to choose the loss scaling (Appendix B)
  ddd_plastic_power.py           plastic power of the DDD data (Section 3.4, Fig. 1)
  plot_fully_reversed.ipynb      DDD stress–strain loop of the fully reversed run (Fig. 4, Section 5.1)
data/
  Uniaxial_Shear_Dataset/
    SimulationCsvs.2721/SimulationCsvs/   68 monotonic DDD runs (uniaxial and pure shear)
    interpolation_45MPa/                  2 runs at 7.2e7 MPa/s, rho0 = 1.238e12 m^-2, 45 MPa (Section 5.5)
    split_manifest.csv                    train / validation / test assignment of the 68 runs (44 / 8 / 16)
  fullyreversedcyclicloading9runs/fullyreversedcyclicloading/
                                          9 fully reversed DDD runs (3 rates x 3 initial densities)
  Interpolation Cases/
    10mpa_1cycles_2e13csv_1.238e12.csv    external test run of the fully reversed surrogate
  README.md                               file names and column definitions
figures/                         figures of the paper
tables/                          LaTeX tables of Appendices B and C
Documentationfinal.pdf           documentation of the DDD setup and of both surrogates
requirements.txt
```

The DDD runs are stored as CSV files, one row per DDD step. Monotonic files are named `<Mode>_<target>Mpa_<rate in Pa/s>_<rho0 in m^-2>.csv`. Fully reversed files are named `fully_reversed_cyclic_stress_10mpa_1cycles_<rate in Pa/s>csv_<rho0>.csv`. In `…3e13csv_2.005e12.csv` the initial density is 2.055e12 m^-2; the name has a typo, and the code reads ρ0 from the file itself.

## Running

Install the dependencies and pack the two data sets into the zip archives that the scripts read:

```bash
pip install -r requirements.txt
cd data/Uniaxial_Shear_Dataset && zip -qr SimulationCsvs.2721.zip SimulationCsvs.2721 && cd ../..
cd data/fullyreversedcyclicloading9runs && zip -qr fullyreversedcyclicloading9runs.zip fullyreversedcyclicloading && cd ../..
```

**Monotonic surrogate** (run from the repository root):

```bash
ZIP=data/Uniaxial_Shear_Dataset/SimulationCsvs.2721.zip
python NN_Codes/ann_monotonic.py --zip $ZIP --out runs/full_s42   --seed 42               # paper model
python NN_Codes/ann_monotonic.py --zip $ZIP --out runs/noboth_s42 --seed 42 --drop both   # without both state variables
python NN_Codes/ann_monotonic.py --zip $ZIP --out runs/noep_s42   --seed 42 --drop ep     # without eps_eq
python NN_Codes/ann_monotonic.py --zip $ZIP --out runs/norho_s42  --seed 42 --drop rho    # without log10 rho
python NN_Codes/ann_monotonic.py --zip $ZIP --out runs/fulldt_s42 --seed 42 --dt 1        # dt as an extra density input
```

The paper uses seeds 42, 75 and 120. Each run writes `stats.json`, `dpnet.pt`, `rhonet.pt`, `history.json`, `results.json` (one-step R², rollout errors, plastic power, 500/2000-point grid errors), per-run rollout errors and the predicted trajectories.

Appendix B: train with `--dploss std_w`, `--dploss std` and `--dploss common` at seed 75, then compare on the validation runs:

```bash
cd NN_Codes
python eval_val.py ../$ZIP ../runs/std_w_s75 ../runs/std_s75 ../runs/common_s75 ../runs/full_s75
```

Plastic power of the DDD data (Section 3.4, Fig. 1): `python NN_Codes/ddd_plastic_power.py $ZIP figures`

**Fully reversed surrogate:** open `NN_Codes/cyclicr_v1.ipynb` with `fullyreversedcyclicloading9runs.zip` and `10mpa_1cycles_2e13csv_1.238e12.csv` in the working directory. Run the five-input cell and the four-input cell with `SEED` = 42, 75 and 100, then the plotting cell for Fig. 9 (seed 75). The test run is never used for normalisation, training, learning-rate scheduling or checkpoint selection.

Fig. 4: set `CSV` in `NN_Codes/plot_fully_reversed.py` to `…1e13csv_1.43e12.csv` and run it.

All training runs on a single CPU thread; no GPU is needed. On one machine training is deterministic. Retraining monotonic seeds 42 and 75 on Google Colab (CPU) reproduced the selected epochs exactly and the rollout errors to within 0.2 percentage points.

## Results

**Monotonic**: mean relative rollout error over the 16 held-out test runs, mean ± standard deviation (n − 1) over seeds 42, 75 and 120.

| Inputs | ε^p_eq | ρ |
|---|---|---|
| full | 6.65 ± 0.05 % | 2.34 ± 0.09 % |
| without ε^p_eq | 7.41 ± 0.49 % | 2.02 ± 0.02 % |
| without log10 ρ | 11.26 ± 0.41 % | 5.24 ± 0.05 % |
| without both | 11.07 ± 0.56 % | 5.28 ± 0.06 % |

Per seed (full model): ε^p_eq 6.68 / 6.59 / 6.69 %, ρ 2.39 / 2.24 / 2.40 %.

**Fully reversed**: errors on the external test run (2e7 MPa/s, ρ0 = 1.238e12 m^-2), mean ± standard deviation over seeds 42, 75 and 100.

| Inputs | ε^p_eq | ε^p_yy | ρ |
|---|---|---|---|
| with ε^p_yy (5 inputs) | 4.90 ± 0.61 % | 8.44 ± 0.65 % | 1.64 ± 0.21 % |
| without ε^p_yy (4 inputs) | 6.36 ± 0.45 % | 10.94 ± 0.91 % | 1.18 ± 0.57 % |

For ε^p_eq and ε^p_yy these are mean absolute errors divided by the peak magnitude of the DDD trajectory, because ε^p_yy changes sign. For ρ the error is pointwise relative. The fully reversed strain errors are therefore not on the same scale as the monotonic ε^p_eq error.

## Settings at a glance

| | Monotonic (`ann_monotonic.py`) | Fully reversed (`cyclicr_v1.ipynb`) |
|---|---|---|
| Inputs | 6 stress components, log10 rate, mode, log10 ρ, ε^p_eq (10) | σ_yy, log10 rate, log10 ρ, ε^p_eq [, ε^p_yy] (5 or 4) |
| D^p target | interpolated L^p on a 1000-point grid | averaged over grid intervals from the accumulated plastic strain |
| D^p loss | Huber, δ = 1 s⁻¹, one common scale for all components | Huber, δ = 1, each component divided by its own std |
| Optimiser | Adam, coupled L2 1e-4 | AdamW, decoupled weight decay 1e-4 |
| Learning-rate schedule | cosine annealing with warm restarts (T0 = 100, ×2) | halved on a plateau of the validation one-step loss (patience 50) |
| Model selection | lowest validation one-step loss, patience 250, ≤ 2500 epochs | lowest validation rollout score, evaluated every 25 epochs |
| Initialisation | Xavier-uniform, zero bias | PyTorch default |
| Seeds | 42, 75, 120 | 42, 75, 100 |

## Citation

If you use this code or data, please cite the paper above.
