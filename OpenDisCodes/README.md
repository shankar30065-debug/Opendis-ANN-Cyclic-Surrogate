# DDD drivers (OpenDiS / ExaDiS)

| File | Runs |
|---|---|
| `OpenDisPaperCodes.ipynb` | the 68 monotonic runs on network 1234 (cell 1) and the fully reversed runs (cell 2) |
| `ddd_uniaxial_relaxed.py` | the 23 runs added in the revision: uniaxial [111] (`--dir 111`) and the networks of seeds 99 and 7 (`--seed`) |
| `run_v11_new_runs.sh` | the exact commands of those 23 runs |

`ddd_uniaxial_relaxed.py load --init generate` uses the same material, solver and output as the original driver.
For `--dir 111` the cell and crystal stay unrotated and the applied stress is rotated into the crystal frame,
sigma_c = R^T (sigma e_z x e_z) R = sigma n x n with n = [111]/sqrt(3) (Section 3.3); `--segments RATE:60e6` gives
the rate of that stress. The `relax` mode of the script was not used for the paper: all runs start from the
generated (unrelaxed) lines.
