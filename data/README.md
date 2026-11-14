# Data

All files are OpenDiS (ExaDiS) output: one CSV per DDD run, one row per DDD step. The scripts read the runs from zip archives; create them as described in the main README.

## Uniaxial_Shear_Dataset/ (monotonic loading, Section 3.2)

| Path | Content |
|---|---|
| `SimulationCsvs.2721/SimulationCsvs/` | 68 runs: uniaxial (σ_zz) and pure shear (τ_xy), target stress 30, 40, 50, 55 MPa, rate 4, 6, 8 ×10^7 MPa/s, ρ0 0.957, 1.43, 2.055 ×10^12 m^-2. Four combinations at 55 MPa and 4×10^7 MPa/s were not run. |
| `interpolation_45MPa/` | Uniaxial and shear run at 7.2×10^7 MPa/s, ρ0 = 1.238×10^12 m^-2, 45 MPa (Section 5.5); not used in training |
| `split_manifest.csv` | Training / validation / test assignment of the 68 runs (44 / 8 / 16, Table 7) |

File name: `<Mode>_<target>Mpa_<rate in Pa/s>_<rho0 in m^-2>.csv`, e.g. `Uniaxial_40Mpa_6e13_1.43e12.csv`.

Columns: `step, time(s), dt(s), strain_eq, sigma_vm(Pa), s_xx(Pa), s_yy(Pa), s_zz(Pa), s_yz(Pa), s_zx(Pa), s_xy(Pa), density(1/m^2), Lpxx … Lpzz, epdot_eq(1/s), ep_eq(-)`.

## fullyreversedcyclicloading9runs/fullyreversedcyclicloading/ (fully reversed loading, Section 3.3)

Nine runs with σ_yy: 0 → +10 → −10 → +10 MPa, at |σ̇| = 0.7, 1, 3 ×10^7 MPa/s and ρ0 = 0.957, 1.43, 2.055 ×10^12 m^-2.

File name: `fully_reversed_cyclic_stress_10mpa_1cycles_<rate in Pa/s>csv_<rho0>.csv`. In `…3e13csv_2.005e12.csv` the initial density is 2.055×10^12 m^-2; the name has a typo, and the code reads ρ0 from the file itself.

Columns: `step, time_user(s), dt_eff(s), cycle, half_cycle, branch, strain_eq, sigma_vm(Pa), sigma_target(Pa), s_xx(Pa) … s_xy(Pa), Etot_yy, density(1/m^2), Lpxx … Lpzz, epdot_eq(1/s), ep_eq(-)`.
`cycle` = 0 marks the preload (0 → +10 MPa) and 1 the cycle. `Etot_yy` = σ_yy/E + accumulated L^p_yy Δt, with E = 144.6 GPa.

## Interpolation Cases/

| File | Content |
|---|---|
| `10mpa_1cycles_2e13csv_1.238e12.csv` | External test run of the fully reversed surrogate (2×10^7 MPa/s, ρ0 = 1.238×10^12 m^-2); never used for normalisation, training, scheduling or checkpoint selection |
| `45Mpa_7.2e13_13lines.csv`, `shear_45Mpa_7.2e13_13lines.csv` | Same runs as `Uniaxial_Shear_Dataset/interpolation_45MPa/`, under the names used in `Ann_Monotonicrunfile.ipynb` |
