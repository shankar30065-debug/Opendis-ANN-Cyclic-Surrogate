# Data of the fully reversed surrogate

The 93 monotonic runs are in `monotonic_v11/data_v11/` (see the main README).
All files are OpenDiS (ExaDiS) output: one CSV per DDD run, one row per DDD step.

## fullyreversedcyclicloading9runs/fullyreversedcyclicloading/ (Section 3.4)

Nine runs with sigma_yy: 0 -> +10 -> -10 -> +10 MPa, at |sigma_dot| = 0.7, 1, 3 x10^7 MPa/s and rho0 = 0.957, 1.43, 2.055 x10^12 m^-2.
File name: `fully_reversed_cyclic_stress_10mpa_1cycles_<rate in Pa/s>csv_<rho0>.csv`. In `...3e13csv_2.005e12.csv` the initial density is
2.055e12 m^-2; the name has a typo, and the code reads rho0 from the file itself.

Columns: `step, time_user(s), dt_eff(s), cycle, half_cycle, branch, strain_eq, sigma_vm(Pa), sigma_target(Pa), s_xx(Pa) ... s_xy(Pa), Etot_yy, density(1/m^2), Lpxx ... Lpzz, epdot_eq(1/s), ep_eq(-)`.
`cycle` = 0 marks the preload (0 -> +10 MPa) and 1 the cycle. `Etot_yy` = sigma_yy/E + accumulated L^p_yy dt, with E = 144.6 GPa.

## Interpolation Cases/10mpa_1cycles_2e13csv_1.238e12.csv

External test run of the fully reversed surrogate (2x10^7 MPa/s, rho0 = 1.238x10^12 m^-2); never used for normalisation, training,
learning-rate scheduling or checkpoint selection.
