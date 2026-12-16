#!/bin/bash
# The 23 monotonic runs added in the revision (data in monotonic_v11/data_v11/orient111_and_seed99 and revision2).
# Run from a folder two levels below the OpenDiS root (e.g. OpenDiS/examples/v11/), as for the original driver.
# Each run writes OUT/stress_strain_dens_main.csv, which is the data file of that run.
# Lines -> initial density label: 120 -> 9.5668e11, 156 -> 1.238e12, 180 -> 1.43e12, 264 -> 2.055e12 m^-2.
set -e
P="python ddd_uniaxial_relaxed.py load --init generate"
lab() { case $1 in 120) echo 9.5668e11;; 156) echo 1.238e12;; 180) echo 1.43e12;; 264) echo 2.055e12;; esac; }

# uniaxial [111], 60 MPa (1.5 x the [001] values; same history of the maximum resolved shear stress)
for s in 1234 99; do
  for r in 9e13 12e13; do for n in 120 180 264; do
    $P --dir 111 --seed $s --num_lines $n --segments $r:60e6 --out U111_60Mpa_${r}_$(lab $n)_s$s
  done; done
done
for s in 1234 99 7; do                               # [111] test path on three networks
  $P --dir 111 --seed $s --num_lines 156 --segments 1.08e14:60e6 --out U111_60Mpa_10.8e13_1.238e12_s$s
done

# [001] uniaxial (zz) and pure shear (xy) on the second network (seed 99), 40 MPa at 8e7 MPa/s
for n in 120 180 264; do
  $P --dir zz --seed 99 --num_lines $n --segments 8e13:40e6 --out Uniaxial_40Mpa_8e13_$(lab $n)_s99
  $P --dir xy --seed 99 --num_lines $n --segments 8e13:40e6 --out shear_40Mpa_8e13_$(lab $n)_s99
done
# [001] on the independent test network (seed 7)
$P --dir zz --seed 7 --num_lines 180 --segments 8e13:40e6 --out Uniaxial_40Mpa_8e13_1.43e12_s7
$P --dir xy --seed 7 --num_lines 180 --segments 8e13:40e6 --out shear_40Mpa_8e13_1.43e12_s7
