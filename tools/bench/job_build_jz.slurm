#!/bin/bash

# This is meant to be used on Jean Zay

#SBATCH -J build-dyablo
#SBATCH -N 1 -c 40
#SBATCH --partition=compil
#SBATCH -A sah@cpu
#SBATCH -t 0:10:00
#SBATCH -o build.out

module purge
module load cmake/3.18.0 gcc/8.3.1 openmpi/4.0.2-cuda hdf5/1.12.0-mpi-cuda libxml2 cuda/10.2
cmake -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH="VOLTA70" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DKokkos_HWLOC_DIR=/gpfslocalsup/spack_soft/hwloc/2.2.0/gcc-8.3.1-3fvj365djauc5fgbcnhc5lxd35qqrkix/  ..

make -j 20
