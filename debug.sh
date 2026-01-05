#!/bin/bash

#SBATCH --job-name=debug
#SBATCH --account=cse583f25_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-cpu=16g
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=debug.out

python --version
nvcc --version
gcc --version

nvidia-smi

python -m experiments.debug