#!/bin/bash

#SBATCH --job-name=sanity_checks
#SBATCH --account=cse583f25_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --time=00:02:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-cpu=16g
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=sanity_checks.out

python --version
nvcc --version
gcc --version

nvidia-smi

# python -m experiments.sanity_fx_ir
# python -m experiments.sanity_cuda_test
# python -m experiments.sanity_fusion
# python -m experiments.sanity_fused_mlp
