#!/bin/bash

#SBATCH --job-name=benchmark
#SBATCH --account=cse583f25_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --time=00:40:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-cpu=16g
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=benchmark_%j.out

# ---- argument handling ----
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 EXPERIMENT_NAME"
    exit 1
fi

EXP_NAME="$1"
echo "Experiment name: $EXP_NAME"
echo "Python module: experiments.${EXP_NAME}"

# ---- diagnostics ----
python --version
nvcc --version
gcc --version

nvidia-smi

# ---- run experiment ----
python -m "experiments.${EXP_NAME}"
