#!/bin/bash
#SBATCH --job-name=hr2d-run
#SBATCH --partition=gpu  # adjust to your cluster
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/run_%j.out
# usage: sbatch scripts/slurm/run.sbatch config.yaml [--resume]
set -euo pipefail
cd "$(dirname "$0")/../.."
ENV=${HR2D_ENV:?set HR2D_ENV to the conda environment with hr2d installed}
$ENV/bin/hr2d run "$@"
