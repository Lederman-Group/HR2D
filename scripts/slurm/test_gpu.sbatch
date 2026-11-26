#!/bin/bash
#SBATCH --job-name=hr2d-test
#SBATCH --partition=gpu  # adjust to your cluster
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/test_%j.out
set -euo pipefail
cd "$(dirname "$0")/../.."
ENV=${HR2D_ENV:?set HR2D_ENV to the conda environment with hr2d installed}
$ENV/bin/python -m pytest -x -q tests "$@"
