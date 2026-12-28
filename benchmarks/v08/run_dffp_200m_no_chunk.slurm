#!/bin/bash
#SBATCH --job-name=sccs-dffp-200m
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=sccs_dffp_200m_%j.log

set -euo pipefail

# Submit from the repository root with the desired environment activated.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
python_bin="${SCCS_PYTHON:-python}"
cells="${SCCS_CELLS:-200000000}"
output="${SCCS_OUTPUT:-dffp_${cells}_degree4_${SLURM_JOB_ID:-local}.json}"

"$python_bin" -m benchmarks.v08.run_dffp_200m_no_chunk \
  --cells "$cells" \
  --degree 4 \
  --outcomes 3 \
  --effective-horizon 64 \
  --output "$output"
