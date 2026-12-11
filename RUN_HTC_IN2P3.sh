#!/bin/bash
#SBATCH --job-name=nucleus
#SBATCH --output=output_%j.log
#SBATCH --error=error_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=33
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=0-10:00:00
#SBATCH --partition=htc

# Run on the CC-IN2P3 cluster. Edit the three paths, then, from the
# hoomd-nucleus folder:  sbatch RUN_HTC_IN2P3.sh
CONFIG=$SLURM_SUBMIT_DIR/configs/config_2kb.yaml   # which simulation
OUTDIR=/sps/lbmc/$USER/nucleus-data          # where to write the results
CONDA_ROOT=$HOME/miniforge3                  # where conda is installed

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate hoomd-nucleus-env

echo "Job started on $(hostname) at $(date), ${SLURM_NTASKS} tasks"

mpiexec --bind-to core --map-by core -n "${SLURM_NTASKS}" \
    nucleus run -i "$CONFIG" -o "$OUTDIR" || exit 1

echo "Job finished at $(date)"
