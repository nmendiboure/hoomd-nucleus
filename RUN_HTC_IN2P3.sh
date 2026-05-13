#!/bin/bash
#SBATCH --job-name=nucleus_job
#SBATCH --output=output_%j.log
#SBATCH --error=error_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=41
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=0-12:00:00
#SBATCH --partition=htc

YAML=/sps/lbmc/nmendibo/nucleus-src/config.yaml
OUTDIR=/sps/lbmc/nmendibo/nucleus-data/
MAINPY=/sps/lbmc/nmendibo/nucleus-src/src/nucleus/main.py

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1

CONDA_ROOT=/pbs/home/n/nmendiboure/miniforge3
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate hoomd-nucleus-env

echo "Job started on $(hostname) at $(date)"
echo "Running on ${SLURM_NTASKS} total tasks"

# Run with output to local TMPDIR
mpiexec --bind-to core --map-by core -n ${SLURM_NTASKS} python3 $MAINPY run -i $YAML -o $OUTDIR

if [ $? -ne 0 ]; then
    echo "HOOMD-BLUE nucleus run command failed. Exiting."
    exit 1
fi


echo "Run script complete."
