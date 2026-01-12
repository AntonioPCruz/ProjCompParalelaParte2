#!/bin/bash
#SBATCH --job-name=zpic
#SBATCH --output=zpic.out
#SBATCH --error=zpic.err
#SBATCH --partition=normal-x86
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --time=00:05:00
#SBATCH --account=f202500010hpcvlabuminhox

module load OpenMPI/5.0.8-GCC-14.3.0

cd "$SLURM_SUBMIT_DIR"

srun ./zpic

