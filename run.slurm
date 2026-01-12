#!/bin/bash
#SBATCH --job-name=zpic-mpi
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --partition=dev-arm
#SBATCH --account=f202500010hpcvlabuminhoa
#SBATCH --output=zpic.out
#SBATCH --error=zpic.err

module load OpenMPI

srun --cpu-bind=none ./zpic