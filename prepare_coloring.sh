#!/bin/sh

#SBATCH --output=logs/job%j.log
#SBATCH --error=logs/job%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=V100
#SBATCH --gpus=1

set -x
srun python -u build_coloring.py --name coloring_10 --Mmin 5 --Mmax 10 --train_size 100000 --test_size 1000 --valid_size 1000
