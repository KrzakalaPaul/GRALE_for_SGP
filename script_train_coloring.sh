#!/bin/sh

#SBATCH --output=logs/job%j.log
#SBATCH --error=logs/job%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=V100
#SBATCH --gpus=1

set -x
srun python -u train.py --dataset COLORING_15 --run_name COLORING_15_train --n_grad_steps 600000 --n_warmup_steps 16000 
srun python -u finetune.py --run_name COLORING_15_train


srun python -u train.py --dataset COLORING_10 --run_name COLORING_10_train --n_grad_steps 300000 --n_warmup_steps 16000 
srun python -u finetune.py --run_name COLORING_10_train



