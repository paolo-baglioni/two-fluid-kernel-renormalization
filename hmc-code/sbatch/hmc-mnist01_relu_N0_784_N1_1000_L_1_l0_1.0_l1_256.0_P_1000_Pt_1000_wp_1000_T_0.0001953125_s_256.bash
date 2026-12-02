#!/bin/bash

#SBATCH --partition=gpu_fisstat
#SBATCH --qos=gpu_fisstat
#SBATCH --gres=gpu:l40s_fisstat:1
#SBATCH --mem=35G
#SBATCH --time=0-24:00:00
#SBATCH --output=./report/%x.o%j
#SBATCH --job-name=hmc_mnist01_relu_N0_784_N1_1000_L_1_l0_1.0_l1_256.0_P_1000_Pt_1000_wp_1000_T_0.0001953125_s_256

module load cuda/12.4.1

cd
source ~/.bashrc
conda activate /hpc/archive/G_FISSTAT/for-numpyro
cd /hpc/archive/G_FISSTAT/2fkr/hmc-code

mkdir -p '../hmc-runs/hmc-mnist01_relu_N0_784_N1_1000_L_1_l0_1.0_l1_256.0_P_1000_Pt_1000_wp_1000_T_0.0001953125_s_256'
python3 main.py --N0 784 --N1 1000 --L 1 --l0 1.0 --l1 1.0 --T 0.05 --act relu --s 256 --task mnist --P 1000 --Pt 1000 --labels 0 1 --dataSeed 1234 --dataDir ../data --targetAccept 0.8 --epochs 50000000 --warmup 1000 --savingStep 10 --bufferSize 100 --seed 0 --thr 3.0 --saveCondensate --tag hmc --runsDir ../hmc-runs > '../hmc-runs/hmc-mnist01_relu_N0_784_N1_1000_L_1_l0_1.0_l1_256.0_P_1000_Pt_1000_wp_1000_T_0.0001953125_s_256/output.txt'
