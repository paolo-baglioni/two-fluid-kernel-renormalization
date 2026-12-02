#!/bin/bash

#SBATCH --partition=gpu_fisstat
#SBATCH --qos=gpu_fisstat
#SBATCH --gres=gpu:l40s_fisstat:1
#SBATCH --mem=35G
#SBATCH --time=0-24:00:00
#SBATCH --output=./report/%x.o%j
#SBATCH --job-name=hmc_mnist49_erf_N0_784_N1_1000_L_1_l0_1.0_l1_1.0_P_6000_Pt_1000_wp_1000_T_0.05

module load cuda/12.4.1

cd
source ~/.bashrc
conda activate /hpc/archive/G_FISSTAT/for-numpyro
cd /hpc/archive/G_FISSTAT/2fkr/hmc-code

mkdir -p '../hmc-runs/hmc-mnist49_erf_N0_784_N1_1000_L_1_l0_1.0_l1_1.0_P_6000_Pt_1000_wp_1000_T_0.05'
python3 main.py --N0 784 --N1 1000 --L 1 --l0 1.0 --l1 1.0 --T 0.05 --act erf --task mnist --P 6000 --Pt 1000 --labels 4 9 --dataSeed 1234 --dataDir ../data --targetAccept 0.8 --epochs 50000000 --warmup 1000 --savingStep 1 --bufferSize 1000 --seed 0 --thr 3.0 --saveCondensate --tag hmc --runsDir ../hmc-runs > '../hmc-runs/hmc-mnist49_erf_N0_784_N1_1000_L_1_l0_1.0_l1_1.0_P_6000_Pt_1000_wp_1000_T_0.05/output.txt'
