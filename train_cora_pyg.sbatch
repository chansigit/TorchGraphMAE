#!/bin/bash
#SBATCH -J gm2_cora_pyg
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -C GPU_SKU:RTX_2080Ti
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:10:00
#SBATCH -o /scratch/users/chensj16/projects/GraphMAE2/train_cora_pyg.log
#SBATCH -e /scratch/users/chensj16/projects/GraphMAE2/train_cora_pyg.log

cd /scratch/users/chensj16/projects/GraphMAE2

command -v module >/dev/null 2>&1 && module purge 2>/dev/null || true
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export MAMBA_ROOT_PREFIX=/home/users/chensj16/micromamba
export PYG_DATA_ROOT=/scratch/users/chensj16/.pyg     # keep cora off $HOME
mkdir -p "$PYG_DATA_ROOT"
MM=/home/users/chensj16/s/bin/micromamba

echo "host: $(hostname)  date: $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "=========================================================="

# Same config as train_cora.sbatch (DGL) + --use_cfg loads configs/cora.yaml.
# Apples-to-apples with the DGL run that reached TestAcc 0.842.
CUDA_VISIBLE_DEVICES=0 $MM run -n graphmae2 python main_full_batch_pyg.py \
  --device 0 \
  --dataset cora \
  --mask_method "random" \
  --remask_method "fixed" \
  --mask_rate 0.5 \
  --in_drop 0.2 \
  --attn_drop 0.1 \
  --num_layers 2 \
  --num_dec_layers 1 \
  --num_hidden 256 \
  --num_heads 4 \
  --num_out_heads 1 \
  --encoder "gat" \
  --decoder "gat" \
  --max_epoch 1000 \
  --max_epoch_f 300 \
  --lr 0.001 \
  --weight_decay 0.04 \
  --lr_f 0.005 \
  --weight_decay_f 1e-4 \
  --activation "prelu" \
  --loss_fn "sce" \
  --alpha_l 3 \
  --scheduler \
  --seeds 0 \
  --lam 0.5 \
  --linear_prob \
  --use_cfg

echo "=========================================================="
echo "exit=$?  done $(date)"
