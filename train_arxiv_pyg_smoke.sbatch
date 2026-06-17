#!/bin/bash
#SBATCH -J gm2_arxiv_smoke
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -c 5
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH -o /scratch/users/chensj16/projects/GraphMAE2/train_arxiv_pyg_smoke.log
#SBATCH -e /scratch/users/chensj16/projects/GraphMAE2/train_arxiv_pyg_smoke.log

cd /scratch/users/chensj16/projects/GraphMAE2
command -v module >/dev/null 2>&1 && module purge 2>/dev/null || true
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export MAMBA_ROOT_PREFIX=/home/users/chensj16/micromamba
export OGB_DATA_ROOT=/scratch/users/chensj16/.ogb
MM=/home/users/chensj16/s/bin/micromamba

echo "host: $(hostname)  date: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "=========================================================="

# tiny end-to-end check of the minibatch PyG path (2 pretrain epochs, short probe)
$MM run -n graphmae2 python main_large_pyg.py \
  --device 0 --dataset ogbn-arxiv \
  --ego_graph_file_path ./lc_ego_graphs/ogbn-arxiv-lc-ego-graphs-256.pt \
  --data_dir data \
  --encoder gat --decoder gat \
  --num_layers 2 --num_dec_layers 1 --num_hidden 256 --num_heads 4 --num_out_heads 1 \
  --mask_rate 0.5 --remask_method random --num_remasking 1 \
  --in_drop 0.2 --attn_drop 0.1 --drop_edge_rate 0.5 \
  --loss_fn sce --alpha_l 4 --lam 1.0 \
  --lr 0.002 --weight_decay 0.04 --optimizer adamw \
  --max_epoch 2 --max_epoch_f 5 \
  --lr_f 0.005 --weight_decay_f 1e-4 \
  --activation prelu --scheduler \
  --batch_size 512 --batch_size_f 256 \
  --sampling_method lc \
  --linear_prob --seeds 0

echo "=========================================================="
echo "exit=$?  done $(date)"
