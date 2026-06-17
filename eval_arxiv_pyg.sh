#!/bin/bash
# Run ON THIS MACHINE (compute-node session) AFTER the pretrain job finishes.
# Loads the pretrained checkpoint and runs evaluation only (no pretraining).
# CPU eval (this node has no GPU): --device -1.
#   bash eval_arxiv_pyg.sh > eval_arxiv_pyg.log 2>&1
set -uo pipefail
cd /scratch/users/chensj16/projects/GraphMAE2

command -v module >/dev/null 2>&1 && module purge 2>/dev/null || true
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export MAMBA_ROOT_PREFIX=/home/users/chensj16/micromamba
export OGB_DATA_ROOT=/scratch/users/chensj16/.ogb
# NOTE: do NOT set GM2_SKIP_EVAL here — we WANT the eval to run.
MM=/home/users/chensj16/s/bin/micromamba

CKPT=checkpoints/gat_gat_1024_4_ogbn-arxiv_0.5_1024_checkpoint.pt
echo "host: $(hostname)  date: $(date)"
echo "checkpoint: $CKPT  ($(ls -la $CKPT 2>/dev/null | awk '{print $5}') bytes)"
echo "=========================================================="

$MM run -n graphmae2 python main_large_pyg.py \
  --device -1 --dataset ogbn-arxiv \
  --ego_graph_file_path ./lc_ego_graphs/ogbn-arxiv-lc-ego-graphs-256.pt \
  --data_dir data \
  --encoder gat --decoder gat \
  --num_out_heads 1 --num_dec_layers 1 \
  --residual \
  --sampling_method lc \
  --seeds 0 \
  --use_cfg \
  --load_model --checkpoint_path "$CKPT"

echo "=========================================================="
echo "exit=$?  done $(date)"
