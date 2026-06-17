#!/bin/bash
#SBATCH -J gm2_arxiv_pyg
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -C GPU_MEM:48GB
#SBATCH -c 5
#SBATCH --mem=48G
#SBATCH -t 08:00:00
#SBATCH -o /scratch/users/chensj16/projects/GraphMAE2/train_arxiv_pyg.log
#SBATCH -e /scratch/users/chensj16/projects/GraphMAE2/train_arxiv_pyg.log

cd /scratch/users/chensj16/projects/GraphMAE2
command -v module >/dev/null 2>&1 && module purge 2>/dev/null || true
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export MAMBA_ROOT_PREFIX=/home/users/chensj16/micromamba
export OGB_DATA_ROOT=/scratch/users/chensj16/.ogb
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # reduce fragmentation OOM
export GM2_SKIP_EVAL=1                                    # pretrain only; eval split out (run separately on local machine)
MM=/home/users/chensj16/s/bin/micromamba

echo "host: $(hostname)  date: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "=========================================================="

# Full ogbn-arxiv minibatch run; --use_cfg loads configs/ogbn-arxiv.yaml
# (linear_prob=True). Compare to paper ~0.717.
$MM run -n graphmae2 python main_large_pyg.py \
  --device 0 --dataset ogbn-arxiv \
  --ego_graph_file_path ./lc_ego_graphs/ogbn-arxiv-lc-ego-graphs-256.pt \
  --data_dir data \
  --encoder gat --decoder gat \
  --num_out_heads 1 --num_dec_layers 1 \
  --residual \
  --sampling_method lc \
  --seeds 0 \
  --use_cfg

echo "=========================================================="
echo "exit=$?  done $(date)"
