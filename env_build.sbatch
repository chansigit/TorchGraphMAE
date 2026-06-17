#!/bin/bash
# Run directly on a compute node: bash env_build.sbatch > env_build.log 2>&1
# Builds a DGL-FREE environment for TorchGraphMAE: python 3.10 | torch 2.4.0+cu124
# | torch-geometric 2.6.x (+ optional companion CUDA libs). No DGL.

set -uo pipefail

echo "=========================================================="
echo "host: $(hostname)   date: $(date)"
echo "=========================================================="

# ---- clean env (avoid Lmod site-packages leaking in) ----
command -v module >/dev/null 2>&1 && module purge 2>/dev/null || true
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1

# ---- caches / temp on scratch (never $HOME) ----
export MAMBA_ROOT_PREFIX=/home/users/chensj16/micromamba
export PIP_CACHE_DIR=/scratch/users/chensj16/.pip
mkdir -p /scratch/users/chensj16/.tmp_gm2
export TMPDIR="${L_SCRATCH:-/scratch/users/chensj16/.tmp_gm2}"
export PIP_NO_INPUT=1

MM=/home/users/chensj16/s/bin/micromamba
ENV=graphmae2
WHL="https://data.pyg.org/whl/torch-2.4.0+cu124.html"

echo "[1/5] (re)create env python 3.10"
$MM env remove -y -n "$ENV" 2>/dev/null || true
$MM create -y -n "$ENV" python=3.10 pip setuptools wheel || { echo "FATAL: env create failed"; exit 1; }

echo "[2/5] numpy<2"
$MM run -n "$ENV" pip install --only-binary=:all: "numpy<2" || { echo "FATAL"; exit 1; }

echo "[3/5] torch 2.4.0 (cu124)"
$MM run -n "$ENV" pip install --only-binary=:all: "torch==2.4.0" --index-url https://download.pytorch.org/whl/cu124 \
  || { echo "FATAL: torch install failed"; exit 1; }

echo "[4/5] torch-geometric + optional companion CUDA libs"
$MM run -n "$ENV" pip install --only-binary=:all: "torch-geometric>=2.5,<2.7" \
  || { echo "FATAL: torch-geometric install failed"; exit 1; }
# companion libs are optional (PyG falls back to native ops if absent / on old glibc)
$MM run -n "$ENV" pip install --only-binary=:all: \
  pyg-lib torch-scatter torch-sparse torch-cluster -f "$WHL" \
  || echo "WARN: companion libs failed (optional) -- PyG native fallback still works"

echo "[5/5] remaining deps + verify (no dgl)"
$MM run -n "$ENV" pip install --only-binary=:all: \
  ogb tqdm tensorboardX scikit-learn psutil matplotlib pyyaml pandas scipy \
  || { echo "FATAL: deps install failed"; exit 1; }
$MM run -n "$ENV" python - <<'PY'
import torch, torch_geometric as pyg, ogb, sklearn, yaml, scipy, numpy
from torch_geometric.nn import GATConv
from torch_geometric.utils import softmax, scatter, add_self_loops
print("python/torch:", torch.__version__, "| cuda avail:", torch.cuda.is_available())
print("torch_geometric:", pyg.__version__)
print("numpy:", numpy.__version__, "| scipy:", scipy.__version__, "| ogb:", ogb.__version__)
print("=== DGL-FREE ENV OK ===")
PY
echo "done at $(date)  | env: /scratch/users/chensj16/mambaenvs/${ENV}"
echo "next: ego-graph deps + ogbn-arxiv via  bash phase2_prep.sbatch  (minibatch only)"
