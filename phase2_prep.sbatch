#!/bin/bash
# Run directly on this compute node: bash phase2_prep.sbatch > phase2_prep.log 2>&1
# Phase 2 prerequisites: (1) localgraphclustering (ego-graph PageRank), (2) ogbn-arxiv download.

set -uo pipefail
echo "=== host: $(hostname)  date: $(date) ==="

command -v module >/dev/null 2>&1 && module purge 2>/dev/null || true
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export MAMBA_ROOT_PREFIX=/home/users/chensj16/micromamba
export PIP_CACHE_DIR=/scratch/users/chensj16/.pip
mkdir -p /scratch/users/chensj16/.tmp_gm2
export TMPDIR=/scratch/users/chensj16/.tmp_gm2
# a real compiler in case localgraphclustering builds from source
ml devel gcc/14.2.0 2>/dev/null || true
export CC=$(command -v gcc); export CXX=$(command -v g++)
echo "CC=$CC CXX=$CXX"

MM=/home/users/chensj16/s/bin/micromamba
ENV=graphmae2
export PYG_DATA_ROOT=/scratch/users/chensj16/.pyg
export OGB_DATA_ROOT=/scratch/users/chensj16/.ogb
mkdir -p "$PYG_DATA_ROOT" "$OGB_DATA_ROOT"

echo "[1/2] install localgraphclustering"
$MM run -n "$ENV" pip install localgraphclustering 2>&1 | tail -8
echo "--- import check ---"
$MM run -n "$ENV" python -c "import localgraphclustering as lgc; print('localgraphclustering import OK')" 2>&1 | tail -5

echo "[2/2] download ogbn-arxiv (PyG)"
$MM run -n "$ENV" python - <<PY
import os
from ogb.nodeproppred import PygNodePropPredDataset
root = os.environ["OGB_DATA_ROOT"]
ds = PygNodePropPredDataset(name="ogbn-arxiv", root=root)
d = ds[0]
print("ogbn-arxiv:", d)
print("num_nodes:", d.num_nodes, "num_edges:", d.edge_index.shape[1], "feat:", tuple(d.x.shape), "classes:", ds.num_classes)
si = ds.get_idx_split()
print("split:", {k: int(v.numel()) for k,v in si.items()})
PY
echo "=== done $(date) ==="
