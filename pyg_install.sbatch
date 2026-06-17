#!/bin/bash
# Run directly on this compute node: bash pyg_install.sbatch > pyg_install.log 2>&1
# Installs PyG into the existing graphmae2 env (torch 2.4.0+cu124, py3.10).
# torch-geometric is pure-python; companion C++/CUDA libs come from the PyG wheel index.

set -uo pipefail

echo "=========================================================="
echo "host: $(hostname)   date: $(date)"
echo "=========================================================="

# ---- CLEAN ENV: stop Lmod py3.12 modules leaking into the py3.10 env ----
command -v module >/dev/null 2>&1 && module purge 2>/dev/null || true
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
echo "PYTHONPATH after cleanup = [${PYTHONPATH:-EMPTY}]"

# ---- caches / temp on scratch (never $HOME) ----
export MAMBA_ROOT_PREFIX=/home/users/chensj16/micromamba
export PIP_CACHE_DIR=/scratch/users/chensj16/.pip
mkdir -p /scratch/users/chensj16/.tmp_gm2
export TMPDIR="${L_SCRATCH:-/scratch/users/chensj16/.tmp_gm2}"
export PIP_NO_INPUT=1

MM=/home/users/chensj16/s/bin/micromamba
ENV=graphmae2
WHL="https://data.pyg.org/whl/torch-2.4.0+cu124.html"

echo "[1/3] torch-geometric (pure python) from PyPI"
$MM run -n "$ENV" pip install --only-binary=:all: "torch-geometric>=2.5,<2.7" \
  || { echo "FATAL: torch-geometric install failed"; exit 1; }

echo "[2/3] companion CUDA libs (pyg-lib torch-scatter torch-sparse torch-cluster) from PyG wheel index"
$MM run -n "$ENV" pip install --only-binary=:all: \
  pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv \
  -f "$WHL" \
  || { echo "WARN: one or more companion libs failed; PyG core still usable without them"; }

echo "[3/3] verify PyG import + a real GAT message-passing on GPU"
$MM run -n "$ENV" python - <<'PY'
import torch
import torch_geometric as pyg
from torch_geometric.nn import GATConv
from torch_geometric.utils import softmax, add_self_loop
print("torch        :", torch.__version__, "| cuda avail:", torch.cuda.is_available())
print("torch_geometric:", pyg.__version__, "->", "env" if "mambaenvs/graphmae2" in pyg.__file__ else pyg.__file__)
for name in ("pyg_lib", "torch_scatter", "torch_sparse", "torch_cluster"):
    try:
        m = __import__(name)
        print(f"{name:14s}:", getattr(m, "__version__", "ok"))
    except Exception as ex:
        print(f"{name:14s}: MISSING ({type(ex).__name__}) -- PyG falls back to native torch ops")

dev = "cuda" if torch.cuda.is_available() else "cpu"
ei = torch.tensor([[0,1,2,3],[1,2,3,0]], device=dev)
x = torch.randn(4, 16, device=dev)
conv = GATConv(16, 8, heads=4).to(dev)
out = conv(x, ei)
print("PyG GATConv out:", tuple(out.shape), "on", out.device, "OK")
print("=== PYG VERIFY OK ===")
PY
RC=$?
echo "done (verify rc=$RC) at $(date)"
exit $RC
