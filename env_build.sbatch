#!/bin/bash
# Run directly on this compute node: bash env_build.sbatch > env_build.log 2>&1
# HIGH-CUDA modern stack: python 3.10 | torch 2.4.0+cu124 | dgl 2.4.0+cu124
# (paper requires torch>=1.9.0; 2.4.0 satisfies, no upper bound. cu124 = CUDA 12.4.)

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

echo "[0/7] connectivity check"
curl -sI --max-time 20 https://pypi.org/simple/ | head -1 || echo "WARN: pypi unreachable"

echo "[1/7] (re)create env python 3.10 -> /scratch/users/chensj16/mambaenvs/${ENV}"
$MM env remove -y -n "$ENV" 2>/dev/null || true
$MM create -y -n "$ENV" python=3.10 pip setuptools wheel || { echo "FATAL: env create failed"; exit 1; }

echo "[2/7] pre-seed numpy<2 (so torch/dgl resolve the ENV numpy, not a leaked one)"
$MM run -n "$ENV" pip install --only-binary=:all: "numpy<2" \
  || { echo "FATAL: numpy install failed"; exit 1; }

echo "[3/7] install torch 2.4.0 (cu124)"
$MM run -n "$ENV" pip install --only-binary=:all: "torch==2.4.0" --index-url https://download.pytorch.org/whl/cu124 \
  || { echo "FATAL: torch install failed"; exit 1; }

echo "[4/7] install dgl 2.4.0 (cu124) -- prebuilt wheels only (no source builds)"
$MM run -n "$ENV" pip install --only-binary=:all: "dgl==2.4.0+cu124" \
  -f https://data.dgl.ai/wheels/torch-2.4/cu124/repo.html \
  || { echo "FATAL: dgl install failed"; exit 1; }

echo "[5/7] install remaining deps (prebuilt wheels only)"
$MM run -n "$ENV" pip install --only-binary=:all: \
  pandas ogb tqdm tensorboardX scikit-learn psutil matplotlib pyyaml wandb \
  || { echo "FATAL: deps install failed"; exit 1; }

echo "[6/7] verify imports + DGL API surface (no leakage -> all paths inside env)"
$MM run -n "$ENV" python - <<'PY'
import sys
import torch, dgl, ogb, sklearn, yaml, tensorboardX, wandb, psutil, matplotlib, scipy, numpy, pandas
print("python     :", sys.version.split()[0])
print("numpy      :", numpy.__version__, "->", numpy.__file__)
assert "mambaenvs/graphmae2" in numpy.__file__, "LEAK: numpy not from env!"
print("torch      :", torch.__version__, "| cuda build:", torch.version.cuda, "| cuda avail:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu        :", torch.cuda.get_device_name(0), "| capability:", torch.cuda.get_device_capability(0))
print("dgl        :", dgl.__version__, "->", "env" if "mambaenvs/graphmae2" in dgl.__file__ else dgl.__file__)
print("ogb        :", ogb.__version__, "| scipy:", scipy.__version__, "| sklearn:", sklearn.__version__)
print("pandas     :", pandas.__version__, "| wandb:", wandb.__version__, "| tbX:", tensorboardX.__version__)

# ---- CRITICAL (main repro path: GAT) ----
import dgl.function as fn
from dgl.ops import edge_softmax            # gat.py:8  -- MUST work
from dgl.utils import expand_as_pair        # gat.py / gcn.py
from dgl.sampling import random_walk, pack_traces   # saint_sampler.py
assert hasattr(fn, "u_add_v") and hasattr(fn, "u_mul_e") and hasattr(fn, "sum"), "message fns MISSING"
g = dgl.add_self_loop(dgl.remove_self_loop(dgl.graph(([0,1,2],[1,2,0]))))
_ = edge_softmax(g, torch.randn(g.num_edges(), 1))
print("CRITICAL DGL API (edge_softmax / message fns / sampling): OK")

# ---- OPTIONAL (only mag-scholar-f / GCN paths; not main repro) ----
warn = []
if not hasattr(fn, "copy_src"):
    warn.append("fn.copy_src removed -> gcn.py:128 copy_src->copy_u  (only if you use GCN encoder/decoder)")
try:
    _ = dgl.DGLGraph(([0,1],[1,0]))
except Exception as ex:
    warn.append(f"dgl.DGLGraph(...) broken -> lc_sampler.py:56 / localclustering.py:129 use dgl.graph(...)  (only mag-scholar-f / cluster-gen): {type(ex).__name__}")
for w in warn:
    print("OPTIONAL-PATCH-NEEDED:", w)
if not warn:
    print("OPTIONAL DGL API (copy_src / DGLGraph): also OK -- zero patches needed anywhere")
print("=== VERIFY OK ===")
PY
RC=$?

echo "[7/7] done (verify rc=$RC) at $(date)"
echo "env path: /scratch/users/chensj16/mambaenvs/${ENV}"
exit $RC
