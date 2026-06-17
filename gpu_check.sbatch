#!/bin/bash
#SBATCH -J gm2_gpu
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:10:00
#SBATCH -o /scratch/users/chensj16/projects/GraphMAE2/gpu_check.log
#SBATCH -e /scratch/users/chensj16/projects/GraphMAE2/gpu_check.log

export MAMBA_ROOT_PREFIX=/home/users/chensj16/micromamba
MM=/home/users/chensj16/s/bin/micromamba

echo "host: $(hostname)  date: $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

$MM run -n graphmae2 python - <<'PY'
import torch, dgl
print("torch", torch.__version__, "| cuda build", torch.version.cuda)
print("cuda available :", torch.cuda.is_available())
print("gpu            :", torch.cuda.get_device_name(0))
print("capability     :", torch.cuda.get_device_capability(0))
x = torch.randn(2000, 2000, device="cuda")
print("cuda matmul    :", (x @ x).shape, "ok")
g = dgl.graph(([0,1,2,3],[1,2,3,0])).to("cuda")
import dgl.function as fn
g.ndata["h"] = torch.randn(4, 8, device="cuda")
g.update_all(fn.copy_u("h","m"), fn.sum("m","h"))
print("dgl on cuda    :", g.ndata["h"].device, "message-passing ok")
print("=== GPU VERIFY OK ===")
PY
echo "done $(date)"
