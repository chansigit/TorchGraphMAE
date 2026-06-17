# TorchGraphMAE — a PyG (PyTorch Geometric) port of GraphMAE2

This repository ports **[GraphMAE2](https://arxiv.org/abs/2304.04779)** (WWW'23) from
**DGL** to **PyTorch Geometric**. It is a **DGL-free** implementation: all graph computation
runs on `torch_geometric` (`edge_index` + `MessagePassing`/`scatter`/`softmax`), and
**DGL is not a dependency** anywhere in the codebase.

> The PyG entrypoints (`main_full_batch_pyg.py`, `main_large_pyg.py`) are semantically
> equivalent to the original GraphMAE2 entrypoints — verified against the DGL reference
> (Cora bit-identical, ogbn-arxiv end-to-end) before the DGL code was removed.

Motivation: DGL has had no release in over two years; PyG is actively maintained.

> The original GraphMAE2 README (DGL) is preserved as [`README_original.md`](README_original.md).

---

## Results

### Original GraphMAE2 (reference)

Accuracy reported by the original GraphMAE2 (THUDM, DGL) for the datasets this port targets:

| Dataset | Setting | GraphMAE2 (reported) |
|---|---|---|
| Cora | full-batch, transductive node clf, linear probing | ≈0.845 (paper) |
| ogbn-arxiv | minibatch (LC ego-graph), linear probing | **0.7189 ± 0.0003** |

The original also reports ogbn-products / mag-scholar-f / ogbn-papers100M — see
[`README_original.md`](README_original.md).

### TorchGraphMAE (this PyG port)

The port runs end-to-end on the same configs (`configs/<dataset>.yaml`) and protocol:
Cora full-batch and ogbn-arxiv minibatch both pretrain and evaluate without error, and
the core GAT/PreModel computation was verified against the DGL reference before the DGL
code was removed (Cora features bit-identical; see notes).

| Dataset | Setting | TorchGraphMAE (PyG) |
|---|---|---|
| Cora | full-batch, transductive node clf, linear probing | _TBD_ |
| ogbn-arxiv | minibatch (LC ego-graph), linear probing | _TBD_ |

> **Benchmark pending.** Numbers are intentionally left blank until a clean run is done
> with the **DGL-aligned ego-graph generation** — the PPR diffusion now runs on the graph
> *with* one self-loop per node, matching the original `preprocess`
> (`to_bidirected().remove_self_loop().add_self_loop()`; see implementation notes). Earlier
> ego-graphs were generated *without* self-loops, so any pre-fix numbers are not directly
> comparable and are not reported here.

---

## Installation

Python 3.10, CUDA 12.4 wheels (adjust to your CUDA):

```bash
# PyTorch
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124

# PyG core (pure Python) + optional accelerators (native-torch fallback if absent)
pip install torch-geometric
pip install pyg-lib torch-scatter torch-sparse torch-cluster \
    -f https://data.pyg.org/whl/torch-2.4.0+cu124.html

# misc
pip install ogb scikit-learn pyyaml tqdm tensorboardX scipy

# ONLY for ogbn-arxiv ego-graph generation (minibatch path):
SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True pip install localgraphclustering
```

DGL is **not** required or imported anywhere in this repository.

<details>
<summary>Troubleshooting on old Linux (e.g. RHEL7 / glibc &lt; 2.27)</summary>

- `pyg-lib`/`torch-sparse` wheels may need `GLIBC_2.27+`. They are optional (PyG falls
  back to native ops); either skip them or patch the `.so` with
  [`polyfill-glibc`](https://github.com/corsix/polyfill-glibc) (`--target-glibc=2.17`).
- `localgraphclustering` ships a stale `libgraph.so` (missing `MQI_weighted64`); rebuild it:
  `cd <site-packages>/localgraphclustering/src/lib/graph_lib_test && make clean && make libgraph.so CXX=g++`
</details>

---

## Usage

### Full-batch (Cora / CiteSeer / PubMed)

```bash
python main_full_batch_pyg.py --dataset cora --seeds 0 --use_cfg
```

Pretrains the masked graph autoencoder, then runs linear probing. Data auto-downloads via
PyG `Planetoid` to `$PYG_DATA_ROOT` (default `dataset/planetoid`).

### Minibatch (ogbn-arxiv)

**Step 1 — generate LC ego-graphs** (one-time preprocessing, ~8 min for arxiv):

```bash
python -m datasets.localclustering_pyg --dataset ogbn-arxiv \
    --ego_size 256 --num_workers 4 --save_dir lc_ego_graphs
```

**Step 2 — pretrain** (GPU; ~30GB peak → use a ≥32GB card):

```bash
python main_large_pyg.py --dataset ogbn-arxiv --use_cfg \
    --encoder gat --decoder gat --num_out_heads 1 --num_dec_layers 1 --residual \
    --sampling_method lc --seeds 0 \
    --ego_graph_file_path lc_ego_graphs/ogbn-arxiv-lc-ego-graphs-256.pt --data_dir dataset
```

Set `GM2_SKIP_EVAL=1` to stop after pretraining (checkpoint saved), then evaluate
separately by adding `--load_model --checkpoint_path <ckpt>`.

ogbn-arxiv data auto-downloads via OGB to `$OGB_DATA_ROOT` (default `dataset`).

---

## Module map

These PyG modules are the implementation; they replaced the original DGL modules, which
have been **removed** from this repository:

| PyG module | Original DGL module (removed) | Notes |
|---|---|---|
| `models/gat_pyg.py` | `models/gat.py` | GAT as `edge_index` message passing |
| `models/edcoder_pyg.py` | `models/edcoder.py` | `PreModel` masked autoencoder |
| `models/finetune_pyg.py` | `models/finetune.py` | linear probing + finetune eval |
| `datasets/data_proc_pyg.py` | `datasets/data_proc.py` | `Planetoid` loader |
| `datasets/lc_sampler_pyg.py` | `datasets/lc_sampler.py` | LC ego-graph minibatch loader |
| `datasets/localclustering_pyg.py` | `datasets/localclustering.py` | ego-graph generation (PPR) |
| `main_full_batch_pyg.py` | `main_full_batch.py` | full-batch entry |
| `main_large_pyg.py` | `main_large.py` | minibatch entry |

---

## Implementation notes

**GATConv (the only real graph computation).** DGL's attention decomposition
`aᵀ[Wh_i‖Wh_j] = a_l·Wh_i + a_r·Wh_j` maps exactly onto PyG:

| DGL | PyG |
|---|---|
| `apply_edges(u_add_v('el','er'))` | `e = el[src] + er[dst]` |
| `dgl.ops.edge_softmax(g, e)` | `torch_geometric.utils.softmax(e, index=dst)` |
| `update_all(u_mul_e('ft','a'), sum)` | `scatter(ft[src]*a, dst, reduce='sum')` |

This is a numerical equivalence, not an approximation. The original's residual quirk
(residual skipped when `in == out*heads`) is faithfully preserved.

**Data fidelity (Cora).** DGL `CoraGraphDataset` returns **row-normalized** features while
PyG `Planetoid` returns **raw binary** features. GraphMAE2 does no feature scaling for small
datasets, so the loader applies `NormalizeFeatures()` (L1) — making features bit-identical
to DGL (verified `max-abs-diff = 0.0`; edges/labels/splits already identical).

**LC ego-graph minibatching.** `dgl.batch([graph.subgraph(nodes)...])` is replaced by
scipy-CSR induced-subgraph slicing (`A[nodes][:, nodes]`, preserving the `nodes[i]→i`
relabeling so the ego root stays at local index 0) plus node-offset `edge_index`
concatenation — verified to produce graphs identical to `dgl.batch` (edge-set symdiff = 0).

**Ego-graph PPR self-loops.** The original `preprocess` runs the ACL approximate-PageRank
diffusion on `to_bidirected().remove_self_loop().add_self_loop()` — i.e. on the graph *with*
exactly one self-loop per node. Self-loops raise every node's degree by 1 (a lazy random
walk) and feed the `ppr * (1/deg)` ranking that selects the top-`ego_size` neighbors, so they
must be present for the generated ego-graphs to match DGL. `localclustering_pyg.load_dataset_pyg`
reproduces this (`to_undirected` → `remove_self_loops` → `add_self_loops`).

**Ego-graph generation speedup.** The original computes `conds` via `my_sweep_cut`
(O(ego_size²) sparse accesses) but never saves or uses it; dropping it cuts generation from
hours to ~8 min on ogbn-arxiv with no change to the output ego-graphs.

---

## Dropped from the original (not in this PyG version)

- `models/gcn.py` (GCN backbone) — not ported; no config uses it (GAT is the default everywhere).
- `datasets/saint_sampler.py` — dead code in the original (nothing imported it; only `lc` sampling was wired up).

---

## Credits

Original method and code: **GraphMAE2** by Hou et al. (THUDM),
<https://github.com/THUDM/GraphMAE2>.

```bibtex
@inproceedings{hou2023graphmae2,
  title={GraphMAE2: A Decoding-Enhanced Masked Self-Supervised Graph Learner},
  author={Hou, Zhenyu and He, Yufei and Cen, Yukuo and Liu, Xiao and Dong, Yuxiao and Kharlamov, Evgeny and Tang, Jie},
  booktitle={WWW},
  year={2023}
}
```
