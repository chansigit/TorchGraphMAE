"""PyG-side ego-graph generation (local clustering) — port of datasets/localclustering.py.

Only the dataset loading changes (DGL -> PyG/OGB); the approximate-PageRank +
sweep-cut core is identical (pure numpy/scipy + localgraphclustering), so the
produced ego-graphs match the original pipeline. Output is a list
[train_nodes, val_nodes, test_nodes] of per-seed node-index arrays saved to
<save_dir>/<name>-lc-ego-graphs-<ego_size>.pt, consumed by lc_sampler_pyg.

Run:
    python -m datasets.localclustering_pyg --dataset ogbn-arxiv \
        --ego_size 256 --num_workers 4 --save_dir lc_ego_graphs
"""
import argparse
import multiprocessing
import os

import numpy as np
from scipy.sparse import csr_matrix
import torch

from localgraphclustering import GraphLocal, approximate_PageRank
from torch_geometric.utils import to_undirected, add_self_loops, remove_self_loops
from ogb.nodeproppred import PygNodePropPredDataset


OGB_DATA_ROOT = os.environ.get("OGB_DATA_ROOT", "dataset")


def my_sweep_cut(g, node):
    vol_sum = 0.0
    in_edge = 0.0
    conds = np.zeros_like(node, dtype=np.float32)
    for i in range(len(node)):
        idx = node[i]
        vol_sum += g.d[idx]
        denominator = min(vol_sum, g.vol_G - vol_sum)
        if denominator == 0.0:
            denominator = 1.0
        in_edge += 2 * sum([g.adjacency_matrix[idx, prev] for prev in node[:i + 1]])
        cut = vol_sum - in_edge
        conds[i] = cut / denominator
    return conds


def calc_local_clustering(args):
    i, log_steps, num_iter, ego_size, method = args
    if i % log_steps == 0:
        print(i, flush=True)
    node, ppr = approximate_PageRank(graphlocal, [i], iterations=num_iter, method=method, normalize=False)
    d_inv = graphlocal.dn[node]
    d_inv[d_inv > 1.0] = 1.0
    ppr_d_inv = ppr * d_inv
    output = list(zip(node, ppr_d_inv))[:ego_size]
    node, ppr_d_inv = zip(*sorted(output, key=lambda x: x[1], reverse=True))
    assert node[0] == i
    node = np.array(node, dtype=np.int32)
    # NOTE: the original computes conductances via my_sweep_cut here, but the
    # result (conds) is discarded — only the `node` arrays are saved and used by
    # lc_sampler. my_sweep_cut is O(ego_size^2) scipy sparse-element accesses and
    # was the dominant cost (hours). Skipped: output ego-graphs are identical.
    return node, None


def step1_local_clustering(edge_index, num_nodes, name, idx_split, ego_size=256, num_iter=1000,
                           log_steps=10000, num_workers=16, method='acl', save_dir=None):
    if save_dir is None:
        save_path = f"{name}-lc-ego-graphs-{ego_size}.pt"
    else:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{name}-lc-ego-graphs-{ego_size}.pt")

    row = edge_index[0].numpy()
    col = edge_index[1].numpy()
    adj = csr_matrix((np.ones(row.shape[0]), (row, col)), shape=(num_nodes, num_nodes))

    global graphlocal
    graphlocal = GraphLocal.from_sparse_adjacency(adj)
    print('graphlocal generated', flush=True)

    train_idx = idx_split["train"].cpu().numpy()
    valid_idx = idx_split["valid"].cpu().numpy()
    test_idx = idx_split["test"].cpu().numpy()

    def run(idx):
        with multiprocessing.Pool(num_workers) as pool:
            egos, _conds = zip(*pool.imap(
                calc_local_clustering,
                [(i, log_steps, num_iter, ego_size, method) for i in idx], chunksize=512))
        return egos

    ego_graphs_train = run(train_idx)
    print(f"train egos done: {len(ego_graphs_train)}", flush=True)
    ego_graphs_valid = run(valid_idx)
    print(f"valid egos done: {len(ego_graphs_valid)}", flush=True)
    ego_graphs_test = run(test_idx)
    print(f"test egos done: {len(ego_graphs_test)}", flush=True)

    ego_graphs = [ego_graphs_train, ego_graphs_valid, ego_graphs_test]
    torch.save(ego_graphs, save_path)
    print(f"saved -> {save_path}", flush=True)


def load_dataset_pyg(dataset_name):
    if not dataset_name.startswith("ogbn"):
        raise NotImplementedError(f"{dataset_name} not supported in this PyG ego-graph generator")
    ds = PygNodePropPredDataset(name=dataset_name, root=OGB_DATA_ROOT)
    data = ds[0]
    num_nodes = data.num_nodes
    # match DGL localclustering.preprocess: to_bidirected().remove_self_loop().add_self_loop().
    # The ACL PPR diffusion runs on the graph WITH exactly one self-loop per node — self-loops
    # change every node's degree (+1) and thus the degree-normalization and sweep ordering, so
    # they must be present for the generated ego-graphs to match the DGL reference.
    edge_index = to_undirected(data.edge_index, num_nodes=num_nodes)
    edge_index, _ = remove_self_loops(edge_index)
    edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
    split_idx = ds.get_idx_split()
    return edge_index, num_nodes, split_idx


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='LC ego-graph generation (PyG)')
    parser.add_argument('--dataset', type=str, default='ogbn-arxiv')
    parser.add_argument("--save_dir", type=str, default="lc_ego_graphs")
    parser.add_argument('--ego_size', type=int, default=256)
    parser.add_argument('--num_iter', type=int, default=1000)
    parser.add_argument('--log_steps', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--method', type=str, default='acl')
    parser.add_argument('--num_workers', type=int, default=4)
    args = parser.parse_args()
    print(args)

    np.random.seed(args.seed)
    edge_index, num_nodes, split_idx = load_dataset_pyg(args.dataset)
    step1_local_clustering(edge_index, num_nodes, args.dataset, split_idx, args.ego_size,
                           args.num_iter, args.log_steps, args.num_workers, args.method, args.save_dir)
