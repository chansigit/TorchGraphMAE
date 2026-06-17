"""PyG port of datasets/lc_sampler.py — the large-scale local-clustering (LC)
ego-graph minibatch data pipeline.

Key differences from the DGL version:
  - graph is an `edge_index` (+ num_nodes), not a DGL graph;
  - `graph.subgraph(ego_nodes)` + `dgl.batch(subgs)` are replaced by scipy-CSR
    induced-subgraph slicing (`A[nodes][:, nodes]`, C-level, preserves
    nodes[i]->i relabeling so the ego root stays at local index 0) followed by
    node-offset concatenation of edge_index — exactly mirroring dgl.batch;
  - a batch is returned as a PyG `Data` carrying x / edge_index / targets
    (root indices) / node_idx / optional root_label / drop_ei1 / drop_ei2.

The encoder/decoder (models/gat_pyg.py, models/edcoder_pyg.py) already operate
on arbitrary edge_index, so the batched subgraph feeds straight into them.

SAINT sampling is intentionally dropped (dead code: nothing imports it and only
"lc" is wired up).
"""
import os

import numpy as np
import scipy.sparse as sp
import torch
import torch.multiprocessing
from torch.utils.data import DataLoader
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected, remove_self_loops, add_self_loops, dropout_edge
from ogb.nodeproppred import PygNodePropPredDataset

from datasets.data_proc_pyg import scale_feats

torch.multiprocessing.set_sharing_strategy('file_system')

OGB_DATA_ROOT = os.environ.get("OGB_DATA_ROOT", "/scratch/users/chensj16/.ogb")


def load_dataset(data_dir, dataset_name):
    """Returns (feats, edge_index, num_nodes, label, split_idx). Mirrors
    lc_sampler.load_dataset: undirected + remove/add self-loop, arxiv feats scaled."""
    if dataset_name.startswith("ogbn"):
        dataset = PygNodePropPredDataset(name=dataset_name, root=OGB_DATA_ROOT)
        data = dataset[0]
        num_nodes = data.num_nodes
        edge_index = to_undirected(data.edge_index, num_nodes=num_nodes)
        edge_index, _ = remove_self_loops(edge_index)
        edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
        split_idx = dataset.get_idx_split()
        label = data.y.view(-1)
        feats = data.x
        if dataset_name in ("ogbn-arxiv", "ogbn-papers100M"):
            feats = scale_feats(feats)
    elif dataset_name == "mag-scholar-f":
        edge_index_np = np.load(os.path.join(data_dir, dataset_name, "edge_index_f.npy"))
        feats = torch.from_numpy(np.load(os.path.join(data_dir, "feature_f.npy"))).float()
        num_nodes = feats.shape[0]
        edge_index = torch.from_numpy(edge_index_np).long()
        edge_index, _ = remove_self_loops(edge_index)
        edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
        label = torch.from_numpy(np.load(os.path.join(data_dir, "label_f.npy"))).to(torch.long)
        split_idx = torch.load(os.path.join(data_dir, "split_idx_f.pt"))
    else:
        raise NotImplementedError

    return feats, edge_index, num_nodes, label, split_idx


class LinearProbingDataLoader(DataLoader):
    """Identical to the DGL version (no graph involved)."""
    def __init__(self, idx, feats, labels=None, **kwargs):
        self.labels = labels
        self.feats = feats
        kwargs["collate_fn"] = self.__collate_fn__
        super().__init__(dataset=idx, **kwargs)

    def __collate_fn__(self, batch_idx):
        feats = self.feats[batch_idx]
        label = self.labels[batch_idx]
        return feats, label


class OnlineLCLoader(DataLoader):
    """Builds batched induced ego-subgraphs on the fly, like the DGL OnlineLCLoader."""
    def __init__(self, root_nodes, edge_index, num_nodes, feats, labels=None, drop_edge_rate=0, **kwargs):
        self.labels = labels
        self._drop_edge_rate = drop_edge_rate
        self.ego_graph_nodes = root_nodes
        self.feats = feats

        # scipy CSR adjacency WITHOUT self-loops (re-added per batch); fast induced slicing
        ei, _ = remove_self_loops(edge_index)
        row = ei[0].numpy()
        col = ei[1].numpy()
        self._adj = sp.csr_matrix(
            (np.ones(row.shape[0], dtype=np.int8), (row, col)), shape=(num_nodes, num_nodes))

        dataset = np.arange(len(root_nodes))
        kwargs["collate_fn"] = self.__collate_fn__
        super().__init__(dataset, **kwargs)

    def _induced_edge_index(self, nodes):
        # induced subgraph among `nodes`, relabeled nodes[i] -> i (root nodes[0] -> 0)
        sub = self._adj[nodes][:, nodes].tocoo()
        return torch.from_numpy(np.vstack([sub.row, sub.col])).long()

    def __collate_fn__(self, batch_idx):
        ego_nodes = [self.ego_graph_nodes[i] for i in batch_idx]
        num_nodes = [x.shape[0] for x in ego_nodes]
        cum_num_nodes = np.cumsum([0] + num_nodes)

        eis = []
        for i, en in enumerate(ego_nodes):
            eis.append(self._induced_edge_index(en) + int(cum_num_nodes[i]))
        batched_noself = torch.cat(eis, dim=1) if eis else torch.empty(2, 0, dtype=torch.long)
        N = int(cum_num_nodes[-1])

        nodes = torch.from_numpy(np.concatenate(ego_nodes)).long()
        x = self.feats[nodes]
        targets = torch.from_numpy(cum_num_nodes[:-1].copy()).long()  # ego root local indices

        ei_main, _ = add_self_loops(batched_noself, num_nodes=N)
        data = Data(x=x, edge_index=ei_main, num_nodes=N)
        data.targets = targets
        data.node_idx = nodes
        if self.labels is not None:
            data.root_label = self.labels[batch_idx]

        if self._drop_edge_rate > 0:
            d1, _ = dropout_edge(batched_noself, p=self._drop_edge_rate)
            d1, _ = add_self_loops(d1, num_nodes=N)
            d2, _ = dropout_edge(batched_noself, p=self._drop_edge_rate)
            d2, _ = add_self_loops(d2, num_nodes=N)
            data.drop_ei1 = d1
            data.drop_ei2 = d2

        return data


def setup_training_data(dataset_name, data_dir, ego_graphs_file_path):
    feats, edge_index, num_nodes, labels, split_idx = load_dataset(data_dir, dataset_name)

    train_lbls = labels[split_idx["train"]]
    val_lbls = labels[split_idx["valid"]]
    test_lbls = labels[split_idx["test"]]
    labels = torch.cat([train_lbls, val_lbls, test_lbls])

    if not os.path.exists(ego_graphs_file_path):
        raise FileNotFoundError(f"{ego_graphs_file_path} doesn't exist")
    nodes = torch.load(ego_graphs_file_path)

    return feats, edge_index, num_nodes, labels, split_idx, nodes


def setup_training_dataloder(loader_type, training_nodes, edge_index, num_nodes, feats,
                             batch_size, drop_edge_rate=0, num_workers=8):
    if loader_type != "lc":
        raise NotImplementedError(f"{loader_type} is not implemented (only 'lc')")
    assert training_nodes is not None
    return OnlineLCLoader(
        training_nodes, edge_index, num_nodes, feats=feats, drop_edge_rate=drop_edge_rate,
        batch_size=batch_size, shuffle=True, drop_last=False,
        persistent_workers=(num_workers > 0), num_workers=num_workers)


def setup_eval_dataloder(loader_type, edge_index, num_nodes, feats, ego_graph_nodes=None,
                         batch_size=128, shuffle=False, num_workers=8):
    if loader_type != "lc":
        raise NotImplementedError(f"{loader_type} is not implemented (only 'lc')")
    assert ego_graph_nodes is not None
    return OnlineLCLoader(
        ego_graph_nodes, edge_index, num_nodes, feats, batch_size=batch_size, shuffle=shuffle,
        drop_last=False, persistent_workers=(num_workers > 0), num_workers=num_workers)


def setup_finetune_dataloder(loader_type, edge_index, num_nodes, feats, ego_graph_nodes, labels,
                             batch_size, shuffle=False, num_workers=8):
    if loader_type != "lc":
        raise NotImplementedError(f"{loader_type} is not implemented (only 'lc')")
    assert ego_graph_nodes is not None
    return OnlineLCLoader(
        ego_graph_nodes, edge_index, num_nodes, feats, labels=labels, batch_size=batch_size,
        shuffle=shuffle, drop_last=False, num_workers=num_workers,
        persistent_workers=(num_workers > 0))
