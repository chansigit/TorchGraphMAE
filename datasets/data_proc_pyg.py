"""PyG data loading for the cora full-batch migration phase.

Mirrors datasets/data_proc.py:load_small_dataset but returns a PyG `Data`
object (x, edge_index, y, train/val/test_mask) instead of a DGL graph.

DGL's CoraGraphDataset == the standard Planetoid Cora; load_small_dataset only
does `remove_self_loop().add_self_loop()` for small datasets (no feature
scaling), which we replicate here exactly.
"""
import os
import logging

import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils import remove_self_loops, add_self_loops
from sklearn.preprocessing import StandardScaler


PYG_DATA_ROOT = os.environ.get("PYG_DATA_ROOT", "/scratch/users/chensj16/.pyg")

_NAME = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}


def scale_feats(x):
    logging.info("### scaling features ###")
    scaler = StandardScaler()
    feats = x.numpy()
    scaler.fit(feats)
    feats = torch.from_numpy(scaler.transform(feats)).float()
    return feats


def load_small_dataset_pyg(dataset_name):
    assert dataset_name in _NAME, f"Unknown/unsupported dataset for PyG phase: {dataset_name}."
    # NormalizeFeatures = L1 row-normalization (each row / row-sum), matching
    # DGL CoraGraphDataset which returns row-normalized features. PyG Planetoid
    # returns RAW binary features by default, so this transform is required for
    # a faithful reproduction (verified to make features identical to DGL).
    dataset = Planetoid(root=PYG_DATA_ROOT, name=_NAME[dataset_name], transform=NormalizeFeatures())
    data = dataset[0]

    # match DGL: graph.remove_self_loop().add_self_loop()
    edge_index, _ = remove_self_loops(data.edge_index)
    edge_index, _ = add_self_loops(edge_index, num_nodes=data.num_nodes)
    data.edge_index = edge_index

    num_features = data.x.shape[1]
    num_classes = dataset.num_classes
    return data, (num_features, num_classes)
