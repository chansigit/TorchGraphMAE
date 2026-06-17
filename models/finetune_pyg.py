"""PyG linear-probing evaluation for the cora full-batch migration phase.

Mirrors the full-batch parts of models/finetune.py:
  - linear_probing_full_batch
  - _linear_probing_full_batch
operating on a PyG `Data` object (x, edge_index, y, *_mask) instead of DGL ndata.
The minibatch finetune/eval paths are intentionally not ported in this phase.
"""
import copy

import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn

from utils import accuracy, set_random_seed, show_occupied_memory, get_current_lr
from datasets.lc_sampler_pyg import (
    setup_eval_dataloder,
    setup_finetune_dataloder,
    LinearProbingDataLoader,
)


class LogisticRegression(nn.Module):
    def __init__(self, num_dim, num_class):
        super().__init__()
        self.linear = nn.Linear(num_dim, num_class)

    def forward(self, x, *args):
        return self.linear(x)


def linear_probing_full_batch(model, data, x, num_classes, lr_f, weight_decay_f, max_epoch_f,
                              device, linear_prob=True, mute=False):
    model.eval()
    edge_index = data.edge_index.to(device)
    with torch.no_grad():
        x = model.embed(x.to(device), edge_index)
        in_feat = x.shape[1]
    encoder = LogisticRegression(in_feat, num_classes)

    num_finetune_params = [p.numel() for p in encoder.parameters() if p.requires_grad]
    if not mute:
        print(f"num parameters for finetuning: {sum(num_finetune_params)}")

    encoder.to(device)
    optimizer_f = torch.optim.Adam(encoder.parameters(), lr=lr_f, weight_decay=weight_decay_f)
    final_acc, estp_acc = _linear_probing_full_batch(encoder, data, x, optimizer_f, max_epoch_f, device, mute)
    return final_acc, estp_acc


def _linear_probing_full_batch(model, data, feat, optimizer, max_epoch, device, mute=False):
    criterion = torch.nn.CrossEntropyLoss()

    x = feat.to(device)
    train_mask = data.train_mask.to(device)
    val_mask = data.val_mask.to(device)
    test_mask = data.test_mask.to(device)
    labels = data.y.to(device)

    best_val_acc = 0
    best_val_epoch = 0
    best_model = None

    epoch_iter = range(max_epoch) if mute else tqdm(range(max_epoch))

    for epoch in epoch_iter:
        model.train()
        out = model(x)
        loss = criterion(out[train_mask], labels[train_mask])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            model.eval()
            pred = model(x)
            val_acc = accuracy(pred[val_mask], labels[val_mask])
            val_loss = criterion(pred[val_mask], labels[val_mask])
            test_acc = accuracy(pred[test_mask], labels[test_mask])
            test_loss = criterion(pred[test_mask], labels[test_mask])

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_val_epoch = epoch
            best_model = copy.deepcopy(model)

        if not mute:
            epoch_iter.set_description(
                f"# Epoch: {epoch}, train_loss:{loss.item(): .4f}, val_loss:{val_loss.item(): .4f}, "
                f"val_acc:{val_acc}, test_loss:{test_loss.item(): .4f}, test_acc:{test_acc: .4f}")

    best_model.eval()
    with torch.no_grad():
        pred = best_model(x)
        estp_test_acc = accuracy(pred[test_mask], labels[test_mask])
    if mute:
        print(f"# IGNORE: --- TestAcc: {test_acc:.4f}, early-stopping-TestAcc: {estp_test_acc:.4f}, Best ValAcc: {best_val_acc:.4f} in epoch {best_val_epoch} --- ")
    else:
        print(f"--- TestAcc: {test_acc:.4f}, early-stopping-TestAcc: {estp_test_acc:.4f}, Best ValAcc: {best_val_acc:.4f} in epoch {best_val_epoch} --- ")

    return test_acc, estp_test_acc


# =====================================================================================
# Minibatch (LC ego-graph) evaluation — PyG port of the minibatch parts of finetune.py
# =====================================================================================

def node_classification_linear_probing(embeddings, labels, lr, weight_decay, max_epoch, device,
                                       mute=False, batch_size=-1, shuffle=True):
    """Pure-tensor linear probing on precomputed embeddings (PyG port)."""
    criterion = torch.nn.CrossEntropyLoss()
    train_emb, val_emb, test_emb = embeddings
    train_label, val_label, test_label = [l.to(torch.long) for l in labels]

    best_val_acc = 0
    best_val_epoch = 0
    best_model = None
    epoch_iter = range(max_epoch) if mute else tqdm(range(max_epoch))

    encoder = LogisticRegression(train_emb.shape[1], int(train_label.max().item() + 1)).to(device)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=lr, weight_decay=weight_decay)

    # batch_size <= 0 means full-batch (one batch covering all nodes). The DGL original's
    # equivalent else-branch was itself broken (it tried to unpack a raw index array); this
    # gives the same documented semantics correctly.
    def _mk_loader(emb, label, shuffle_):
        bs = batch_size if batch_size > 0 else len(emb)
        return LinearProbingDataLoader(np.arange(len(emb)), emb, label, batch_size=bs, num_workers=0, shuffle=shuffle_)

    train_loader = _mk_loader(train_emb, train_label, shuffle)
    val_loader = _mk_loader(val_emb, val_label, False)
    test_loader = _mk_loader(test_emb, test_label, False)

    def eval_forward(loader, _label):
        pred_all = []
        for batch_x, _ in loader:
            batch_x = batch_x.to(device)
            pred = encoder(batch_x)
            pred_all.append(pred.cpu())
        pred = torch.cat(pred_all, dim=0)
        return accuracy(pred, _label)

    for epoch in epoch_iter:
        encoder.train()
        for batch_x, batch_label in train_loader:
            batch_x = batch_x.to(device)
            batch_label = batch_label.to(device)
            pred = encoder(batch_x)
            loss = criterion(pred, batch_label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            encoder.eval()
            val_acc = eval_forward(val_loader, val_label)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_val_epoch = epoch
            best_model = copy.deepcopy(encoder)
        if not mute:
            epoch_iter.set_description(f"# Epoch: {epoch}, train_loss:{loss.item(): .4f}, val_acc:{val_acc:.4f}")

    best_model.eval()
    encoder = best_model
    with torch.no_grad():
        test_acc = eval_forward(test_loader, test_label)
    print(f"--- TestAcc: {test_acc:.4f}, Best ValAcc: {best_val_acc:.4f} in epoch {best_val_epoch} ---")
    return test_acc


def linear_probing_minibatch(model, edge_index, num_nodes, feats, ego_graph_nodes, labels,
                             lr_f, weight_decay_f, max_epoch_f, device, batch_size=-1, shuffle=True):
    logging_info = "-- Linear Probing (minibatch) --"
    print(logging_info)
    train_egs, val_egs, test_egs = ego_graph_nodes
    num_train, num_val = len(train_egs), len(val_egs)
    train_lbls, val_lbls, test_lbls = labels

    eval_loader = setup_eval_dataloder("lc", edge_index, num_nodes, feats,
                                       train_egs + val_egs + test_egs, 512)
    with torch.no_grad():
        model.eval()
        embeddings = []
        for batch in tqdm(eval_loader, desc="Infering..."):
            batch = batch.to(device)
            batch_emb = model.embed(batch.x, batch.edge_index)[batch.targets]
            embeddings.append(batch_emb.cpu())
    embeddings = torch.cat(embeddings, dim=0)

    train_emb = embeddings[:num_train]
    val_emb = embeddings[num_train:num_train + num_val]
    test_emb = embeddings[num_train + num_val:]

    bs = 5120
    acc = []
    for i in range(10):
        print(f"####### Run seed {i} for LinearProbing...")
        set_random_seed(i)
        test_acc = node_classification_linear_probing(
            (train_emb, val_emb, test_emb), (train_lbls, val_lbls, test_lbls),
            lr_f, weight_decay_f, max_epoch_f, device, batch_size=bs, shuffle=shuffle)
        acc.append(test_acc)
    print(f"# final_acc: {np.mean(acc):.4f}, std: {np.std(acc):.4f}")
    return np.mean(acc)


def finetune(model, edge_index, num_nodes, feats, ego_graph_nodes, labels, split_idx,
             lr_f, weight_decay_f, max_epoch_f, use_scheduler, batch_size, device,
             logger=None, full_graph_forward=False):
    logging_info = "-- Finetuning (minibatch) --"
    print(logging_info)
    train_egs, val_egs, test_egs = ego_graph_nodes
    train_lbls, val_lbls, test_lbls = [x.long() for x in labels]
    num_classes = max(train_lbls.max().item(), val_lbls.max().item(), test_lbls.max().item()) + 1

    model = model.get_encoder()
    model.reset_classifier(int(num_classes))
    model = model.to(device)
    criterion = torch.nn.CrossEntropyLoss()

    train_loader = setup_finetune_dataloder("lc", edge_index, num_nodes, feats, train_egs, train_lbls, batch_size=batch_size, shuffle=True)
    val_loader = setup_finetune_dataloder("lc", edge_index, num_nodes, feats, val_egs, val_lbls, batch_size=batch_size, shuffle=False)
    test_loader = setup_finetune_dataloder("lc", edge_index, num_nodes, feats, test_egs, test_lbls, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_f, weight_decay=weight_decay_f)
    if use_scheduler and max_epoch_f > 0:
        warmup = max(1, int(max_epoch_f * 0.1))
        sched = lambda e: e / warmup if e < warmup else (1 + np.cos((e - warmup) * np.pi / (max_epoch_f - warmup))) * 0.5
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=sched)
    else:
        scheduler = None

    val_nid = split_idx["valid"]
    test_nid = split_idx["test"]

    def eval_with_lc(m, loader):
        m.eval()
        preds = []
        with torch.no_grad():
            for batch in tqdm(loader):
                batch = batch.to(device)
                pred = m(batch.x, batch.edge_index)[batch.targets]
                preds.append(pred.argmax(1) == batch.root_label.to(device))
        return torch.cat(preds).float().mean().item()

    def eval_full_prop(m, ei, nfeat, vnid, tnid, device):
        m.eval()
        with torch.no_grad():
            pred = m.inference(nfeat, ei, batch_size, device)
        m.train()
        return accuracy(pred[vnid], val_lbls.cpu()), accuracy(pred[tnid], test_lbls.cpu())

    best_val_acc = 0
    best_model = None
    best_epoch = 0
    test_acc = 0
    early_stop_cnt = 0

    for epoch in range(max_epoch_f):
        if epoch == 0:
            if scheduler is not None:
                scheduler.step()
            continue
        if early_stop_cnt >= 10:
            break
        model.train()
        losses = []
        epoch_iter = tqdm(train_loader)
        for batch in epoch_iter:
            batch = batch.to(device)
            pred = model(batch.x, batch.edge_index)[batch.targets]
            loss = criterion(pred, batch.root_label.to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            epoch_iter.set_description(f"Finetuning | train_loss: {loss.item():.4f}, Mem: {show_occupied_memory():.1f}MB")
            losses.append(loss.item())
        if scheduler is not None:
            scheduler.step()

        if not full_graph_forward:
            val_acc = eval_with_lc(model, val_loader)
            _test_acc = 0
        else:
            val_acc, _test_acc = eval_full_prop(model, edge_index, feats, val_nid, test_nid, device)
            model = model.to(device)

        if val_acc > best_val_acc:
            best_model = copy.deepcopy(model)
            best_val_acc = val_acc
            test_acc = _test_acc
            best_epoch = epoch
            early_stop_cnt = 0
        else:
            early_stop_cnt += 1

        print(f"# Finetune Epoch {epoch} | train_loss: {np.mean(losses):.4f}, ValAcc: {val_acc:.4f}, "
              f"BestValAcc: {best_val_acc:.4f}, TestAcc: {test_acc:.4f}, lr_f: {get_current_lr(optimizer):.6f}")

    model = best_model
    if not full_graph_forward:
        test_acc = eval_with_lc(model, test_loader)
    print(f"Finetune | TestAcc: {test_acc:.4f} from Epoch {best_epoch}")
    return test_acc
