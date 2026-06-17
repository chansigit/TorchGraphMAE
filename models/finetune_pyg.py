"""PyG linear-probing evaluation for the cora full-batch migration phase.

Mirrors the full-batch parts of models/finetune.py:
  - linear_probing_full_batch
  - _linear_probing_full_batch
operating on a PyG `Data` object (x, edge_index, y, *_mask) instead of DGL ndata.
The minibatch finetune/eval paths are intentionally not ported in this phase.
"""
import copy

from tqdm import tqdm
import torch
import torch.nn as nn

from utils import accuracy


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
