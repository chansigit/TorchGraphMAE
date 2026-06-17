"""PyG entry point for GraphMAE2 large-scale (LC ego-graph minibatch) training.

Counterpart of main_large.py, on PyG (edge_index + batched ego-subgraphs).
Pretrain on LC ego-graphs, then linear-probing or full finetune evaluation.

    python main_large_pyg.py --dataset ogbn-arxiv --use_cfg \
        --ego_graph_file_path lc_ego_graphs/ogbn-arxiv-lc-ego-graphs-256.pt \
        --data_dir data
"""
import logging
import os

import numpy as np
from tqdm import tqdm
import torch

from utils import (
    build_args,
    create_optimizer,
    set_random_seed,
    load_best_configs,
    show_occupied_memory,
)
from models.edcoder_pyg import build_model
from datasets.lc_sampler_pyg import setup_training_dataloder, setup_training_data
from models.finetune_pyg import linear_probing_minibatch, finetune

import warnings
warnings.filterwarnings("ignore")
logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)


def evaluate(model, edge_index, num_nodes, feats, labels, split_idx,
             lr_f, weight_decay_f, max_epoch_f, linear_prob=True, device=0,
             batch_size=256, logger=None, ego_graph_nodes=None, label_rate=1.0,
             full_graph_forward=False, shuffle=True):
    logging.info("Using `lc` for evaluation...")
    num_train, num_val, num_test = [split_idx[k].shape[0] for k in ["train", "valid", "test"]]

    train_g_idx = np.arange(0, num_train)
    val_g_idx = np.arange(num_train, num_train + num_val)
    test_g_idx = np.arange(num_train + num_val, num_train + num_val + num_test)

    train_ego = [ego_graph_nodes[i] for i in train_g_idx]
    val_ego = [ego_graph_nodes[i] for i in val_g_idx]
    test_ego = [ego_graph_nodes[i] for i in test_g_idx]
    train_lbls, val_lbls, test_lbls = labels[train_g_idx], labels[val_g_idx], labels[test_g_idx]

    assert len(train_ego) == len(train_lbls)
    assert len(val_ego) == len(val_lbls)
    assert len(test_ego) == len(test_lbls)
    print(f"num_train: {num_train}, num_val: {num_val}, num_test: {num_test}")

    if linear_prob:
        result = linear_probing_minibatch(
            model, edge_index, num_nodes, feats,
            [train_ego, val_ego, test_ego], [train_lbls, val_lbls, test_lbls],
            lr_f=lr_f, weight_decay_f=weight_decay_f, max_epoch_f=max_epoch_f,
            batch_size=batch_size, device=device, shuffle=shuffle)
    else:
        max_epoch_f = max_epoch_f // 2
        if label_rate < 1.0:
            rand_idx = np.arange(len(train_ego))
            np.random.shuffle(rand_idx)
            rand_idx = rand_idx[:int(label_rate * len(train_ego))]
            train_ego = [train_ego[i] for i in rand_idx]
            train_lbls = train_lbls[rand_idx]
        result = finetune(
            model, edge_index, num_nodes, feats,
            [train_ego, val_ego, test_ego], [train_lbls, val_lbls, test_lbls],
            split_idx=split_idx, lr_f=lr_f, weight_decay_f=weight_decay_f,
            max_epoch_f=max_epoch_f, use_scheduler=True, batch_size=batch_size,
            device=device, logger=logger, full_graph_forward=full_graph_forward)
    return result


def pretrain(model, feats, edge_index, num_nodes, ego_graph_nodes, max_epoch, device,
             use_scheduler, lr, weight_decay, batch_size=512, sampling_method="lc",
             optimizer="adam", drop_edge_rate=0, save_path=None):
    logging.info("start training..")
    model = model.to(device)
    optimizer = create_optimizer(optimizer, model, lr, weight_decay)

    dataloader = setup_training_dataloder(
        sampling_method, ego_graph_nodes, edge_index, num_nodes, feats,
        batch_size=batch_size, drop_edge_rate=drop_edge_rate)
    logging.info(f"After creating dataloader: Memory: {show_occupied_memory():.2f} MB")

    if use_scheduler and max_epoch > 0:
        scheduler = lambda epoch: (1 + np.cos((epoch) * np.pi / max_epoch)) * 0.5
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=scheduler)
    else:
        scheduler = None

    for epoch in range(max_epoch):
        epoch_iter = tqdm(dataloader)
        losses = []
        for batch in epoch_iter:
            model.train()
            batch = batch.to(device)
            if drop_edge_rate > 0:
                loss = model(batch.x, batch.edge_index, batch.targets, epoch, batch.drop_ei1, batch.drop_ei2)
            else:
                loss = model(batch.x, batch.edge_index, batch.targets, epoch)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
            optimizer.step()
            epoch_iter.set_description(f"train_loss: {loss.item():.4f}, Mem: {show_occupied_memory():.1f}MB")
            losses.append(loss.item())
        if scheduler is not None:
            scheduler.step()
        if save_path is not None:
            torch.save(model.state_dict(), save_path)
        print(f"# Epoch {epoch} | train_loss: {np.mean(losses):.4f}, Mem: {show_occupied_memory():.2f} MB")
    return model


if __name__ == "__main__":
    args = build_args()
    if args.use_cfg:
        args = load_best_configs(args)
    device = "cpu" if args.device < 0 else f"cuda:{args.device}"
    seeds = args.seeds
    dataset_name = args.dataset
    max_epoch = args.max_epoch
    max_epoch_f = args.max_epoch_f
    num_hidden = args.num_hidden
    num_layers = args.num_layers
    encoder_type = args.encoder
    decoder_type = args.decoder
    drop_edge_rate = args.drop_edge_rate
    optim_type = args.optimizer
    loss_fn = args.loss_fn
    lr = args.lr
    weight_decay = args.weight_decay
    lr_f = args.lr_f
    weight_decay_f = args.weight_decay_f
    linear_prob = args.linear_prob
    load_model = args.load_model
    logs = args.logging
    use_scheduler = args.scheduler
    batch_size = args.batch_size
    batch_size_f = args.batch_size_f
    sampling_method = args.sampling_method
    ego_graph_file_path = args.ego_graph_file_path
    data_dir = args.data_dir
    label_rate = args.label_rate
    full_graph_forward = hasattr(args, "full_graph_forward") and args.full_graph_forward and not linear_prob

    model_dir = "checkpoints"
    os.makedirs(model_dir, exist_ok=True)

    set_random_seed(0)
    print(args)

    logging.info(f"Before loading data, occupied memory: {show_occupied_memory():.2f} MB")
    feats, edge_index, num_nodes, labels, split_idx, ego_graph_nodes = setup_training_data(
        dataset_name, data_dir, ego_graph_file_path)
    if dataset_name == "ogbn-papers100M":
        pretrain_ego_graph_nodes = ego_graph_nodes[0] + ego_graph_nodes[1] + ego_graph_nodes[2] + ego_graph_nodes[3]
    else:
        pretrain_ego_graph_nodes = ego_graph_nodes[0] + ego_graph_nodes[1] + ego_graph_nodes[2]
    ego_graph_nodes = ego_graph_nodes[0] + ego_graph_nodes[1] + ego_graph_nodes[2]  # train+val+test
    logging.info(f"After loading data, occupied memory: {show_occupied_memory():.2f} MB")

    args.num_features = feats.shape[1]
    model_name = f"{encoder_type}_{decoder_type}_{num_hidden}_{num_layers}_{dataset_name}_{args.mask_rate}_{num_hidden}_checkpoint.pt"
    save_path = os.path.join(model_dir, model_name)

    model = build_model(args)

    if not args.no_pretrain:
        if not load_model:
            logging.info("---- start pretraining ----")
            model = pretrain(model, feats, edge_index, num_nodes, pretrain_ego_graph_nodes,
                             max_epoch=max_epoch, device=device, use_scheduler=use_scheduler, lr=lr,
                             weight_decay=weight_decay, batch_size=batch_size, drop_edge_rate=drop_edge_rate,
                             sampling_method=sampling_method, optimizer=optim_type, save_path=save_path)
            model = model.cpu()
            logging.info(f"saving model to {save_path}...")
            torch.save(model.state_dict(), save_path)
        if load_model:
            model.load_state_dict(torch.load(os.path.join(args.checkpoint_path)))
            logging.info(f"Loading Model from {args.checkpoint_path}...")
    else:
        logging.info("--- no pretrain ---")

    # Split eval out: a training job sets GM2_SKIP_EVAL=1 to stop after
    # pretraining (checkpoint saved). Evaluation is then run separately
    # (e.g. on the local machine) via --load_model --checkpoint_path <save_path>.
    if os.environ.get("GM2_SKIP_EVAL"):
        logging.info(f"GM2_SKIP_EVAL=1 -> pretraining complete; checkpoint saved at {save_path}. Skipping evaluation.")
        print(f"# PRETRAIN DONE | checkpoint: {save_path}")
        import sys
        sys.exit(0)

    model = model.to(device)
    model.eval()
    logging.info("---- start finetuning / evaluation ----")

    final_accs = []
    for i, _ in enumerate(seeds):
        print(f"####### Run seed {seeds[i]}")
        set_random_seed(seeds[i])
        eval_model = build_model(args)
        eval_model.load_state_dict(model.state_dict())
        eval_model.to(device)

        final_acc = evaluate(
            eval_model, edge_index, num_nodes, feats, labels, split_idx,
            lr_f, weight_decay_f, max_epoch_f, device=device, batch_size=batch_size_f,
            ego_graph_nodes=ego_graph_nodes, linear_prob=linear_prob, label_rate=label_rate,
            full_graph_forward=full_graph_forward,
            shuffle=False if dataset_name == "ogbn-papers100M" else True)
        final_accs.append(float(final_acc))
        print(f"Run {seeds[i]} | TestAcc: {final_acc:.4f}")

    print(f"# final_acc: {np.mean(final_accs):.4f}, std: {np.std(final_accs):.4f}")
