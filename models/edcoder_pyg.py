"""PyG re-implementation of models/edcoder.py:PreModel for the cora full-batch
migration phase.

The graph is represented by `edge_index` (a [2, E] LongTensor) instead of a DGL
graph. PreModel only ever used the graph as an opaque carrier plus `g.num_nodes()`
and `g.clone()`; with an immutable edge_index the clone is unnecessary and
num_nodes is just `x.size(0)`.

drop_edge (drop_g1/drop_g2) is not exercised by the cora config (drop_edge_rate=0),
so drop_ei1/drop_ei2 default to the full edge_index.
"""
from itertools import chain
from typing import Optional
from functools import partial

import torch
import torch.nn as nn

from .gat_pyg import GAT
from .loss_func import sce_loss


def setup_module(m_type, enc_dec, in_dim, num_hidden, out_dim, num_layers, dropout, activation,
                 residual, norm, nhead, nhead_out, attn_drop, negative_slope=0.2, concat_out=True, **kwargs) -> nn.Module:
    if m_type in ("gat", "tsgat"):
        mod = GAT(
            in_dim=in_dim,
            num_hidden=num_hidden,
            out_dim=out_dim,
            num_layers=num_layers,
            nhead=nhead,
            nhead_out=nhead_out,
            concat_out=concat_out,
            activation=activation,
            feat_drop=dropout,
            attn_drop=attn_drop,
            negative_slope=negative_slope,
            residual=residual,
            norm=norm,
            encoding=(enc_dec == "encoding"),
            **kwargs,
        )
    elif m_type == "mlp":
        mod = nn.Sequential(
            nn.Linear(in_dim, num_hidden * 2),
            nn.PReLU(),
            nn.Dropout(0.2),
            nn.Linear(num_hidden * 2, out_dim)
        )
    elif m_type == "linear":
        mod = nn.Linear(in_dim, out_dim)
    else:
        raise NotImplementedError
    return mod


def _apply_module(module, x, edge_index):
    """Call a GAT module as (x, edge_index); mlp/linear ignore edge_index."""
    if isinstance(module, GAT):
        return module(x, edge_index)
    return module(x)


class PreModel(nn.Module):
    def __init__(
            self,
            in_dim: int,
            num_hidden: int,
            num_layers: int,
            num_dec_layers: int,
            num_remasking: int,
            nhead: int,
            nhead_out: int,
            activation: str,
            feat_drop: float,
            attn_drop: float,
            negative_slope: float,
            residual: bool,
            norm: Optional[str],
            mask_rate: float = 0.3,
            remask_rate: float = 0.5,
            remask_method: str = "random",
            mask_method: str = "random",
            encoder_type: str = "gat",
            decoder_type: str = "gat",
            loss_fn: str = "byol",
            drop_edge_rate: float = 0.0,
            alpha_l: float = 2,
            lam: float = 1.0,
            delayed_ema_epoch: int = 0,
            momentum: float = 0.996,
            replace_rate: float = 0.0,
            zero_init: bool = False,
         ):
        super().__init__()
        self._mask_rate = mask_rate
        self._remask_rate = remask_rate
        self._mask_method = mask_method
        self._alpha_l = alpha_l
        self._delayed_ema_epoch = delayed_ema_epoch

        self.num_remasking = num_remasking
        self._encoder_type = encoder_type
        self._decoder_type = decoder_type
        self._drop_edge_rate = drop_edge_rate
        self._output_hidden_size = num_hidden
        self._momentum = momentum
        self._replace_rate = replace_rate
        self._num_remasking = num_remasking
        self._remask_method = remask_method

        self._token_rate = 1 - self._replace_rate
        self._lam = lam

        assert num_hidden % nhead == 0
        assert num_hidden % nhead_out == 0
        if encoder_type in ("gat",):
            enc_num_hidden = num_hidden // nhead
            enc_nhead = nhead
        else:
            enc_num_hidden = num_hidden
            enc_nhead = 1

        dec_in_dim = num_hidden
        dec_num_hidden = num_hidden // nhead if decoder_type in ("gat",) else num_hidden

        self.encoder = setup_module(
            m_type=encoder_type, enc_dec="encoding", in_dim=in_dim,
            num_hidden=enc_num_hidden, out_dim=enc_num_hidden, num_layers=num_layers,
            nhead=enc_nhead, nhead_out=enc_nhead, concat_out=True, activation=activation,
            dropout=feat_drop, attn_drop=attn_drop, negative_slope=negative_slope,
            residual=residual, norm=norm,
        )

        self.decoder = setup_module(
            m_type=decoder_type, enc_dec="decoding", in_dim=dec_in_dim,
            num_hidden=dec_num_hidden, out_dim=in_dim, nhead_out=nhead_out,
            num_layers=num_dec_layers, nhead=nhead, activation=activation,
            dropout=feat_drop, attn_drop=attn_drop, negative_slope=negative_slope,
            residual=residual, norm=norm, concat_out=True,
        )

        self.enc_mask_token = nn.Parameter(torch.zeros(1, in_dim))
        self.dec_mask_token = nn.Parameter(torch.zeros(1, num_hidden))
        self.encoder_to_decoder = nn.Linear(dec_in_dim, dec_in_dim, bias=False)

        if not zero_init:
            self.reset_parameters_for_token()

        self.criterion = self.setup_loss_fn(loss_fn, alpha_l)

        self.projector = nn.Sequential(
            nn.Linear(num_hidden, 256), nn.PReLU(), nn.Linear(256, num_hidden),
        )
        self.projector_ema = nn.Sequential(
            nn.Linear(num_hidden, 256), nn.PReLU(), nn.Linear(256, num_hidden),
        )
        self.predictor = nn.Sequential(
            nn.PReLU(), nn.Linear(num_hidden, num_hidden)
        )

        self.encoder_ema = setup_module(
            m_type=encoder_type, enc_dec="encoding", in_dim=in_dim,
            num_hidden=enc_num_hidden, out_dim=enc_num_hidden, num_layers=num_layers,
            nhead=enc_nhead, nhead_out=enc_nhead, concat_out=True, activation=activation,
            dropout=feat_drop, attn_drop=attn_drop, negative_slope=negative_slope,
            residual=residual, norm=norm,
        )
        self.encoder_ema.load_state_dict(self.encoder.state_dict())
        self.projector_ema.load_state_dict(self.projector.state_dict())

        for p in self.encoder_ema.parameters():
            p.requires_grad = False
            p.detach_()
        for p in self.projector_ema.parameters():
            p.requires_grad = False
            p.detach_()

        self.print_num_parameters()

    def print_num_parameters(self):
        num_encoder_params = [p.numel() for p in self.encoder.parameters() if p.requires_grad]
        num_decoder_params = [p.numel() for p in self.decoder.parameters() if p.requires_grad]
        num_params = [p.numel() for p in self.parameters() if p.requires_grad]
        print(f"num_encoder_params: {sum(num_encoder_params)}, num_decoder_params: {sum(num_decoder_params)}, num_params_in_total: {sum(num_params)}")

    def reset_parameters_for_token(self):
        nn.init.xavier_normal_(self.enc_mask_token)
        nn.init.xavier_normal_(self.dec_mask_token)
        nn.init.xavier_normal_(self.encoder_to_decoder.weight, gain=1.414)

    @property
    def output_hidden_dim(self):
        return self._output_hidden_size

    def setup_loss_fn(self, loss_fn, alpha_l):
        if loss_fn == "mse":
            print("=== Use mse_loss ===")
            criterion = nn.MSELoss()
        elif loss_fn == "sce":
            print(f"=== Use sce_loss and alpha_l={alpha_l} ===")
            criterion = partial(sce_loss, alpha=alpha_l)
        else:
            raise NotImplementedError
        return criterion

    def forward(self, x, edge_index, targets=None, epoch=0, drop_ei1=None, drop_ei2=None):
        loss = self.mask_attr_prediction(x, edge_index, targets, epoch, drop_ei1, drop_ei2)
        return loss

    def mask_attr_prediction(self, x, edge_index, targets, epoch, drop_ei1=None, drop_ei2=None):
        use_x, (mask_nodes, keep_nodes) = self.encoding_mask_noise(x, self._mask_rate)
        use_ei = drop_ei1 if drop_ei1 is not None else edge_index

        enc_rep = _apply_module(self.encoder, use_x, use_ei)

        with torch.no_grad():
            ema_ei = drop_ei2 if drop_ei2 is not None else edge_index
            latent_target = _apply_module(self.encoder_ema, x, ema_ei)
            if targets is not None:
                latent_target = self.projector_ema(latent_target[targets])
            else:
                latent_target = self.projector_ema(latent_target[keep_nodes])

        if targets is not None:
            latent_pred = self.projector(enc_rep[targets])
            latent_pred = self.predictor(latent_pred)
            loss_latent = sce_loss(latent_pred, latent_target, 1)
        else:
            latent_pred = self.projector(enc_rep[keep_nodes])
            latent_pred = self.predictor(latent_pred)
            loss_latent = sce_loss(latent_pred, latent_target, 1)

        # ---- attribute reconstruction ----
        origin_rep = self.encoder_to_decoder(enc_rep)

        loss_rec_all = 0
        if self._remask_method == "random":
            for i in range(self._num_remasking):
                rep = origin_rep.clone()
                rep, remask_nodes, rekeep_nodes = self.random_remask(rep, self._remask_rate)
                recon = _apply_module(self.decoder, rep, use_ei)
                x_init = x[mask_nodes]
                x_rec = recon[mask_nodes]
                loss_rec_all += self.criterion(x_init, x_rec)
            loss_rec = loss_rec_all
        elif self._remask_method == "fixed":
            rep = self.fixed_remask(origin_rep, mask_nodes)
            x_rec = _apply_module(self.decoder, rep, use_ei)[mask_nodes]
            x_init = x[mask_nodes]
            loss_rec = self.criterion(x_init, x_rec)
        else:
            raise NotImplementedError

        loss = loss_rec + self._lam * loss_latent

        if epoch >= self._delayed_ema_epoch:
            self.ema_update()
        return loss

    def ema_update(self):
        def update(student, teacher):
            with torch.no_grad():
                m = self._momentum
                for param_q, param_k in zip(student.parameters(), teacher.parameters()):
                    param_k.data.mul_(m).add_((1 - m) * param_q.detach().data)
        update(self.encoder, self.encoder_ema)
        update(self.projector, self.projector_ema)

    def embed(self, x, edge_index):
        return _apply_module(self.encoder, x, edge_index)

    def get_encoder(self):
        return self.encoder

    def reset_encoder(self, out_size):
        self.encoder.reset_classifier(out_size)

    @property
    def enc_params(self):
        return self.encoder.parameters()

    @property
    def dec_params(self):
        return chain(*[self.encoder_to_decoder.parameters(), self.decoder.parameters()])

    def output_grad(self):
        grad_dict = {}
        for n, p in self.named_parameters():
            if p.grad is not None:
                grad_dict[n] = p.grad.abs().mean().item()
        return grad_dict

    def encoding_mask_noise(self, x, mask_rate=0.3):
        num_nodes = x.shape[0]
        perm = torch.randperm(num_nodes, device=x.device)
        num_mask_nodes = int(mask_rate * num_nodes)

        mask_nodes = perm[:num_mask_nodes]
        keep_nodes = perm[num_mask_nodes:]

        out_x = x.clone()
        token_nodes = mask_nodes
        out_x[mask_nodes] = 0.0
        out_x[token_nodes] += self.enc_mask_token

        return out_x, (mask_nodes, keep_nodes)

    def random_remask(self, rep, remask_rate=0.5):
        num_nodes = rep.shape[0]
        perm = torch.randperm(num_nodes, device=rep.device)
        num_remask_nodes = int(remask_rate * num_nodes)
        remask_nodes = perm[:num_remask_nodes]
        rekeep_nodes = perm[num_remask_nodes:]

        rep = rep.clone()
        rep[remask_nodes] = 0
        rep[remask_nodes] += self.dec_mask_token
        return rep, remask_nodes, rekeep_nodes

    def fixed_remask(self, rep, masked_nodes):
        rep[masked_nodes] = 0
        return rep


def build_model(args):
    """Mirror of models/__init__.py:build_model, constructing the PyG PreModel."""
    zero_init = args.dataset in ("cora", "pubmed", "citeseer")
    model = PreModel(
        in_dim=args.num_features,
        num_hidden=args.num_hidden,
        num_layers=args.num_layers,
        num_dec_layers=args.num_dec_layers,
        num_remasking=args.num_remasking,
        nhead=args.num_heads,
        nhead_out=args.num_out_heads,
        activation=args.activation,
        feat_drop=args.in_drop,
        attn_drop=args.attn_drop,
        negative_slope=args.negative_slope,
        residual=args.residual,
        encoder_type=args.encoder,
        decoder_type=args.decoder,
        mask_rate=args.mask_rate,
        remask_rate=args.remask_rate,
        mask_method=args.mask_method,
        norm=args.norm,
        loss_fn=args.loss_fn,
        drop_edge_rate=args.drop_edge_rate,
        alpha_l=args.alpha_l,
        lam=args.lam,
        delayed_ema_epoch=args.delayed_ema_epoch,
        replace_rate=args.replace_rate,
        remask_method=args.remask_method,
        momentum=args.momentum,
        zero_init=zero_init,
    )
    return model
