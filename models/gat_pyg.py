"""PyG re-implementation of the GraphMAE2 GAT encoder/decoder.

Faithful 1:1 port of models/gat.py (DGL) onto torch_geometric, using
edge_index instead of a DGL graph object. The DGL message-passing primitives
map exactly:

    dgl.fn.u_add_v('el','er')      ->  el[src] + er[dst]
    dgl.ops.edge_softmax(g, e)     ->  pyg.utils.softmax(e, index=dst)
    update_all(u_mul_e, fn.sum)    ->  scatter(ft[src]*a, dst, reduce='sum')

The attention decomposition a^T[Wh_i || Wh_j] = a_l·Wh_i + a_r·Wh_j is identical
to DGL's, so this reproduces the same computation (not an approximation).

Edge convention: edge_index = [src; dst]; a message flows src -> dst and is
aggregated at dst, matching DGL's "in-edge" aggregation and edge_softmax.
"""
import torch
import torch.nn as nn
from torch_geometric.utils import softmax, scatter

from utils import create_activation, create_norm


class GAT(nn.Module):
    def __init__(self,
                 in_dim,
                 num_hidden,
                 out_dim,
                 num_layers,
                 nhead,
                 nhead_out,
                 activation,
                 feat_drop,
                 attn_drop,
                 negative_slope,
                 residual,
                 norm,
                 concat_out=False,
                 encoding=False,
                 ):
        super().__init__()
        self.out_dim = out_dim
        self.num_heads = nhead
        self.num_heads_out = nhead_out
        self.num_hidden = num_hidden
        self.num_layers = num_layers
        self.gat_layers = nn.ModuleList()
        self.activation = activation
        self.concat_out = concat_out

        last_activation = create_activation(activation) if encoding else None
        last_residual = (encoding and residual)
        last_norm = norm if encoding else None

        hidden_in = in_dim
        hidden_out = out_dim

        if num_layers == 1:
            self.gat_layers.append(GATConv(
                hidden_in, hidden_out, nhead_out,
                feat_drop, attn_drop, negative_slope, last_residual, norm=last_norm, concat_out=concat_out))
        else:
            # input projection (no residual)
            self.gat_layers.append(GATConv(
                hidden_in, num_hidden, nhead,
                feat_drop, attn_drop, negative_slope, residual, create_activation(activation), norm=norm, concat_out=concat_out))
            # hidden layers
            for l in range(1, num_layers - 1):
                # due to multi-head, the in_dim = num_hidden * num_heads
                self.gat_layers.append(GATConv(
                    num_hidden * nhead, num_hidden, nhead,
                    feat_drop, attn_drop, negative_slope, residual, create_activation(activation), norm=norm, concat_out=concat_out))
            # output projection
            self.gat_layers.append(GATConv(
                num_hidden * nhead, hidden_out, nhead_out,
                feat_drop, attn_drop, negative_slope, last_residual, activation=last_activation, norm=last_norm, concat_out=concat_out))
        self.head = nn.Identity()

    def forward(self, x, edge_index, return_hidden=False):
        h = x
        hidden_list = []
        for l in range(self.num_layers):
            h = self.gat_layers[l](h, edge_index)
            hidden_list.append(h)
        if self.head is not None:
            h = self.head(h)
        if return_hidden:
            return h, hidden_list
        return h

    def inference(self, x, edge_index, batch_size, device, emb=False):
        """Full-neighbor inference over the whole graph, layer by layer.

        DGL's version batches over output nodes only to bound memory; the result
        is the exact full-neighbor forward. For graphs that fit in memory
        (e.g. ogbn-arxiv: 169K nodes / 2.3M edges) we run the whole graph at
        once, which is numerically that same full-neighbor result. `batch_size`
        is kept for signature compatibility. (For products/papers100M scale,
        swap this for a PyG NeighborLoader layerwise loop.)"""
        edge_index = edge_index.to(device)
        h = x.to(device)
        for l, layer in enumerate(self.gat_layers):
            h = layer(h, edge_index)
            if l == len(self.gat_layers) - 1 and not emb:
                h = self.head(h)
        return h.cpu()

    def reset_classifier(self, num_classes):
        self.num_classes = num_classes
        self.is_pretraining = False
        self.head = nn.Linear(self.num_heads * self.out_dim, num_classes)


class GATConv(nn.Module):
    """Single GAT layer, edge_index based. Mirrors models/gat.py:GATConv."""
    def __init__(self,
                 in_feats,
                 out_feats,
                 num_heads,
                 feat_drop=0.,
                 attn_drop=0.,
                 negative_slope=0.2,
                 residual=False,
                 activation=None,
                 bias=True,
                 norm=None,
                 concat_out=True):
        super().__init__()
        self._num_heads = num_heads
        self._in_feats = in_feats
        self._out_feats = out_feats
        self._concat_out = concat_out

        self.fc = nn.Linear(in_feats, out_feats * num_heads, bias=False)
        self.attn_l = nn.Parameter(torch.FloatTensor(size=(1, num_heads, out_feats)))
        self.attn_r = nn.Parameter(torch.FloatTensor(size=(1, num_heads, out_feats)))
        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(size=(num_heads * out_feats,)))
        else:
            self.register_buffer('bias', None)

        # NOTE: faithfully reproduces the DGL repo's residual quirk -- when
        # residual=True but in_feats == out_feats*num_heads, res_fc is None and
        # NO residual is added (matches models/gat.py lines 170-177).
        if residual:
            if in_feats != out_feats * num_heads:
                self.res_fc = nn.Linear(in_feats, num_heads * out_feats, bias=False)
            else:
                self.res_fc = None
        else:
            self.register_buffer('res_fc', None)

        self.reset_parameters()
        self.activation = activation

        self.norm = norm
        if norm is not None:
            self.norm = create_norm(norm)(num_heads * out_feats)

    def reset_parameters(self):
        gain = nn.init.calculate_gain('relu')
        nn.init.xavier_normal_(self.fc.weight, gain=gain)
        nn.init.xavier_normal_(self.attn_l, gain=gain)
        nn.init.xavier_normal_(self.attn_r, gain=gain)
        if self.bias is not None:
            nn.init.constant_(self.bias, 0)
        if isinstance(self.res_fc, nn.Linear):
            nn.init.xavier_normal_(self.res_fc.weight, gain=gain)

    def forward(self, feat, edge_index, get_attention=False):
        num_nodes = feat.shape[0]
        h_src = h_dst = self.feat_drop(feat)
        feat_src = feat_dst = self.fc(h_src).view(num_nodes, self._num_heads, self._out_feats)

        # el = a_l·Wh_i , er = a_r·Wh_j  (per node, per head)
        el = (feat_src * self.attn_l).sum(dim=-1)   # (N, H)
        er = (feat_dst * self.attn_r).sum(dim=-1)   # (N, H)

        src, dst = edge_index[0], edge_index[1]
        # e_uv = LeakyReLU(el[u] + er[v])  == DGL fn.u_add_v('el','er')
        e = self.leaky_relu(el[src] + er[dst])      # (E, H)
        # softmax over in-edges of each dst node, per head == dgl edge_softmax
        a = softmax(e, dst, num_nodes=num_nodes)    # (E, H)
        a = self.attn_drop(a)

        # message: ft[u] * a_uv ; aggregate sum into dst == update_all(u_mul_e, sum)
        m = feat_src[src] * a.unsqueeze(-1)         # (E, H, F)
        rst = scatter(m, dst, dim=0, dim_size=num_nodes, reduce='sum')  # (N, H, F)

        if self.bias is not None:
            rst = rst + self.bias.view(1, self._num_heads, self._out_feats)

        if self.res_fc is not None:
            resval = self.res_fc(h_dst).view(num_nodes, -1, self._out_feats)
            rst = rst + resval

        if self._concat_out:
            rst = rst.flatten(1)
        else:
            rst = torch.mean(rst, dim=1)

        if self.norm is not None:
            rst = self.norm(rst)

        if self.activation:
            rst = self.activation(rst)

        if get_attention:
            return rst, a
        return rst
