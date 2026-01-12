# Code from https://github.com/Henrium/MolSets
# These are some adaptative changes for GeoMix framework, mainly about the data format.

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.conv import GraphConv, GCNConv, GATConv, SAGEConv
from torch_geometric.nn.norm import LayerNorm
from torch_geometric.nn.pool import global_mean_pool
from torch_scatter import scatter_add

from models.utils.mlp import BaseMLP, BaseMLP_2

class GraphEmbedding(nn.Module):
    def __init__(self, node_input_dim, hidden_dim, emb_dim, conv, n_conv_layers, after_readout, activation, input_type=None):
        super(GraphEmbedding, self).__init__()
        if conv == 'SAGEConv':
            ConvLayer = SAGEConv
        elif conv == 'GCNConv':
            ConvLayer = GCNConv
        elif conv == 'GATConv':
            ConvLayer = GATConv
        elif conv == 'GraphConv':
            ConvLayer = GraphConv
        else:
            raise NotImplementedError
        self.act = activation
        self.after_readout = after_readout
        self.convs = nn.ModuleList()
        self.convs.append(ConvLayer(node_input_dim, hidden_dim))
        for _ in range(n_conv_layers-1):
            self.convs.append(ConvLayer(hidden_dim, hidden_dim))
        self.norm = LayerNorm(hidden_dim)
        self.fc = nn.Linear(hidden_dim, emb_dim) if input_type == 'nomw' else nn.Linear(hidden_dim+1, emb_dim)
        self.tanh = nn.Tanh()
        
    def forward(self, graph, logmw=None):
        x, edge_index, edge_attr = graph.x, graph.edge_index, graph.edge_attr.unsqueeze(1)
        # print(x.shape)
        for conv in self.convs:
            try:
                x = conv(x=x, edge_index=edge_index, edge_weight=edge_attr)
            except TypeError:
                x = conv(x=x, edge_index=edge_index)
            x = self.norm(x)
            x = self.act(x)
        x = global_mean_pool(x, graph.batch)
        if logmw is not None:
            x = torch.cat((x, logmw), dim=1)
        if self.after_readout == 'tanh':
            x = self.tanh(self.fc(x))
        elif self.after_readout == 'norm':
            x = F.normalize(self.fc(x), dim=1)
        else:
            raise NotImplementedError
        return x

class MolSets(nn.Module):
    def __init__(self, node_input_dim, hidden_dim, emb_dim, att_dim, output_dim, conv, n_conv_layers,
                 after_readout='tanh', activation='relu', device='cpu'):
        super(MolSets, self).__init__()
        self.device = device
        if activation == 'relu':
            self.act = nn.ReLU()
        elif activation == 'silu':
            self.act = nn.SiLU()
        elif activation == 'gelu':
            self.act = nn.GELU()
        elif activation == 'lrelu':
            self.act = nn.LeakyReLU()
        else:
            raise NotImplementedError

        self.phi = GraphEmbedding(node_input_dim, hidden_dim, emb_dim, conv, n_conv_layers, after_readout, self.act)
        self.phi_salt = GraphEmbedding(node_input_dim-1, hidden_dim, emb_dim, conv, n_conv_layers, after_readout, self.act, 'nomw')
        self.att_q_net = nn.Linear(emb_dim, att_dim)
        self.att_k_net = nn.Linear(emb_dim, att_dim)
        self.att_v_net = nn.Linear(emb_dim, emb_dim)
        self.rho = nn.Sequential(
            nn.Linear(2 * emb_dim + 1, hidden_dim),
            self.act,
            nn.Linear(hidden_dim, hidden_dim),
            self.act,
            nn.Linear(hidden_dim, hidden_dim-1)
        )
        self.MLP_2 = BaseMLP_2(hidden_dim, hidden_dim, hidden_dim, activation=self.act, residual=True, last_act=True)
        self.readout_MLP = BaseMLP(hidden_dim, hidden_dim, 1, activation=nn.SiLU(), residual=False, last_act=True)

    def forward(self, batch, salt_batch, ratios, T, c):
        """
        Args:
            batch: a PyG batch containing graph data (node features, edge indices, etc.).
            env: environmental information (e.g., mixture-specific data such as molecular weight, fractions, etc.).
        """

        mw = ratios
        log_mw = torch.log10(mw).unsqueeze(1)

        embeddings = self.phi(batch, log_mw)  # n_graphs * emb_dim

        salt_batch.x = salt_batch.x[:, :-1]
        salt_embedding = self.phi_salt(salt_batch) # batch_size * emb_dim

        # Permutation-invariant aggregation using attention mechanism
        att_queries = self.att_q_net(embeddings)  # n_graphs * att_dim
        att_values = self.att_v_net(embeddings)  # n_graphs * emb_dim
        att_keys = self.att_k_net(embeddings)  # n_graphs * att_dim
        att_scores = torch.matmul(att_queries, att_keys.transpose(0, 1)) / (att_keys.size(1) ** 0.5)  # n_graphs * n_graphs
        att_outputs = torch.matmul(torch.softmax(att_scores, dim=0), att_values)  # n_graphs * emb_dim

        weighted_outputs = mw.unsqueeze(-1) * att_outputs  # n_graphs * emb_dim
        x = scatter_add(weighted_outputs, batch.g2b_indices, dim=0) # batch_size * emb_dim
        # x = torch.matmul(mw, att_outputs).squeeze()

        # Representation of a mixture
        x = torch.cat((x, salt_embedding, c.unsqueeze(-1)), dim=1) # batch_size * (2 * emb_dim + 1)
        mixture_embedding = self.rho(x) # out_dim

        # Additional processing to match the EGNN_linear interface
        feature_all = torch.cat((mixture_embedding, (1/T).unsqueeze(-1)), -1) # out_dim + 1
        # feature_all = self.MLP_1(feature_all)
        feature_all = self.MLP_2(feature_all)
        res = self.readout_MLP(feature_all).squeeze(1)
        return res
