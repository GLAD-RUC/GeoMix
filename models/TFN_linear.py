import torch
from torch import nn
from torch_scatter import scatter_mean

from models.modules.TFN import TFN
from models.utils.mlp import BaseMLP, BaseMLP_2

class TFN_linear(nn.Module):
    def __init__(self, num_layer, node_input_dim, edge_attr_dim, hidden_dim, salt_embed_dim, 
                 num_mlp_layer, activation=nn.SiLU(), device='cpu', if_salt_embed=True):
        super(TFN_linear, self).__init__()
        self.device = device
        self.if_salt_embed = if_salt_embed

        # Molecular Embedding
        self.TFN = TFN(
            num_layer=num_layer,
            node_input_dim=node_input_dim,
            edge_attr_dim=edge_attr_dim,
            hidden_dim=hidden_dim,
            activation=activation,
            require_vel=False,
            device=device
        )
        if if_salt_embed:
            self.TFN_salt = TFN(
                num_layer=num_layer,
                node_input_dim=node_input_dim,
                edge_attr_dim=edge_attr_dim,
                hidden_dim=hidden_dim,
                activation=activation,
                require_vel=False,
                device=device
            )
        else:
            self.embedding_salt = nn.Linear(salt_embed_dim, hidden_dim)
        # Interaction Modeling
        self.MLP_1 = BaseMLP_2(hidden_dim+2, hidden_dim+2, hidden_dim+2, num_layer=num_mlp_layer, 
                               activation=activation, residual=True, last_act=True)
        self.readout_MLP = BaseMLP(hidden_dim+2, hidden_dim, 1, 
                                   activation=nn.Softplus(), residual=False, last_act=True)
        

    def forward(self, batch, salt_batch, n2g_indices, n2b_indices, g2b_indices, T, c, salt_one_hot):
        """
        Args:
            batch: a PyG batch with several rows of data, each row contains more than one solvents. 
                Tensor sample_indices is a attribute of batch, show which row the subgraph from
            salt_batch: a PyG batch like batch above, but contains one or more salts
            T: temperature
            c: concentration
            salt_one_hot: salt one-hot embeddings
        """
        # Molecular & Ion Embedding
        h_atom_solv, _ = self.TFN(batch.x, batch.pos, batch.edge_index, batch.edge_attr) # [n_atom_solv, d]

        if self.if_salt_embed:
            h_atom_salt, _ = self.TFN_salt(salt_batch.x, salt_batch.pos, salt_batch.edge_index, salt_batch.edge_attr) # [n_atom_salt, d]
        else:
            h_atom_salt = self.embedding_salt(salt_one_hot) # [n_atom_salt, d]
        # Interaction Modeling 
        h_atom = torch.cat([h_atom_solv, h_atom_salt], 0) # [n_atom, d]
        # h_sample_solv = scatter_mean(h_atom_solv, batch.n2b_indices, dim=0) # [batch_size, hidden_dim]
        # h_sample_salt = scatter_mean(h_atom_salt, salt_batch.n2b_indices, dim=0) if self.if_salt_embed else salt_one_hot
        h_sample = scatter_mean(h_atom, n2b_indices, dim=0) # [batch_size, hidden_dim]
        feature_all = torch.cat((h_sample, T.unsqueeze(-1), c.unsqueeze(-1)), -1)

        feature_all = self.MLP_1(feature_all)
        res = self.readout_MLP(feature_all).squeeze(1)
        return res