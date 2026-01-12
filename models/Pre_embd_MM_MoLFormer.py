import numpy as np
import torch
from torch import nn
from torch_scatter import scatter_mean

from models.utils.mlp import BaseMLP, BaseMLP_2
from models.utils.scatter import scatter_batch

class MM_MoLFormer(nn.Module):
    def __init__(self, mlp_hidden_dim, num_mlp_layer, 
                 embd_dim=768, seq_len=8, 
                 activation=nn.SiLU(), device='cpu', if_salt_embed=True):
        super(MM_MoLFormer, self).__init__()
        self.device = device
        self.if_salt_embed = if_salt_embed
        self.embd_dim = embd_dim
        self.seq_len = seq_len

        data = np.load("./data/MoLF_all_embd.npz", allow_pickle=True)
        embd_list = list(torch.unbind(torch.from_numpy(data['embd_list']), dim=0))
        self.molf_embd = dict(zip(data['name_list'], embd_list))

        # Interaction Modeling
        self.MLP_1 = BaseMLP_2((seq_len+1)*(embd_dim+1)+1, mlp_hidden_dim, 1, 
                               num_layer=num_mlp_layer, activation=activation, residual=False, last_act=True)

    def forward(self, batch, salt_batch, ratios, T, c, salt_one_hot):
        """
        Args:
            batch: a PyG batch with several rows of data, each row contains more than one solvents. 
                Tensor sample_indices is a attribute of batch, show which row the subgraph from
            salt_batch: a PyG batch like batch above, but contains one or more salts
            ratio: a torch Tensor contains the solvents respective ratio
            T: temperature
            c: concentration
            salt_one_hot: salt one-hot embeddings
        """
        batch_size = int(batch.g2b_indices[-1])+1

        solvent_embd_pred = []
        for i in batch.name:
            solvent_embd_pred.append(self.molf_embd[i])
        solvent_embd_pred = torch.stack(solvent_embd_pred, dim=0).to(self.device) # [n_graphs, embd_dim]

        solvent_data_embeddings = scatter_batch(solvent_embd_pred, batch.g2b_indices, batch_size, seq_len=self.seq_len) # [batch_size, seq_len, embd_dim]
        ratios_data_embeddings = scatter_batch(ratios.unsqueeze(1), batch.g2b_indices, batch_size, seq_len=self.seq_len) # [batch_size, seq_len, 1]

        solvent_all_embd = torch.cat([solvent_data_embeddings, ratios_data_embeddings], dim=2) # [batch_size, seq_len, embd_dim+1]

        salt_embd_pred = []
        for i in salt_batch.name:
            salt_embd_pred.append(self.molf_embd[i])
        salt_embd_pred = torch.stack(salt_embd_pred, dim=0).unsqueeze(1).to(self.device) # [batch_size, 1, embd_dim]
        # print(salt_embd_pred.shape)

        salt_all_embd = torch.cat([salt_embd_pred, c.unsqueeze(1).unsqueeze(1)], dim=2) # [batch_size, 1, embd_dim+1]


        all_smiles_embd = torch.cat([solvent_all_embd, salt_all_embd], dim=1).view(batch_size, (self.seq_len+1)*(self.embd_dim+1))  # [batch_size, (seq_len+1)*(embd_dim+1)]
        all_embd = torch.cat([all_smiles_embd, T.unsqueeze(1)], dim=1) # [batch_size, (seq_len+1)*(embd_dim+1)+1]

        res = self.MLP_1(all_embd).squeeze(1)

        return res