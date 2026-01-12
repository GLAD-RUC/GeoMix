from torch import nn
import torch
import numpy as np

from models.utils.mlp import BaseMLP_2

list_solvents = [
    # solvents
    'EC', 'PC', 'DMC', 'EMC', 'DEC', 'DME', 'DMSO', 'AN', 'MOEMC', 'TFP', 'EA', 'MA', 'FEC',
    'DOL','2-MeTHF', 'DMM', 'Freon 11', 'Methylene chloride', 'THF', 'Toluene', 'Sulfolane',
    '2-Glyme', '3-Glyme', '4-Glyme', '3-Me-2-Oxazolidinone', '3-MeSulfolane', 'Ethyldiglyme',
    'DMF', 'Ethylbenzene', 'Ethylmonoglyme', 'Benzene', 'g-Butyrolactone', 'Cumene', 
    'Propylsulfone', 'Pseudocumeme', 'TEOS', 'm-Xylene', 'o-Xylene'
]

solv_name_to_idx = {solv: idx for idx, solv in enumerate(list_solvents)}

class BaseLineMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_mlp_layer, 
                 activation=nn.SiLU(), device='cpu'):
        super(BaseLineMLP, self).__init__()
        self.device = device
        
        self.mlps = BaseMLP_2(input_dim, hidden_dim, 1, num_mlp_layer, activation=activation, residual=False, last_act=True)


    def forward(self, batch, ratios, T, c, salt_one_hot):
        batch_size = int(batch.g2b_indices[-1])+1

        solvent_name_idx = torch.tensor([solv_name_to_idx[solv] for solv in batch.name], device=self.device)

        solvent_one_hot = torch.zeros(batch_size, len(list_solvents), device=self.device)
        solvent_one_hot[batch.g2b_indices, solvent_name_idx] = ratios[batch.g2b_indices] # [batch_size, C]

        feature = torch.cat([solvent_one_hot, T.unsqueeze(1), c.unsqueeze(1), salt_one_hot], dim=1) # [batch_size, solv_num+1+1+salt_num]
        res = self.mlps(feature).squeeze(-1)

        return res

