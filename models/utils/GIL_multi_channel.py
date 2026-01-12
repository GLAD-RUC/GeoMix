import torch
from torch import nn
from torch_scatter import scatter

from models.utils.mlp import BaseMLP
from models.utils.GaussianSmearing import GaussianSmearing
from models.utils.roat import rot_6D_to_mat

# Graph Interaction Layer
class GIL(nn.Module):
    def __init__(self, hidden_dim, num_channels=8, activation=nn.SiLU(), device='cpu'):
        super(GIL, self).__init__()
        self.d = hidden_dim
        self.c = num_channels
        self.device = device

        # MLPs
        self._msg_mlp1 = BaseMLP(2*self.d+4, self.d, self.d, last_act=True)
        self._msg_mlp2 = BaseMLP(2*self.d+5*self.c, self.d, self.d, last_act=True)
        self._x_mlp = BaseMLP(self.d, self.d, self.c)
        self._v_mlp = BaseMLP(self.d, self.d, self.c)
        self._h_mlp = BaseMLP(2*self.d, self.d, self.d, last_act=True)
        self._9d_rot = BaseMLP(self.d, self.d, 9, last_act=True)
        self._t_mlp = BaseMLP(self.d, self.d, 3, last_act=True)

        # GaussianSmearing
        # self._t_GS = GaussianSmearing(0.0, 6.0, 64)

        self.to(device)

    def _msg(self, h, x, v, F, edge_index):
        row, col = edge_index     # [2, m]
        h_i, h_j = h[row], h[col] # [m, d]
        x_i, x_j = x[row], x[col] # [m, c, 3]
        v_i, v_j = v[row], v[col] # [m, c, 3]
        F_i, F_j = F[row], F[col] # [m, c, 3, 3]

        x_i_norm = torch.norm(x_i, p=2, dim=-1, keepdim=False)
        x_i_norm2 = torch.norm(x_i, p=2, dim=-1, keepdim=True)
        x_j_norm = torch.norm(x_j, p=2, dim=-1, keepdim=False)
        x_j_norm2 = torch.norm(x_j, p=2, dim=-1, keepdim=True)
        v_i_norm = torch.norm(v_i, p=2, dim=-1, keepdim=False)
        v_i_norm2 = torch.norm(v_i, p=2, dim=-1, keepdim=True)
        v_j_norm = torch.norm(v_j, p=2, dim=-1, keepdim=False)
        v_j_norm2 = torch.norm(v_j, p=2, dim=-1, keepdim=True)

        # msg = self._msg_mlp(msg_input) # [m, d]
        msg_mc_input = torch.cat([h_i.unsqueeze(1).repeat(1, self.c, 1), h_j.unsqueeze(1).repeat(1, self.c, 1), 
                                  x_i_norm2, x_j_norm2, v_i_norm2, v_j_norm2], dim=-1) # [m, c, 2d+4]
        msg_mc = self._msg_mlp1(msg_mc_input) # [m, c, d]

        rot_9d = self._9d_rot(msg_mc) # [m, c, 9]
        rotmat = rot_9d.view(rot_9d.shape[0], self.c, 3, 3) # [m, c, 3, 3]
        t = self._t_mlp(msg_mc) # [m, c, 3]
        t_norm = torch.norm(t, p=2, dim=-1, keepdim=False) # [m, c]
        # t_GS = self._t_GS(t_norm).view(t_norm.shape[0], -1) # [m, 64*c]

        msg_input = torch.cat([h_i, h_j, x_i_norm, x_j_norm, v_i_norm, v_j_norm, t_norm], dim=-1) # [m, 2d+4c+c]
        # msg = self._msg_mlp2(torch.cat([msg_input, t_GS], dim=-1)) # [m, 2d+4c+64c] -> [m, d]
        msg = self._msg_mlp2(msg_input) # [m, 2d+4c+c] -> [m, d]

        msg_v = self._x_mlp(msg).unsqueeze(-1) * x_j + self._v_mlp(msg).unsqueeze(-1) * v_j # [m, c, 3, 1]
        msg_v = (rotmat @ F_j @ msg_v.unsqueeze(-1)) + t.unsqueeze(-1) # [m, c, 3, 1]
        msg_v = (F_i.transpose(-1, -2) @ msg_v).squeeze(-1) # [m, c, 3]
        return msg, msg_v

    def _agg(self, msg, msg_v, edge_index, n):
        row, col = edge_index
        agg_h = scatter(src=msg, index=row, dim=0, dim_size=n, reduce='mean')
        agg_v = scatter(src=msg_v, index=row, dim=0, dim_size=n, reduce='mean')

        return agg_h, agg_v

    def _upd(self, h, v, agg_h, agg_v):
        v = v + agg_v
        h = torch.cat([h, agg_h], dim=-1)
        h = self._h_mlp(h)
        return h, v

    def forward(self, h, x, v, edge_index, F):
        """
        Args:
            h: [n_graph, d] molecular invariant features
            x: [n_graph, c, 3] molecular coordinates
            v: [n_graph, c, 3] molecular vector features
            edge_index
            F: [n_graph, c, 3, 3] molecular local frame
        """

        msg, msg_v = self._msg(h, x, v, F, edge_index)
        agg_h, agg_v = self._agg(msg, msg_v, edge_index, len(x))
        h, v = self._upd(h, v, agg_h, agg_v)
        return h, x
