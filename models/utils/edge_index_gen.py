import torch
from torch_scatter import scatter

def get_g2b_indices(n2g, n2b):
    n_graph = n2g.max().item() + 1
    g2b = scatter(n2b, n2g, dim=0, dim_size=n_graph, reduce='mean').to(torch.long)
    return g2b

def get_intergraph_edge_index(n2g, n2b):
    same_batch = n2b.unsqueeze(0) == n2b.unsqueeze(1) # [n_atom, n_atom]
    diff_graph = n2g.unsqueeze(0) != n2g.unsqueeze(1) # [n_atom, n_atom]

    mask = same_batch & diff_graph
    mask = torch.triu(mask, diagonal=1)
    row, col = mask.nonzero(as_tuple=True)

    edge_index = torch.cat([
        torch.stack([row, col], dim=0),
        torch.stack([col, row], dim=0),
    ], dim=1)  # shape [2, 2*M]
    return edge_index

# Construct Complete Graph in each sample (contains self loop)
def get_cpl_graph_edge_index(g2b):
    device = g2b.device
    batch_ids = torch.unique(g2b)
    edge_list = []
    
    for b in batch_ids:
        # 找到样本 b 内的所有节点编号
        mask = (g2b == b)
        nodes = mask.nonzero(as_tuple=True)[0]  # [nb], nb = 该样本节点数
        nb = nodes.shape[0]
        if nb < 2:
            continue  # 少于 2 个节点时无法构成边
        
        # 生成完全图的边 (i->j)：
        # rows: 每个源节点重复 nb 次
        # cols: 每个目标节点在所有源节点下都遍历一次
        rows = nodes.repeat_interleave(nb)       # [nb * nb]
        cols = nodes.repeat(nb)                  # [nb * nb]

        # 去掉自环 i == j
        self_loop_mask = rows != cols
        rows = rows[self_loop_mask]
        cols = cols[self_loop_mask]
        
        edge_list.append(torch.stack([rows, cols], dim=0))  # [2, nb*(nb-1)]
    
    if edge_list:
        edge_index = torch.cat(edge_list, dim=1)  # [2, sum_b nb_b*(nb_b-1)]
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
    
    return edge_index