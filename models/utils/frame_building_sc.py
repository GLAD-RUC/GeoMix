import torch
import numpy as np
import itertools

# Generate Local Frame
def build_paf_frame(x, indices):
    """
    Args:
        x: [n_atom, 3] 原子坐标张量
        indices: [n_atom] 分子索引（每个元素表示原子所属的分子）
    Returns:
        basis: [n_graph, 3, 3] 分子局部基矩阵
    """
    n_atom, _ = x.shape
    device = x.device
    n_graph = indices.max().item() + 1

    # 展平数据并创建分组索引
    x_flat = x.reshape(-1, 3)  # [n_atom, 3]
    mol_idx = indices.view(-1, 1).reshape(-1)  # 分子索引扩展到每个通道
    # chan_idx = torch.arange(c, device=device).repeat(n_atom)  # 通道索引
    group_ids = mol_idx # 全局组ID

    # 计算组统计量
    total_groups = n_graph
    counts = torch.zeros(total_groups, device=device).scatter_add_(
        0, group_ids, torch.ones_like(group_ids, dtype=torch.float32))
    counts = counts.clamp_min(1.0)

    # 计算组均值
    sum_coords = torch.zeros(total_groups, 3, device=device).scatter_add_(
        0, group_ids.unsqueeze(1).expand(-1, 3), x_flat)
    means = sum_coords / counts.unsqueeze(1)

    # 去中心化
    x_centered = x_flat - means[group_ids]

    cov = torch.zeros(total_groups, 3, 3, device=device)
    for j in range(3):
        for k in range(3):
            prod = x_centered[:, j] * x_centered[:, k]
            cov[:, j, k].scatter_add_(0, group_ids, prod)
    cov = cov / counts.view(-1, 1, 1)

    # 特征分解
    eigvals, eigvecs = torch.linalg.eigh(cov)
    sorted_idx = torch.argsort(eigvals, dim=1, descending=True)
    eigvecs = eigvecs.gather(2, sorted_idx.unsqueeze(1).expand(-1, 3, -1))

    # # 调整方向一致性
    # # 右手坐标系约束
    # det = torch.linalg.det(eigvecs)
    # eigvecs[det < 0, :, 2] *= -1

    # # 符号消歧
    # proj = torch.einsum('nd,ndk->nk', x_centered, eigvecs[group_ids])
    # proj_sums = torch.zeros(total_groups, 3, device=device).scatter_add_(
    #     0, group_ids.unsqueeze(1).expand(-1, 3), proj)
    # for k in range(3):
    #     eigvecs[proj_sums[:, k] < 0, :, k] *= -1

    # return eigvecs.view(n_graph, c, 3, 3)

    L_bast, _ = get_optimal_bases(x_centered, group_ids, eigvecs) # [n_graph, 3, 3]
    return L_bast

def get_optimal_bases(pos, indices, v):
    """
    pos: [n_atom, 3] float tensor
    indices: [n_atom] long tensor
    v: [n_graph, 3, 3] float tensor
    """
    n_atom, n_graph = pos.shape[0], v.shape[0]
    device = pos.device

    # 1. 构造所有 8 个 ± 方向组合：shape = [8, 3]
    signs = torch.tensor(list(itertools.product([1, -1], repeat=3)), device=device)  # [8, 3]

    # 2. 生成 8 个基底方向组合，shape = [n_graph, 8, 3, 3]
    v_expand = v.unsqueeze(1).repeat(1, 8, 1, 1)       # [n_graph, 8, 3, 3]
    sign_expand = signs.view(1, 8, 3, 1).expand(n_graph, -1, -1, 3)  # [n_graph, 8, 3, 3]
    bases = v_expand * sign_expand                    # [n_graph, 8, 3, 3]

    # 3. 为每个 k 的 8 个基底算逆矩阵（共 k×8 个）
    bases_inv = torch.inverse(bases)  # [n_graph, 8, 3, 3]

    # 4. 为每个点取出对应的 8 个逆基底： [n_atom, 8, 3, 3]
    bases_inv_per_point = bases_inv[indices]  # [n_atom, 8, 3, 3]

    # 5. 计算所有点在所有 8 个坐标系下的 frac: [n_atom, 8, 3]
    pos_expand = pos.unsqueeze(1).unsqueeze(-2)       # [n_atom, 1, 1, 3]
    frac_all = torch.matmul(pos_expand, bases_inv_per_point).squeeze(-2)  # [n_atom, 8, 3]

    # 6. 对每个点计算坐标和并最小化： [n_atom, 8]
    frac_sums = frac_all.sum(dim=-1)  # [n_atom, 8]
    frac_sums_min, best_idx = frac_sums.min(dim=-1)  # best_idx: [n_atom]

    # 7. 每个点的 best frac: [n_atom, 3]
    frac_best = frac_all[torch.arange(n_atom), best_idx]  # [n_atom, 3]

    # 8. 每个晶胞的最佳基底编号
    best_idx_per_cell = torch.zeros(n_graph, dtype=torch.long, device=device)
    for i in range(n_graph):
        mask = (indices == i)
        if mask.any():
            selected_idx = best_idx[mask]
            # 对该晶胞所有点的最优方向进行投票，取频率最高的
            vals, counts = selected_idx.unique(return_counts=True)
            best_idx_per_cell[i] = vals[counts.argmax()]

    # 9. 每个晶胞最终的最优基底：[n_graph, 3, 3]
    L_best = bases[torch.arange(n_graph), best_idx_per_cell]  # [n_graph, 3, 3]

    return L_best, frac_best
