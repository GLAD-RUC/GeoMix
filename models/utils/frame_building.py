import torch
import time

# Generate Local Frame
def build_paf_frame(x, indices):
    """
    Args:
        x: [n_atom, c, 3] 原子坐标张量
        indices: [n_atom] 分子索引（每个元素表示原子所属的分子）
    Returns:
        basis: [n_graph, c, 3, 3] 分子局部基矩阵
    """
    n_atom, c, _ = x.shape
    device = x.device
    n_graph = indices.max().item() + 1

    # 展平数据并创建分组索引
    x_flat = x.reshape(-1, 3)  # [n_atom*c, 3]
    mol_idx = indices.view(-1, 1).expand(-1, c).reshape(-1)  # 分子索引扩展到每个通道
    chan_idx = torch.arange(c, device=device).repeat(n_atom)  # 通道索引
    group_ids = mol_idx * c + chan_idx  # 全局组ID

    # 计算组统计量
    total_groups = n_graph * c
    counts = torch.zeros(total_groups, device=device).scatter_add_(
        0, group_ids, torch.ones_like(group_ids, dtype=torch.float32))
    counts = counts.clamp_min(1.0)

    # 计算组均值
    sum_coords = torch.zeros(total_groups, 3, device=device).scatter_add_(
        0, group_ids.unsqueeze(1).expand(-1, 3), x_flat)
    means = sum_coords / counts.unsqueeze(1)

    # 去中心化
    x_centered = x_flat - means[group_ids]

    # 计算协方差矩阵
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

    # 调整方向一致性
    # 右手坐标系约束
    det = torch.linalg.det(eigvecs)
    eigvecs[det < 0, :, 2] *= -1

    # 符号消歧
    proj = torch.einsum('nd,ndk->nk', x_centered, eigvecs[group_ids])
    proj_sums = torch.zeros(total_groups, 3, device=device).scatter_add_(
        0, group_ids.unsqueeze(1).expand(-1, 3), proj)
    for k in range(3):
        eigvecs[proj_sums[:, k] < 0, :, k] *= -1

    return eigvecs.view(n_graph, c, 3, 3)