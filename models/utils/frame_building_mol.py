import torch

def build_inertia_frame(x, indices, atomic_masses=None):
    """
    使用分子惯性张量构建局部坐标系
    Args:
        x: [n_atom, c, 3] 原子坐标张量
        indices: [n_atom] 分子索引
        atomic_masses: [n_atom] 原子质量（可选），默认为 1
    Returns:
        basis: [n_graph, c, 3, 3] 惯性张量构建的局部基
    """
    n_atom, c, _ = x.shape
    device = x.device
    n_graph = indices.max().item() + 1

    x_flat = x.reshape(-1, 3)                         # [n_atom*c, 3]
    mol_idx = indices.view(-1, 1).expand(-1, c).reshape(-1)  # [n_atom * c]
    chan_idx = torch.arange(c, device=device).repeat(n_atom) # [n_atom * c]
    group_ids = mol_idx * c + chan_idx                      # 每个 group 的索引

    total_groups = n_graph * c
    masses = torch.ones_like(group_ids, dtype=torch.float32) if atomic_masses is None \
        else atomic_masses.view(-1, 1).expand(-1, c).reshape(-1)

    # 均值中心化
    mass_sums = torch.zeros(total_groups, device=device).scatter_add_(
        0, group_ids, masses)
    sum_coords = torch.zeros(total_groups, 3, device=device).scatter_add_(
        0, group_ids.unsqueeze(1).expand(-1, 3), x_flat * masses.unsqueeze(1))
    means = sum_coords / mass_sums.unsqueeze(1)
    x_centered = x_flat - means[group_ids]

    # 计算惯性张量
    inertia = torch.zeros(total_groups, 3, 3, device=device)
    for i in range(3):
        for j in range(3):
            if i == j:
                term = torch.sum(x_centered**2, dim=1) - x_centered[:, i]**2
            else:
                term = -x_centered[:, i] * x_centered[:, j]
            inertia[:, i, j].scatter_add_(0, group_ids, term * masses)

    # 对称化（数值稳定）
    inertia = 0.5 * (inertia + inertia.transpose(1, 2))

    # 本征分解（注意：inertia 最小值对应最大主轴）
    eigvals, eigvecs = torch.linalg.eigh(inertia)
    sorted_idx = torch.argsort(eigvals, dim=1)  # 按从小到大排，惯性最小方向是主轴
    eigvecs = eigvecs.gather(2, sorted_idx.unsqueeze(1).expand(-1, 3, -1))

    # 确保右手系
    det = torch.linalg.det(eigvecs)
    eigvecs[det < 0, :, 2] *= -1

    return eigvecs.view(n_graph, c, 3, 3)

