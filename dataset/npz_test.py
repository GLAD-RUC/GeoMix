import numpy as np

# 假设你的 npz 文件名为 'data.npz'
npz_file = './data/CoordData/coords-solvent-pubchem.npz'

# 加载 npz 文件
data = np.load(npz_file, allow_pickle=True)

# 打印所有数组的名字
print("数组名称列表:")
print(data.files)

# 遍历所有数组并打印它们的结构
for arr in data.files:
    print(f"\n数组 '{arr}' 的数据结构:")
    print(data[arr])