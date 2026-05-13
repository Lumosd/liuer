# ==========================================
# 线性模型 y = wx + b
# 绘制 3D Loss 曲面
# ==========================================

# 导入库
import numpy as np
import matplotlib.pyplot as plt

# 导入3D绘图工具
from mpl_toolkits.mplot3d import Axes3D


# ==========================================
# 1. 准备训练数据
# 这里的数据满足：
# y = 3x + 2
# ==========================================

x_data = [1.0, 2.0, 3.0]
y_data = [5.0, 8.0, 11.0]




def forward(x, w, b):

    return x * w + b


# ==========================================
# 3. 定义损失函数
# 使用平方误差
# ==========================================

def loss(x, y, w, b):

    # 模型预测值
    y_pred = forward(x, w, b)

    # 平方误差
    return (y_pred - y) ** 2


# ==========================================
# 4. 创建参数空间
# w 和 b 不断变化
# ==========================================

# w的范围
w_range = np.arange(0.0, 5.1, 0.1)

# b的范围
b_range = np.arange(0.0, 5.1, 0.1)


# ==========================================
# 5. 使用meshgrid生成二维网格
# ==========================================

W, B = np.meshgrid(w_range, b_range)


# 创建Loss矩阵
Loss = np.zeros_like(W)


# ==========================================
# 6. 计算每个(w,b)对应的Loss
# ==========================================

for i in range(W.shape[0]):

    for j in range(W.shape[1]):

        # 当前参数
        w = W[i, j]
        b = B[i, j]

        # loss累加
        loss_sum = 0

        # 遍历训练数据
        for x_val, y_val in zip(x_data, y_data):

            loss_sum += loss(x_val, y_val, w, b)

        # 平均loss
        Loss[i, j] = loss_sum / 3


# ==========================================
# 7. 绘制3D Loss曲面
# ==========================================

# 创建画布
fig = plt.figure(figsize=(10, 7))

# 创建3D坐标轴
ax = fig.add_subplot(111, projection='3d')


# 绘制曲面
surface = ax.plot_surface(

    W,          # x轴：w
    B,          # y轴：b
    Loss,       # z轴：loss

    cmap='viridis'
)


# ==========================================
# 8. 设置坐标轴名字
# ==========================================

ax.set_xlabel("w")
ax.set_ylabel("b")
ax.set_zlabel("Loss")


# 图像标题
ax.set_title("3D Loss Surface")


# 添加颜色条
fig.colorbar(surface)


# 显示图像
plt.show()