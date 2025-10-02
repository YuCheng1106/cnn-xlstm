import torch
from thop import profile
from helpers.model import RULPredictionModel  # 确保导入你的模型

# 1️⃣ 定义超参数
num_features = 21      # 传感器数据的特征维度（传感器数量）
hidden_size = 128      # LSTM 隐藏层大小
num_lstms = 2          # LSTM 层数

# 2️⃣ 初始化模型
model = RULPredictionModel(num_features, hidden_size, num_lstms)

# 3️⃣ 构造输入数据（假设 batch_size=1，序列长度=100）
input_data = torch.randn(1, 100, num_features)  # [batch, sequence_length, features]

# 4️⃣ 计算 FLOPs 和参数量
flops, params = profile(model, inputs=(input_data,))

# 5️⃣ 打印结果
print(f"模型的 FLOPs: {flops / 1e6:.2f} MFLOPs")  # 以百万次计算
print(f"模型的参数量: {params / 1e6:.2f} M")  # 以百万参数

