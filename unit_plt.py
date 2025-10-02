import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from helpers.model import RULPredictionModelWithSimpleAttention  # 导入模型


# ===================== 1. 读取测试数据 =====================
def load_test_data(file_path, unit_number, W=30):
    """
    读取测试数据并进行预处理
    - file_path: CMAPSS 数据集路径
    - unit_number: 需要预测的unit编号
    - W: 滑动窗口大小
    """
    df = pd.read_csv(file_path)  # 读取CSV文件
    df_unit = df[df["unit_number"] == unit_number].copy()  # 选择特定unit_number

    total_cycles = df_unit["time_in_cycles"].max()  # 计算最大周期数
    fixed_end = total_cycles - 125  # NASA RUL固定值设定

    features = ['S18', 'S8', 'S13', 'S19', 'S10', 'S4', 'S21', 'S1', 'S5',
                'S2', 'S17', 'S9', 'S14', 'S6', 'S15', 'S16', 'S20', 'S12', 'S11', 'S3', 'S7']

    # 归一化特征
    scaler = MinMaxScaler(feature_range=(-1, 1))
    data = scaler.fit_transform(df_unit[features])

    # 生成滑动窗口序列
    sequences = [data[i:i + W] for i in range(len(data) - W + 1)]

    # 计算真实RUL（仅用于对比）
    y_true = [125 if x <= fixed_end else total_cycles - x for x in range(1, total_cycles + 1)]
    y_true_sliding = [y_true[i + W - 1] for i in range(len(y_true) - W + 1)]

    return np.array(sequences), np.array(y_true_sliding), scaler  # 返回数据、真实 RUL 和归一化器


# ===================== 2. 加载模型 & 归一化器 =====================
def load_model_and_scaler(model_path, scaler_path, num_features=21, hidden_size=256, num_lstms=1):
    """
    加载训练好的模型和归一化器
    - model_path: 训练好的权重文件（.pt）
    - scaler_path: 目标RUL归一化器（.npy）
    """
    # 加载模型
    model = RULPredictionModelWithSimpleAttention(num_features, hidden_size, num_lstms)
    model.load_state_dict(torch.load(model_path))  # 加载权重
    model.eval()  # 进入推理模式

    # 加载目标RUL归一化器（用于反归一化）
    target_scaler = np.load(scaler_path, allow_pickle=True).item()  # 读取归一化器
    return model, target_scaler


# ===================== 3. 进行RUL预测 =====================
def predict_rul(model, X_test, target_scaler):
    """ 使用模型进行 RUL 预测，并进行反归一化 """
    preds = []
    with torch.no_grad():
        for seq in X_test:
            seq_tensor = torch.tensor(seq).float().unsqueeze(0)  # 变成 [1, W, num_features]
            output = model(seq_tensor)  # 预测归一化的 RUL
            output = target_scaler.inverse_transform(output.cpu().numpy().reshape(-1, 1)).flatten()  # 反归一化
            preds.append(output)
    return np.concatenate(preds)  # 返回预测结果


# ===================== 4. 运行推理 =====================
if __name__ == "__main__":
    # 指定要测试的子数据集 & unit_number
    dataset_name = "FD001"
    unit_number = 13  # 你希望预测的unit

    # 训练时保存的模型路径
    model_path = f"./trained_models/{dataset_name}_unit_{unit_number}.pt"
    scaler_path = f"./trained_models/{dataset_name}_unit_{unit_number}_scaler.npy"
    test_file_path = f"C:/Users/UserX/Desktop/CMAPSS_CSV/test_{dataset_name}.csv"  # 测试数据路径

    # 1. 读取 & 预处理测试数据
    X_test, y_true, feature_scaler = load_test_data(test_file_path, unit_number)

    # 2. 加载训练好的模型 & 目标RUL归一化器
    model, target_scaler = load_model_and_scaler(model_path, scaler_path)

    # 3. 进行 RUL 预测
    y_pred = predict_rul(model, X_test, target_scaler)

    # 4. 结果可视化
    plt.figure(figsize=(10, 6))
    plt.plot(y_true, 'k-', label='True RUL')  # 真实 RUL
    plt.plot(y_pred, color='orange', label='Predicted RUL')  # 预测 RUL
    plt.xlabel("Cycle")
    plt.ylabel("RUL")
    plt.title(f"RUL Prediction - {dataset_name} Unit {unit_number}")
    plt.legend()
    plt.grid(True)
    plt.show()
