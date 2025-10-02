import os
import json
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import TensorDataset, DataLoader
from helpers.model import RULPredictionModelWithSimpleAttention  # 导入自定义模型

# ----------------- 配置部分 -----------------
TRAIN_FILE_PATH = "C:/Users/UserX/Desktop/CMAPSS_CSV/train_FD001.csv"  # 训练数据文件路径
UNIT_NUMBERS = [100]  # 合并训练的多个 unit
WINDOW_SIZE = 30  # 滑动窗口大小
NUM_FEATURES = 21  # 传感器特征数
HIDDEN_SIZE = 256  # LSTM隐藏层大小
NUM_LSTMS = 1  # LSTM层数
NUM_EPOCHS = 200  # 训练轮次
LEARNING_RATE = 1e-4  # 学习率
BATCH_SIZE = 256  # 批次大小
HIGH_RUL_PENALTY = 1.0  # 高RUL样本的额外惩罚因子，可根据需要调整

SAVE_DIR = "./trained_models/"  # 模型和配置文件保存目录
os.makedirs(SAVE_DIR, exist_ok=True)  # 自动创建保存目录

# ----------------- 数据预处理和RUL标签生成函数 -----------------
def load_and_preprocess_data_for_units(file_path, unit_numbers, window_size):
    """
    读取指定CSV文件中多个 unit 的数据，并进行预处理：
    1. 对每个 unit：
       - 根据传感器数据生成滑动窗口序列
       - 生成真实RUL标签：设 total_cycles 为该 unit 的最大周期，
         固定截止点 fixed_end = total_cycles - 125，
         则对于每个周期 x（1到 total_cycles）:
              RUL = 125 if x <= fixed_end, 否则 RUL = total_cycles - x
       - 对于滑动窗口，每个窗口标签取窗口最后一个时间步的 RUL
    2. 合并所有 unit 的序列和标签，返回统一的训练集
    """
    all_sequences = []
    all_labels = []

    features = ['S18', 'S8', 'S13', 'S19', 'S10', 'S4', 'S21', 'S1', 'S5',
                'S2', 'S17', 'S9', 'S14', 'S6', 'S15', 'S16', 'S20', 'S12', 'S11', 'S3', 'S7']

    df = pd.read_csv(file_path)

    for unit in unit_numbers:
        df_unit = df[df["unit_number"] == unit].copy()
        if df_unit.empty:
            continue

        total_cycles = df_unit["time_in_cycles"].max()
        fixed_end = total_cycles - 125

        scaler = MinMaxScaler(feature_range=(-1, 1))
        data = scaler.fit_transform(df_unit[features])
        sequences = [data[i:i + window_size] for i in range(len(data) - window_size + 1)]
        y_true = [125 if x <= fixed_end else total_cycles - x for x in range(1, total_cycles + 1)]
        y_true_sliding = [y_true[i + window_size - 1] for i in range(len(y_true) - window_size + 1)]

        all_sequences.append(np.array(sequences))
        all_labels.append(np.array(y_true_sliding))

    X = np.concatenate(all_sequences, axis=0)
    y = np.concatenate(all_labels, axis=0)
    return X, y

# ----------------- 自定义加权MSE损失函数 -----------------
def weighted_mse_loss(preds, targets, penalty_factor):
    """
    计算加权均方误差损失，其中权重为 1 + penalty_factor * targets
    targets 应该为归一化后的值，范围在 [0, 1] 内
    """
    weights = 1 + penalty_factor * targets
    loss = weights * (preds - targets) ** 2
    return loss.mean()

# ----------------- 模型训练函数 -----------------
def train_model(X_train, y_train, num_features, hidden_size, num_lstms, num_epochs, lr, batch_size, penalty_factor):
    """
    训练 RUL 预测模型：
    1. 对真实 RUL 标签归一化到 [0, 1] 范围
    2. 构造 TensorDataset 与 DataLoader
    3. 使用自定义加权MSELoss和Adam优化器训练模型，并打印调试信息，包括每轮的 RMSE 值
    4. 返回最佳模型状态和归一化器
    """
    model = RULPredictionModelWithSimpleAttention(num_features, hidden_size, num_lstms)

    target_scaler = MinMaxScaler(feature_range=(0, 1))
    y_train_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1))

    X_tensor = torch.tensor(X_train).float()
    y_tensor = torch.tensor(y_train_scaled).float()

    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_loss = float('inf')
    best_model_state = None

    model.train()
    for epoch in range(num_epochs):
        epoch_weighted_loss = 0.0
        epoch_unweighted_sq_error = 0.0
        total_samples = 0

        for batch_idx, (batch_X, batch_y) in enumerate(dataloader):
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = weighted_mse_loss(outputs, batch_y, penalty_factor)
            loss.backward()
            optimizer.step()

            batch_size_current = batch_X.size(0)
            epoch_weighted_loss += loss.item() * batch_size_current
            # 累积未经加权的平方误差用于计算 RMSE
            unweighted_sq_error = ((outputs - batch_y) ** 2).sum().item()
            epoch_unweighted_sq_error += unweighted_sq_error
            total_samples += batch_size_current

            if batch_idx == 0:
                raw_pred = outputs[0].item()  # 归一化后的预测值
                inv_pred = target_scaler.inverse_transform(outputs[0].detach().cpu().numpy().reshape(-1, 1)).flatten()[0]
                print(f"Epoch {epoch + 1} Batch {batch_idx}: Raw predicted (normalized): {raw_pred:.4f}")
                print(f"Epoch {epoch + 1} Batch {batch_idx}: Predicted RUL (after inverse scaling): {inv_pred:.4f}")

        epoch_weighted_loss /= total_samples
        rmse = np.sqrt(epoch_unweighted_sq_error / total_samples)
        print(f"Epoch {epoch + 1}/{num_epochs}, Weighted Loss: {epoch_weighted_loss:.4f}, RMSE: {rmse:.4f}")

        if epoch_weighted_loss < best_loss:
            best_loss = epoch_weighted_loss
            best_model_state = model.state_dict()

    return best_model_state, target_scaler

# ----------------- 主程序 -----------------
if __name__ == "__main__":
    X_train, y_train = load_and_preprocess_data_for_units(TRAIN_FILE_PATH, UNIT_NUMBERS, WINDOW_SIZE)
    print(f"合并后的训练样本数: {X_train.shape[0]}")

    best_state, target_scaler = train_model(X_train, y_train, NUM_FEATURES, HIDDEN_SIZE, NUM_LSTMS,
                                            NUM_EPOCHS, LEARNING_RATE, BATCH_SIZE, HIGH_RUL_PENALTY)

    model_save_path = os.path.join(SAVE_DIR, f"FD001_units_{'_'.join(map(str, UNIT_NUMBERS))}.pt")
    torch.save(best_state, model_save_path)
    print(f"最佳模型权重已保存到: {model_save_path}")

    best_config = {
        "num_features": NUM_FEATURES,
        "hidden_size": HIDDEN_SIZE,
        "num_lstms": NUM_LSTMS,
        "window_size": WINDOW_SIZE,
        "num_epochs": NUM_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "high_rul_penalty": HIGH_RUL_PENALTY,
        "target_scaler_min": target_scaler.data_min_.tolist(),
        "target_scaler_max": target_scaler.data_max_.tolist()
    }
    config_save_path = os.path.join(SAVE_DIR, f"FD001_units_{'_'.join(map(str, UNIT_NUMBERS))}_best_config.json")
    with open(config_save_path, "w") as f:
        json.dump(best_config, f, indent=4)
    print(f"最佳参数配置已保存到: {config_save_path}")
