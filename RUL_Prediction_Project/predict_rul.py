import os
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from helpers.model import RULPredictionModelWithSimpleAttention  # 导入自定义模型
import matplotlib
matplotlib.use('TkAgg')

# ----------------- 数据预处理函数 -----------------
def load_test_data(file_path, unit_number, window_size):
    """
    读取测试数据并进行预处理：
      - 筛选特定 unit 的数据
      - 对传感器数据归一化到 [-1,1]
      - 利用滑动窗口构造输入样本
      - 构造真实 RUL（仅用于对比）
    """
    df = pd.read_csv(file_path)
    df_unit = df[df["unit_number"] == unit_number].copy()

    total_cycles = df_unit["time_in_cycles"].max()
    fixed_end = total_cycles - 125

    features = ['S18', 'S8', 'S13', 'S19', 'S10', 'S4', 'S21', 'S1', 'S5',
                'S2', 'S17', 'S9', 'S14', 'S6', 'S15', 'S16', 'S20', 'S12', 'S11', 'S3', 'S7']

    scaler = MinMaxScaler(feature_range=(-1, 1))
    data = scaler.fit_transform(df_unit[features])

    sequences = [data[i:i + window_size] for i in range(len(data) - window_size + 1)]
    # 当 x<= fixed_end 时，RUL 固定为125；当 x > fixed_end 时，RUL = total_cycles - x
    y_true = [125 if x <= fixed_end else total_cycles - x for x in range(1, total_cycles + 1)]
    y_true_sliding = [y_true[i + window_size - 1] for i in range(len(y_true) - window_size + 1)]

    return np.array(sequences), np.array(y_true_sliding)

# ----------------- 加载模型与配置 -----------------
def load_model_and_config(model_file, config_file):
    """
    加载最佳模型权重和配置参数：
      - 根据配置文件中的超参数初始化模型
      - 使用 MinMaxScaler 还原目标 RUL 归一化器
      - 同时读取高 RUL 惩罚因子（仅用于记录说明）
    """
    with open(config_file, "r") as f:
        config = json.load(f)

    num_features = config["num_features"]
    hidden_size = config["hidden_size"]
    num_lstms = config["num_lstms"]
    model = RULPredictionModelWithSimpleAttention(num_features, hidden_size, num_lstms)

    model.load_state_dict(torch.load(model_file))
    model.eval()

    target_scaler = MinMaxScaler(feature_range=(0, 1))
    target_scaler.fit(np.array([[config["target_scaler_min"][0]], [config["target_scaler_max"][0]]]))

    high_rul_penalty = config.get("high_rul_penalty", 0)
    print(f"加载模型时，高 RUL 惩罚因子：{high_rul_penalty}")

    return model, target_scaler

# ----------------- RUL预测函数 -----------------
def predict_rul(model, X_test, target_scaler):
    """
    使用模型对测试数据进行 RUL 预测，并通过 target_scaler 进行反归一化处理，
    同时打印每隔100个样本的原始预测（归一化）值和反归一化后的 RUL 值。
    """
    preds = []
    with torch.no_grad():
        for idx, seq in enumerate(X_test):
            seq_tensor = torch.tensor(seq).float().unsqueeze(0)  # [1, window_size, num_features]
            output = model(seq_tensor)  # 模型输出归一化后的 RUL
            raw_pred = output.cpu().numpy().flatten()[0]
            inv_pred = target_scaler.inverse_transform(output.cpu().numpy().reshape(-1, 1)).flatten()[0]
            preds.append(inv_pred)

            if idx % 100 == 0:
                print(f"Sample {idx}: Raw predicted (normalized): {raw_pred:.4f}, Inverse transformed RUL: {inv_pred:.4f}")

    return np.array(preds)

# ----------------- 主程序 -----------------
if __name__ == "__main__":
    TEST_FILE_PATH = "C:/Users/UserX/Desktop/CMAPSS_CSV/test_FD001.csv"  # 测试数据文件路径
    UNIT_NUMBER = 100  # 要预测的 unit_number
    SAVE_DIR = "./trained_models/"  # 与训练时一致的保存目录
    MODEL_FILE = os.path.join(SAVE_DIR, f"FD001_units_100.pt")
    CONFIG_FILE = os.path.join(SAVE_DIR, f"FD001_units_100_best_config.json")
    WINDOW_SIZE = 30  # 滑动窗口大小（与训练时一致）

    # 加载测试数据
    X_test, y_true = load_test_data(TEST_FILE_PATH, UNIT_NUMBER, WINDOW_SIZE)
    print(f"Unit {UNIT_NUMBER} 测试样本数: {X_test.shape[0]}")

    # 加载模型和配置
    model, target_scaler = load_model_and_config(MODEL_FILE, CONFIG_FILE)
    y_pred = predict_rul(model, X_test, target_scaler)
    print("预测结果长度:", len(y_pred))  # 应为 T - WINDOW_SIZE + 1

    # 计算整体 RMSE
    overall_rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    print(f"整体真实值与预测值之间的 RMSE: {overall_rmse:.4f}")

    # 分组计算误差
    # 截断区域：真实值等于125
    idx_truncated = np.where(y_true == 125)[0]
    # 衰退区域：真实值低于125
    idx_degrading = np.where(y_true < 125)[0]

    if idx_truncated.size > 0:
        rmse_truncated = np.sqrt(np.mean((y_true[idx_truncated] - y_pred[idx_truncated]) ** 2))
        print(f"截断区域（真实值=125） RMSE: {rmse_truncated:.4f}")
    else:
        print("截断区域样本数为0")

    if idx_degrading.size > 0:
        rmse_degrading = np.sqrt(np.mean((y_true[idx_degrading] - y_pred[idx_degrading]) ** 2))
        print(f"衰退区域（真实值<125） RMSE: {rmse_degrading:.4f}")
    else:
        print("衰退区域样本数为0")

    # 绘制真实 RUL 与预测 RUL 对比图
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(y_true)), y_true, 'k-', label="True RUL")
    plt.plot(range(len(y_true)), y_pred, 'orange', label="Predicted RUL")
    plt.xlabel("Cycle")
    plt.ylabel("RUL")
    plt.title(f"RUL Prediction - Unit {UNIT_NUMBER}")
    plt.legend()
    plt.grid(True)
    plt.show()
