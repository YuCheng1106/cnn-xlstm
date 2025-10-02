import json
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.use('TkAgg')

def plot_rul_comparison(true_rul, mean_preds_per_engine):
    # 确保所有输入都是一维数组
    true_rul = np.array(true_rul).flatten()
    mean_preds_per_engine = np.array(mean_preds_per_engine).flatten()

    # 确保长度相同
    min_length = min(len(true_rul), len(mean_preds_per_engine))
    true_rul = true_rul[:min_length]
    mean_preds_per_engine = mean_preds_per_engine[:min_length]

    unit_numbers = list(range(1, len(true_rul) + 1))
    plt.plot(unit_numbers, true_rul, label='True RUL', color='blue')
    plt.plot(unit_numbers, mean_preds_per_engine, label='Predicted RUL', color='orange')
    plt.xlabel('Engine Unit Number')
    plt.ylabel('Remaining Useful Life (RUL)')
    plt.title('Comparison of True and Predicted RUL per Engine Unit')
    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.show()

# 从文件中读取数据
with open('test_results.json', 'r') as f:
    results = json.load(f)
true_rul = results['true_rul']
mean_preds_per_engine = results['preds']

# 确保数据是一维数组
true_rul = np.array(true_rul).flatten()
mean_preds_per_engine = np.array(mean_preds_per_engine).flatten()

plot_rul_comparison(true_rul, mean_preds_per_engine)