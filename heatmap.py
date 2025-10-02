import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
matplotlib.use('TkAgg')
# 指定传感器数据 CSV 文件的路径
file_path = "C:/Users/UserX/Desktop/CMAPSS_CSV/test_FD002(11).csv"  # 请根据实际情况修改文件路径

# 读取 CSV 文件（如果编码为GBK，请指定 encoding="GBK"）
df = pd.read_csv(file_path, encoding="GBK")

# 输出数据前几行，检查数据是否正确读取
print("数据预览：")
print(df.head())

# 如果 CSV 文件中包含非传感器数值列（例如时间戳、ID等），可以剔除这些列
# 例如，如果第一列是时间戳，可以用下面的代码删除：
# df = df.drop(columns=["timestamp"])

# 计算传感器数据的相关性矩阵（仅对数值类型数据计算）
# 计算相关性矩阵
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)
corr_matrix = df_scaled.corr(method='spearman')


# 用 0 填充 NaN
corr_matrix.fillna(0, inplace=True)

# 重新绘制热力图
plt.figure(figsize=(12, 8))
sns.heatmap(corr_matrix, annot=False, cmap="coolwarm")
plt.show()

