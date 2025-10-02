import pandas as pd
import os


# 1. 定义函数来读取CSV文件
def read_csv_file(file_path):
    """
    此函数用于读取CSV文件并返回一个DataFrame对象
    :param file_path: CSV文件的路径
    :return: 包含CSV数据的DataFrame对象
    """
    try:
        # 使用pandas的read_csv函数读取CSV文件
        data = pd.read_csv(file_path)
        print("读取到的列名：", data.columns)  # 添加调试信息
        return data
    except FileNotFoundError:
        print(f"文件 {file_path} 未找到，请检查路径是否正确。")
        return None
    except Exception as e:
        print(f"读取文件 {file_path} 时出现错误: {e}")
        return None


# 2. 定义函数来按照模型1的数据排列方式重新排列数据并进行聚类（这里简单假设用KMeans聚类，你可根据实际需求修改）
def rearrange_and_cluster(data):
    """
    此函数用于按照模型1的数据排列方式重新排列数据并进行聚类
    :param data: 包含数据的DataFrame对象
    :return: 重新排列并聚类后的数据DataFrame对象
    """
    # 假设你的数据中列名F-Z与S1-S21有对应关系，这里进行映射
    column_mapping = {
        'F': 'S1', 'G': 'S2', 'H': 'S3', 'I': 'S4',
        'J': 'S5', 'K': 'S6', 'L': 'S7', 'M': 'S8',
        'N': 'S9', 'O': 'S10', 'P': 'S11', 'Q': 'S12',
        'R': 'S13', 'S': 'S14', 'T': 'S15', 'U': 'S16',
        'V': 'S17', 'W': 'S18', 'X': 'S19', 'Y': 'S20',
        'Z': 'S21'
    }
    data = data.rename(columns=column_mapping)

    new_data_arrangement = [
        data[['S18', 'S8', 'S13', 'S19']],
        data[['S10', 'S4', 'S21']],
        data[['S1', 'S5']],
        data[['S2']],
        data[['S17']],
        data[['S9', 'S14']],
        data[['S6', 'S15']],
        data[['S16', 'S20', 'S12']],
        data[['S11', 'S3', 'S7']]
    ]
    # 将重新排列的数据连接成一个新的DataFrame
    rearranged_data = pd.concat(new_data_arrangement, axis=1)

    from sklearn.cluster import KMeans
    # 假设聚类数量为3，你可根据实际情况修改
    kmeans = KMeans(n_clusters=3, random_state=42)
    cluster_labels = kmeans.fit_predict(rearranged_data)
    rearranged_data['cluster_label'] = cluster_labels

    return rearranged_data


# 3. 定义函数来保存处理后的数据到指定路径
def save_data(data, output_path):
    """
    此函数用于将处理后的数据保存到指定的CSV文件中
    :param data: 处理后的数据DataFrame对象
    :param output_path: 保存文件的路径
    """
    # 获取输出文件的目录
    output_dir = os.path.dirname(output_path)
    # 如果目录不存在，则创建该目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    # 将数据保存为CSV文件
    data.to_csv(output_path, index=False)
    print(f"数据已保存到 {output_path}")


# 4. 主函数，用于调用上述函数完成整个流程
def main():
    # 请根据实际情况修改以下参数
    # CSV文件的路径
    csv_file_path = 'C:/Users/UserX/Desktop/CMAPSS_CSV/train_FD003.csv'
    # 保存处理后数据的路径
    output_file_path = 'C:/Users/UserX/Desktop/CMAPSS_CSV/clustered_FD003.csv'

    # 读取CSV文件
    data = read_csv_file(csv_file_path)
    if data is not None:
        # 按照模型1的数据排列方式重新排列数据并进行聚类
        rearranged_and_clustered_data = rearrange_and_cluster(data)
        # 保存处理后的数据到指定路径
        save_data(rearranged_and_clustered_data, output_file_path)


if __name__ == "__main__":
    main()
