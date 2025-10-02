import csv

def txt_to_csv(txt_file_path, csv_file_path):
    # 打开TXT文件
    with open(txt_file_path, 'r') as txt_file:
        # 读取TXT文件的所有行
        lines = txt_file.readlines()

    # 打开CSV文件以写入数据
    with open(csv_file_path, 'w', newline='') as csv_file:
        # 创建一个CSV写入器对象
        csv_writer = csv.writer(csv_file)
        for line in lines:
            # 去除行尾的换行符
            line = line.strip()
            # 按空格分割每行数据
            data = line.split()
            # 将分割后的数据写入CSV文件
            csv_writer.writerow(data)

# 示例使用
txt_file_path = 'C:/Users/UserX/Desktop/86770058_3(1)/CMAPSSData/test_FD002.txt'  # 替换为你的TXT文件的实际路径
csv_file_path = 'C:/Users/UserX/Desktop/CMAPSS_CSV/test_FD002(11).csv'  # 替换为你想要保存CSV文件的实际路径
txt_to_csv(txt_file_path, csv_file_path)