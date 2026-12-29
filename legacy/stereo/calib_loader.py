import json
import numpy as np


def load_calibration(calib_path):
    """
    从指定路径加载相机校准参数并格式化为字典返回
    参数:
        calib_path (str): 校准参数文件的路径，应为JSON格式
    返回:
        dict: 包含相机校准参数的字典，包含以下键:
            - image_size: 图像尺寸的元组
            - baseline_mm: 双目相机基线长度(毫米)
            - left_camera_matrix: 左相机内参矩阵
            - left_distortion: 左相机畸变系数
            - right_camera_matrix: 右相机内参矩阵
            - right_distortion: 右相机畸变系数
            - R: 从右相机到左相机的旋转矩阵
            - T: 从右相机到左相机的平移向量
    """
    # 以UTF-8编码打开校准参数文件
    with open(calib_path, encoding="utf-8") as f:
        # 从JSON文件中加载数据
        data = json.load(f)

    # 初始化校准参数字典
    cal = {}
    # 存储图像尺寸，转换为元组类型
    cal["image_size"] = tuple(data["image_size"])
    # 存储双目相机基线长度，转换为浮点数
    cal["baseline_mm"] = float(data["baseline_mm"])
    # 存储左相机内参矩阵，转换为float64类型的NumPy数组
    cal["left_camera_matrix"] = np.array(data["left_camera_matrix"], dtype=np.float64)
    # 存储左相机畸变系数，转换为1x5的float64类型NumPy数组
    cal["left_distortion"] = np.array(data["left_distortion"], dtype=np.float64).reshape(1, 5)
    # 存储右相机内参矩阵，转换为float64类型的NumPy数组
    cal["right_camera_matrix"] = np.array(data["right_camera_matrix"], dtype=np.float64)
    # 存储右相机畸变系数，转换为1x5的float64类型NumPy数组
    cal["right_distortion"] = np.array(data["right_distortion"], dtype=np.float64).reshape(1, 5)
    # 存储旋转矩阵，转换为3x3的float64类型NumPy数组
    cal["R"] = np.array(data["R"], dtype=np.float64).reshape(3, 3)
    # 存储平移向量，转换为3x1的float64类型NumPy数组
    cal["T"] = np.array(data["T"], dtype=np.float64).reshape(3, 1)
    return cal
