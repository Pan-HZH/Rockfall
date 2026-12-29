import cv2
import numpy as np


class StereoRectifier:
    """基于标定参数建立立体校正映射与 Q 矩阵(左相机系)。"""

    def __init__(self, calib):
        size = calib["image_size"]
        K1, D1 = calib["left_camera_matrix"], calib["left_distortion"]
        K2, D2 = calib["right_camera_matrix"], calib["right_distortion"]
        R, T = calib["R"], calib["T"]

        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, size, R, T)

        self.left_map1, self.left_map2 = cv2.initUndistortRectifyMap(
            K1, D1, R1, P1, size, cv2.CV_16SC2)
        self.right_map1, self.right_map2 = cv2.initUndistortRectifyMap(
            K2, D2, R2, P2, size, cv2.CV_16SC2)
        self.Q = Q
        self.size = size

    def remap_pair(self, left, right):
        left_rect = cv2.remap(left, self.left_map1, self.left_map2,
                            cv2.INTER_LINEAR)
        right_rect = cv2.remap(right, self.right_map1, self.right_map2,
                            cv2.INTER_LINEAR)
        return left_rect, right_rect
