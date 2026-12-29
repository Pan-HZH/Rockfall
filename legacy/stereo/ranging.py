import cv2
import numpy as np

class StereoRanging:
    """对检测框内区域做 SGBM 视差,取中值后用 Q 矩阵求 3D 坐标(左相机系,mm)。

    真实双目构型(前向立体)下视差为正:右图中目标相对左图偏左,视差 d = x_left - x_right > 0。
    SGBM 用 minDisparity=0 只搜索正视差即可;负视差/无效区由 roi>0 过滤。
    """

    def __init__(self, rectifier, num_disparities=256, block_size=9, use_wls=True):
        """
        初始化立体测距对象
        参数:
            rectifier: 立体校正对象
            num_disparities: 视差搜索范围
            block_size: SGBM算法的块大小
            use_wls: 是否启用WLS滤波(需 opencv-contrib-python)
        """
        self.rectifier = rectifier
        self.use_wls = use_wls
        self.stereo = cv2.StereoSGBM_create(
            minDisparity=0,          # 最小视差
            numDisparities=num_disparities,  # 视差搜索范围
            blockSize=block_size,   # SGBM算法的块大小
            P1=8 * 3 * block_size ** 2,     # P1和P2控制视差平滑度
            P2=32 * 3 * block_size ** 2,
            disp12MaxDiff=1,        # 左右视差图的最大允许差异
            uniquenessRatio=10,     # 视差唯一性比例
            speckleWindowSize=100,  # 斑纹噪声的窗口大小
            speckleRange=32,        # 斑纹噪声的范围
        )

        if self.use_wls:
            self.right_matcher = cv2.ximgproc.createRightMatcher(self.stereo)
            self.wls_filter = cv2.ximgproc.createDisparityWLSFilter(self.stereo)
            self.wls_filter.setLambda(8000.0)   # 平滑度:越大越平滑
            self.wls_filter.setSigmaColor(1.5)  # 颜色敏感度:越大越保留边缘

    def range_bbox(self, left, right, bbox):
        """
        计算检测框内目标的三维坐标
        参数:
            left: 左图像
            right: 右图像
            bbox: 检测框坐标 [x1, y1, x2, y2]
        返回:
            包含3D坐标的字典 {"x": X, "y": Y, "z": Z, "depth": depth} 或 None
        """
        x1, y1, x2, y2 = bbox
        # 裁剪到图像范围,防止越界
        h, w = left.shape[:2]
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        if x2 <= x1 or y2 <= y1:
            return None

        # 图像校正并转换为灰度图
        left_rect, right_rect = self.rectifier.remap_pair(left, right)
        gray_l = cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(right_rect, cv2.COLOR_BGR2GRAY)

        # 计算视差图
        if self.use_wls:
            disp_l = self.stereo.compute(gray_l, gray_r)
            disp_r = self.right_matcher.compute(gray_r, gray_l)
            disp = self.wls_filter.filter(disp_l, gray_l, disparity_map_right=disp_r)
        else:
            disp = self.stereo.compute(gray_l, gray_r)
        disp = disp.astype(np.float32) / 16.0
        # 3D 点云(校正黑边处为 inf)
        points = cv2.reprojectImageTo3D(disp, self.rectifier.Q)

        # 框内有效视差(>0)像素对应的 3D 点,取中值
        roi = disp[y1:y2, x1:x2]
        mask = roi > 0
        if not mask.any():
            return None

        xs = points[y1:y2, x1:x2][mask]
        # 过滤 inf/nan(校正黑边导致的无效 3D 点)
        finite = np.isfinite(xs).all(axis=1)
        if not finite.any():
            return None
        xs = xs[finite]

        X, Y, Z = np.median(xs, axis=0)
        depth = float(Z)
        if not (depth > 0):
            return None
        return {"x": float(X), "y": float(Y), "z": depth, "depth": depth}
