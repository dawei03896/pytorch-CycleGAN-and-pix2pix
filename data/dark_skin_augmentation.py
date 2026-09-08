import numpy as np
import cv2


class DarkSkinAugmentation:
    """
    数据增强：模拟深色人脸，解决去皱模型在深肤色上的偏色问题。

    在 AB 拼接图上统一做变暗操作，A 和 B 得到完全一致的像素变换，
    不会破坏「除皱纹外其余像素一致」的配对约束。

    增强后会检查图像平均亮度，低于 min_mean_pixel 时回退到原图。
    """

    def __init__(
        self,
        prob=0.5,
        gamma_range=(1.3, 1.8),
        brightness_range=(0.50, 0.80),
        enable_gamma=True,
        enable_brightness=True,
        enable_dark_skin=True,
        min_mean_pixel=35.0,
    ):
        self.prob = prob
        self.gamma_range = gamma_range
        self.brightness_range = brightness_range
        self.enable_gamma = enable_gamma
        self.enable_brightness = enable_brightness
        self.enable_dark_skin = enable_dark_skin
        self.min_mean_pixel = min_mean_pixel

    def _gamma_darken(self, image):
        gamma = np.random.uniform(self.gamma_range[0], self.gamma_range[1])
        table = np.array([
            ((i / 255.0) ** gamma) * 255.0 for i in range(256)
        ], dtype=np.uint8)
        return cv2.LUT(image, table)

    def _brightness_scale(self, image):
        factor = np.random.uniform(self.brightness_range[0], self.brightness_range[1])
        return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    def _dark_skin_simulate(self, image):
        gamma = np.random.uniform(1.5, 2.3)
        table = np.array([
            ((i / 255.0) ** gamma) * 255.0 for i in range(256)
        ], dtype=np.uint8)

        r_scale = np.random.uniform(0.93, 1.0)
        g_scale = np.random.uniform(0.78, 0.88)
        b_scale = np.random.uniform(0.60, 0.75)

        img_out = cv2.LUT(image, table)
        img_f = img_out.astype(np.float32)
        img_f[:, :, 0] *= r_scale
        img_f[:, :, 1] *= g_scale
        img_f[:, :, 2] *= b_scale
        return np.clip(img_f, 0, 255).astype(np.uint8)

    def __call__(self, ab_image):
        """
        对 AB 拼接图统一做变暗增强（gamma / brightness / dark_skin 三选一）。
        增强后平均亮度低于 min_mean_pixel 时回退到原图。

        Args:
            ab_image: uint8 RGB, shape (H, W, 3)
        Returns:
            augmented_image: uint8 RGB, shape (H, W, 3)
        """
        if np.random.rand() > self.prob:
            return ab_image

        augmentations = []
        if self.enable_gamma:
            augmentations.append('gamma')
        if self.enable_brightness:
            augmentations.append('brightness')
        if self.enable_dark_skin:
            augmentations.append('dark_skin')

        if not augmentations:
            return ab_image

        chosen = np.random.choice(augmentations)
        ab_aug = ab_image.copy()

        if chosen == 'gamma':
            ab_aug = self._gamma_darken(ab_aug)
        elif chosen == 'brightness':
            ab_aug = self._brightness_scale(ab_aug)
        elif chosen == 'dark_skin':
            ab_aug = self._dark_skin_simulate(ab_aug)

        if ab_aug.mean() < self.min_mean_pixel:
            return ab_image

        return ab_aug
