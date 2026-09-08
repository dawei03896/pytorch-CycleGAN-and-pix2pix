import random
import math
import cv2

import numpy as np
import torch
import torch.nn.functional as F


class AffinePseudoVideoDataset:
    """
    仿射变换伪视频生成器

    功能：
    1. 对 source 和 target 使用完全相同的仿射变换序列
    2. 生成伪视频：
           source_seq: [T, C, H, W]
           target_seq: [T, C, H, W]
    3. 根据已知仿射矩阵解析计算相邻帧 backward flow：
           flows: [T-1, 2, H, W]
    4. 生成有效区域 mask：
           masks: [T-1, 1, H, W]

    flow 定义：
        flow_{t+1 -> t}

        对于 frame_{t+1} 中的位置 (x, y)，
        应该去 frame_t 中：

            (x + flow_x, y + flow_y)

        位置进行采样。

    因此它可以直接用于：

        warped_t = warp(frame_t, flow_{t+1->t})

    理论上：

        warped_t ≈ frame_{t+1}
    """

    def __init__(
        self,
        image_pairs=None,
        num_frames=6,
        max_translate=20,
        max_rotate=5,
        max_scale=0.05,
    ):
        self.image_pairs = image_pairs
        self.num_frames = num_frames
        if isinstance(max_translate, (tuple, list)):
            if len(max_translate) != 2:
                raise ValueError("max_translate tuple must be (x_pixels, y_pixels)")
            self.max_translate_x = float(max_translate[0])
            self.max_translate_y = float(max_translate[1])
        else:
            self.max_translate_x = self.max_translate_y = float(max_translate)
        self.max_rotate = max_rotate
        self.max_scale = max_scale

        # 本类统一使用 align_corners=True
        self.align_corners = True

    def __call__(self, source, target):
        """
        Args:
            source:
                numpy:
                    [H, W, C]
                或 torch.Tensor:
                    [C, H, W]

            target:
                与 source 相同要求

        Returns:
            dict:
                source_seq: [T, C, H, W]
                target_seq: [T, C, H, W]
                flows:      [T-1, 2, H, W]
                masks:      [T-1, 1, H, W]
        """

        # ---------------------------------------------------------
        # 1. 转为 torch.Tensor [C,H,W]
        # ---------------------------------------------------------
        source = self._prepare_image(source)
        target = self._prepare_image(target)

        if source.ndim != 3 or target.ndim != 3:
            raise ValueError(
                "source 和 target 必须是 [C,H,W] Tensor "
                "或者 [H,W,C] numpy array"
            )

        if source.shape[1:] != target.shape[1:]:
            raise ValueError(
                f"source 和 target 空间尺寸必须一致，"
                f"但得到 {source.shape[1:]} 和 {target.shape[1:]}"
            )

        _, H, W = source.shape

        # ---------------------------------------------------------
        # 2. 生成完全相同的仿射变换序列
        # ---------------------------------------------------------
        transforms = self._generate_transform_sequence()

        source_seq = []
        target_seq = []
        flows = []
        masks = []

        # 保存每一帧使用的 normalized affine matrix
        matrices = []

        # ---------------------------------------------------------
        # 3. 对 source 和 target 应用相同变换
        # ---------------------------------------------------------
        for t in range(self.num_frames):

            params = transforms[t]

            M = self._build_affine_matrix(
                tx=params["tx"],
                ty=params["ty"],
                angle=params["angle"],
                scale=params["scale"],
                W=W,
                H=H,
                device=source.device,
                dtype=source.dtype,
            )

            matrices.append(M)

            # source
            src_t = self._apply_affine(
                source,
                M,
                output_size=(H, W),
            )

            # target
            # 如果 target 和 source 在不同 device 上，
            # 将矩阵移动到 target.device
            tgt_t = self._apply_affine(
                target,
                M.to(
                    device=target.device,
                    dtype=target.dtype,
                ),
                output_size=(H, W),
            )

            source_seq.append(src_t)
            target_seq.append(tgt_t)

        # ---------------------------------------------------------
        # 4. 解析计算相邻帧 flow
        # ---------------------------------------------------------
        for t in range(self.num_frames - 1):

            M_t = matrices[t]
            M_t1 = matrices[t + 1]

            flow, mask = self._compute_flow_from_matrices(
                M_t=M_t,
                M_t1=M_t1,
                W=W,
                H=H,
            )

            flows.append(flow)
            masks.append(mask)

        # ---------------------------------------------------------
        # 5. stack
        # ---------------------------------------------------------
        source_seq = torch.stack(
            source_seq,
            dim=0,
        )

        target_seq = torch.stack(
            target_seq,
            dim=0,
        )

        flows = torch.stack(
            flows,
            dim=0,
        )

        masks = torch.stack(
            masks,
            dim=0,
        )

        return {
            "source_seq": source_seq,
            "target_seq": target_seq,
            "flows": flows,
            "masks": masks,
        }

    # =============================================================
    # 输入处理
    # =============================================================

    @staticmethod
    def _prepare_image(image):
        """
        将输入转换为 torch.Tensor [C,H,W]

        支持：
            numpy [H,W,C]
            torch [C,H,W]

        uint8:
            自动转换到 float32 [0,1]

        float:
            保持原数值范围
        """

        # ---------------------------------------------------------
        # numpy
        # ---------------------------------------------------------
        if isinstance(image, np.ndarray):

            if image.ndim != 3:
                raise ValueError(
                    f"numpy image 必须是 [H,W,C]，"
                    f"实际 shape={image.shape}"
                )

            # 某些 numpy slice 非 contiguous
            image = np.ascontiguousarray(image)

            image = torch.from_numpy(image)

            # [H,W,C] -> [C,H,W]
            image = image.permute(2, 0, 1)

            if image.dtype == torch.uint8:
                image = image.float() / 255.0
            else:
                image = image.float()

            return image.contiguous()

        # ---------------------------------------------------------
        # torch
        # ---------------------------------------------------------
        if torch.is_tensor(image):

            if image.ndim != 3:
                raise ValueError(
                    f"Tensor image 必须是 [C,H,W]，"
                    f"实际 shape={tuple(image.shape)}"
                )

            if image.dtype == torch.uint8:
                image = image.float() / 255.0
            elif not torch.is_floating_point(image):
                image = image.float()

            return image.contiguous()

        raise TypeError(
            "image 必须是 numpy.ndarray 或 torch.Tensor，"
            f"实际类型={type(image)}"
        )

    # =============================================================
    # 生成平滑仿射序列
    # =============================================================

    def _generate_transform_sequence(self):
        """
        生成一组平滑变化的仿射参数。

        每一帧的参数都是相对于原始图像的 absolute 参数，
        而不是直接累乘矩阵。
        """

        transforms = []

        # ---------------------------------------------------------
        # 第一帧：随机初始状态
        # ---------------------------------------------------------
        params = {
            "tx": random.uniform(
                -self.max_translate_x,
                self.max_translate_x,
            ),
            "ty": random.uniform(
                -self.max_translate_y,
                self.max_translate_y,
            ),
            "angle": random.uniform(
                -self.max_rotate,
                self.max_rotate,
            ),
            "scale": random.uniform(
                1.0 - self.max_scale,
                1.0 + self.max_scale,
            ),
        }

        transforms.append(params)

        # ---------------------------------------------------------
        # 后续帧：random walk，保证变化平滑
        # ---------------------------------------------------------
        for _ in range(1, self.num_frames):

            previous = transforms[-1]

            params = {
                "tx": previous["tx"] + random.uniform(-self.max_translate_x / 4.0, self.max_translate_x / 4.0),
                "ty": previous["ty"] + random.uniform(-self.max_translate_y / 4.0, self.max_translate_y / 4.0),
                "angle": previous["angle"] + random.uniform(-self.max_rotate / 4.0, self.max_rotate / 4.0),
                "scale": previous["scale"] + random.uniform(-self.max_scale / 4.0, self.max_scale / 4.0),
            }

            # -----------------------------
            # 限制范围
            # -----------------------------
            params["tx"] = max(
                -self.max_translate_x,
                min(
                    self.max_translate_x,
                    params["tx"],
                ),
            )

            params["ty"] = max(
                -self.max_translate_y,
                min(
                    self.max_translate_y,
                    params["ty"],
                ),
            )

            params["angle"] = max(
                -self.max_rotate,
                min(
                    self.max_rotate,
                    params["angle"],
                ),
            )

            params["scale"] = max(
                1.0 - self.max_scale,
                min(
                    1.0 + self.max_scale,
                    params["scale"],
                ),
            )

            transforms.append(params)

        return transforms

    # =============================================================
    # 构建 affine_grid 使用的仿射矩阵
    # =============================================================

    @staticmethod
    def _build_affine_matrix(
        tx,
        ty,
        angle,
        scale,
        W,
        H,
        device=None,
        dtype=torch.float32,
    ):
        """
        构建 affine_grid 使用的 [3,3] 仿射矩阵。

        注意：
        这里的矩阵作用于 normalized coordinate [-1,1]。

        并且由于后面：

            align_corners=True

        所以：

            1 pixel
            -> 2 / (W-1)

        而不是：

            2 / W

        参数：
            tx, ty:
                单位是 pixel

            angle:
                degree

            scale:
                缩放比例
        """

        angle_rad = math.radians(angle)

        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)

        # rotation + scale
        a = scale * cos_a
        b = -scale * sin_a

        c = scale * sin_a
        d = scale * cos_a

        # ---------------------------------------------------------
        # pixel translation -> normalized translation
        # ---------------------------------------------------------
        if W > 1:
            tx_norm = 2.0 * tx / (W - 1)
        else:
            tx_norm = 0.0

        if H > 1:
            ty_norm = 2.0 * ty / (H - 1)
        else:
            ty_norm = 0.0

        M = torch.tensor(
            [
                [a, b, tx_norm],
                [c, d, ty_norm],
                [0.0, 0.0, 1.0],
            ],
            device=device,
            dtype=dtype,
        )

        return M

    # =============================================================
    # 应用仿射变换
    # =============================================================

    def _apply_affine(
        self,
        image,
        M,
        output_size,
    ):
        """
        使用 affine_grid + grid_sample 应用仿射变换。

        Args:
            image:
                [C,H,W]

            M:
                [3,3]
                normalized coordinate matrix

            output_size:
                (H,W)

        Returns:
            [C,H,W]
        """

        H, W = output_size

        C = image.shape[0]

        theta = M[:2, :].unsqueeze(0)

        grid = F.affine_grid(
            theta,
            size=[
                1,
                C,
                H,
                W,
            ],
            align_corners=self.align_corners,
        )

        output = F.grid_sample(
            image.unsqueeze(0),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=self.align_corners,
        )

        return output.squeeze(0)

    # =============================================================
    # 根据两个 affine matrix 计算 backward flow
    # =============================================================

    def _compute_flow_from_matrices(
        self,
        M_t,
        M_t1,
        W,
        H,
    ):
        """
        计算：

            flow_{t+1 -> t}

        这里必须特别注意 PyTorch affine_grid 的定义。

        M_t 表示：

            frame_t 的 output coordinate
                      ↓
                 base image coordinate

        即：

            base_coord = M_t @ coord_t

        同理：

            base_coord = M_t1 @ coord_t1

        对于同一个真实点：

            M_t @ coord_t
                =
            M_t1 @ coord_t1

        因此：

            coord_t
                =
            inverse(M_t) @ M_t1 @ coord_t1

        所以：

            H_rel = inverse(M_t) @ M_t1

        H_rel 将：

            frame_{t+1} coordinate
                      ↓
            frame_t coordinate
        """

        H_rel = torch.linalg.inv(M_t) @ M_t1

        flow, mask = self._homography_to_flow(
            H_rel=H_rel,
            W=W,
            H=H,
        )

        # ---------------------------------------------------------
        # 进一步排除 frame_{t+1} 本身来自原图 padding 的区域
        #
        # M_t1:
        # frame_{t+1} normalized coordinate
        #        ->
        # original image normalized coordinate
        # ---------------------------------------------------------
        content_mask = self._compute_content_valid_mask(
            M=M_t1,
            W=W,
            H=H,
        )

        mask = mask * content_mask

        return flow, mask

    # =============================================================
    # normalized homography -> pixel flow
    # =============================================================

    @staticmethod
    def _homography_to_flow(
        H_rel,
        W,
        H,
    ):
        """
        把 normalized-coordinate homography 转换为
        pixel-unit backward flow。

        H_rel:
            [3,3]

            frame_{t+1} normalized coordinate
                      ↓
            frame_t normalized coordinate

        Returns:
            flow:
                [2,H,W]
                单位：pixel

            mask:
                [1,H,W]

        定义：

            source_x = target_x + flow_x
            source_y = target_y + flow_y

        其中：
            target = frame_{t+1}
            source = frame_t
        """

        device = H_rel.device
        dtype = H_rel.dtype

        # ---------------------------------------------------------
        # 1. 创建 frame_{t+1} pixel coordinate
        # ---------------------------------------------------------
        ys, xs = torch.meshgrid(
            torch.arange(
                H,
                device=device,
                dtype=dtype,
            ),
            torch.arange(
                W,
                device=device,
                dtype=dtype,
            ),
            indexing="ij",
        )

        # ---------------------------------------------------------
        # 2. pixel -> normalized [-1,1]
        #
        # align_corners=True:
        #
        # x_norm = 2*x/(W-1)-1
        # ---------------------------------------------------------
        if W > 1:
            x_norm = 2.0 * xs / (W - 1) - 1.0
        else:
            x_norm = torch.zeros_like(xs)

        if H > 1:
            y_norm = 2.0 * ys / (H - 1) - 1.0
        else:
            y_norm = torch.zeros_like(ys)

        ones = torch.ones_like(x_norm)

        # [3,H*W]
        target_pts = torch.stack(
            [
                x_norm,
                y_norm,
                ones,
            ],
            dim=0,
        ).reshape(3, -1)

        # ---------------------------------------------------------
        # 3. frame_{t+1} -> frame_t
        #    normalized coordinate
        # ---------------------------------------------------------
        source_pts = H_rel @ target_pts

        denominator = source_pts[2:3]

        eps = torch.finfo(dtype).eps

        denominator = torch.where(
            denominator.abs() < eps,
            torch.full_like(
                denominator,
                eps,
            ),
            denominator,
        )

        source_pts = (
            source_pts[:2]
            / denominator
        )

        source_x_norm = source_pts[0].reshape(H, W)
        source_y_norm = source_pts[1].reshape(H, W)

        # ---------------------------------------------------------
        # 4. normalized -> pixel
        # ---------------------------------------------------------
        if W > 1:
            source_x = (
                source_x_norm + 1.0
            ) * (W - 1) / 2.0
        else:
            source_x = torch.zeros_like(source_x_norm)

        if H > 1:
            source_y = (
                source_y_norm + 1.0
            ) * (H - 1) / 2.0
        else:
            source_y = torch.zeros_like(source_y_norm)

        # ---------------------------------------------------------
        # 5. backward flow
        #
        # source = target + flow
        # ---------------------------------------------------------
        flow_x = source_x - xs
        flow_y = source_y - ys

        flow = torch.stack(
            [
                flow_x,
                flow_y,
            ],
            dim=0,
        )

        # ---------------------------------------------------------
        # 6. source coordinate 必须落在 frame_t 内
        # ---------------------------------------------------------
        valid = (
            (source_x >= 0.0)
            & (source_x <= W - 1)
            & (source_y >= 0.0)
            & (source_y <= H - 1)
        )

        mask = valid.unsqueeze(0).to(dtype)

        return flow, mask

    # =============================================================
    # 判断变换后图像哪些区域是真实原图内容
    # =============================================================

    @staticmethod
    def _compute_content_valid_mask(
        M,
        W,
        H,
    ):
        """
        判断当前 transformed frame 中，
        哪些 pixel 实际采样自原图有效范围。

        M 是 affine_grid 使用的：

            output normalized coordinate
                       ↓
            original normalized coordinate
        """

        device = M.device
        dtype = M.dtype

        ys, xs = torch.meshgrid(
            torch.arange(
                H,
                device=device,
                dtype=dtype,
            ),
            torch.arange(
                W,
                device=device,
                dtype=dtype,
            ),
            indexing="ij",
        )

        if W > 1:
            x_norm = 2.0 * xs / (W - 1) - 1.0
        else:
            x_norm = torch.zeros_like(xs)

        if H > 1:
            y_norm = 2.0 * ys / (H - 1) - 1.0
        else:
            y_norm = torch.zeros_like(ys)

        ones = torch.ones_like(x_norm)

        pts = torch.stack(
            [
                x_norm,
                y_norm,
                ones,
            ],
            dim=0,
        ).reshape(3, -1)

        base_pts = M @ pts

        base_x = base_pts[0].reshape(H, W)
        base_y = base_pts[1].reshape(H, W)

        valid = (
            (base_x >= -1.0)
            & (base_x <= 1.0)
            & (base_y >= -1.0)
            & (base_y <= 1.0)
        )

        return valid.unsqueeze(0).to(dtype)






# if __name__ == "__main__":
#     affinepseudo = AffinePseudoVideoDataset()

#     image_pair = cv2.imread("/mnt/liudawei/dataset/DarkCircle/clean_data/EyeDarkBags_Internet/train_align/eye_darks_bags_internet_1.jpg")
#     image_pair = cv2.cvtColor(image_pair, cv2.COLOR_BGR2RGB)
#     h, w, _ = image_pair.shape

#     source, target = image_pair[:, w//2: w, :], image_pair[:, 0: w//2, :]
#     # numpy [H,W,C] -> torch [C,H,W]
#     # uint8 [0,255] -> float32 [0,1]
#     source = torch.from_numpy(source.copy()).permute(2, 0, 1).float() / 255.0
#     target = torch.from_numpy(target.copy()).permute(2, 0, 1).float() / 255.0

#     result = affinepseudo(source, target)
#     import pdb;pdb.set_trace()
