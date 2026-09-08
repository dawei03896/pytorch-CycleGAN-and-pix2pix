"""Video-simulation dataset for training a temporally-stable skin-retouch model.

This dataset reuses the full face-alignment / paired-augmentation pipeline of
``data/eyebags_dataset.py`` (imported unchanged) and adds the pieces that are
specific to *video* training on top of it:

1. Per-frame video degradations applied to the *input* branch only (the GT
   branch ``B`` stays clean): motion blur, JPEG compression and sensor noise.
   These simulate the low-quality, frame-by-frame artifacts of a real camera
   stream so the image-trained model learns to ignore them.

2. A pseudo temporal frame pair ``(A, A2)`` aligned from two independently
   jittered five-point detections. Frame 2 may contain one or two large landmark
   outliers and also keeps the previous rigid/similarity motion simulation.
   The known geometric transform between the two frames is returned as
   ``temporal_theta`` (a 2x3 matrix ready for ``F.affine_grid`` with
   ``align_corners=True``) so the model can warp its output for frame-1 into
   frame-2 space and enforce a temporal-consistency loss.

3. All tensors (``A`` / ``A2`` / ``B`` / base / mask) are produced at the same
   spatial resolution as the model input and the predicted full-resolution flow.

The class only overrides ``__init__`` and ``__getitem__``; every helper
(``ffhq_face_alignment``, ``color_jitter_opencv``, ``make_dataset`` etc.) is
inherited from :class:`data.eyebags_dataset.AlignedDataset`, so the image
training code is left completely untouched.
"""

import os
import cv2
import copy
import random
import argparse
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as transforms

from data.eyebags_dataset import AlignedDataset

cv2.setNumThreads(0)

class AlignedVideoDataset(AlignedDataset):
    """Paired dataset that simulates video frames from static image pairs.

    Returned dict (per sample):
        A               (C, H, W)   input frame 1, normalized to [-1, 1]
        A2              (C, H, W)   input frame 2 (temporally moved), [-1, 1]
        B, B2           (C, H, W)   clean GT for frame 1/2, normalized to [-1, 1]
        A_b, B_b        (C, H, W)   frame-1 base images in [0, 1]
        A2_b, B2_b      (C, H, W)   frame-2 base images in [0, 1]
        M               (C, H, W)   mask in [0, 1]
        temporal_theta  (2, 3)      affine_grid theta mapping frame2 -> frame1
        A_paths, B_paths, ratio_mask, ratio_A
    """

    @staticmethod
    def modify_commandline_options(parser, is_train):
        """Add the video-simulation options (safe: also guarded by getattr)."""
        parser.add_argument('--output_scale', type=int, default=1,
                            help='deprecated compatibility option; only value 1 is supported')
        # temporal frame-pair (inter-frame motion)
        parser.add_argument('--video_temporal_prob', type=float, default=0.8,
                            help='prob. that frame2 has real inter-frame motion (else identity motion)')
        parser.add_argument('--video_max_rot', type=float, default=2.0,
                            help='max inter-frame rotation in degrees')
        parser.add_argument('--video_max_trans', type=float, default=0.02,
                            help='max inter-frame translation as a fraction of W/H')
        parser.add_argument('--video_max_scale', type=float, default=0.02,
                            help='max inter-frame scale deviation from 1.0')
        # five-point detector jitter and partial-occlusion failures
        parser.add_argument('--video_landmark_jitter_prob', type=float, default=0.8,
                            help='probability of small independent five-point detector jitter')
        parser.add_argument('--video_landmark_small_sigma', type=float, default=0.01,
                            help='normal jitter std relative to inter-eye distance')
        parser.add_argument('--video_landmark_outlier_prob', type=float, default=0.35,
                            help='probability that frame2 has partially occluded landmark outliers')
        parser.add_argument('--video_landmark_outlier_min', type=float, default=0.08,
                            help='minimum outlier displacement relative to inter-eye distance')
        parser.add_argument('--video_landmark_outlier_max', type=float, default=0.25,
                            help='maximum outlier displacement relative to inter-eye distance')
        parser.add_argument('--video_landmark_max_outliers', type=int, default=2,
                            help='maximum independently displaced landmarks in frame2')
        # per-frame degradations (input branch only)
        parser.add_argument('--video_blur_prob', type=float, default=0.3,
                            help='prob. of applying motion blur per frame')
        parser.add_argument('--video_blur_max_ksize', type=int, default=9,
                            help='max motion-blur kernel size (odd)')
        parser.add_argument('--video_jpeg_prob', type=float, default=0.4,
                            help='prob. of applying JPEG compression per frame')
        parser.add_argument('--video_jpeg_q_min', type=int, default=40,
                            help='min JPEG quality')
        parser.add_argument('--video_jpeg_q_max', type=int, default=85,
                            help='max JPEG quality')
        parser.add_argument('--video_noise_prob', type=float, default=0.3,
                            help='prob. of adding Gaussian sensor noise per frame')
        parser.add_argument('--video_noise_sigma', type=float, default=5.0,
                            help='max std (0-255) of the Gaussian sensor noise')
        # inter-frame photometric jitter on frame2 (auto-exposure / auto-white-balance flicker)
        parser.add_argument('--video_ae_prob', type=float, default=0.6,
                            help='prob. of applying inter-frame AE/AWB photometric jitter to frame2')
        parser.add_argument('--video_ae_brightness', type=float, default=0.06,
                            help='max additive brightness delta between frames, as a fraction of 255')
        parser.add_argument('--video_ae_contrast', type=float, default=0.06,
                            help='max multiplicative contrast delta between frames around the mean')
        parser.add_argument('--video_ae_gamma', type=float, default=0.08,
                            help='max gamma deviation from 1.0 between frames')
        parser.add_argument('--video_awb_gain', type=float, default=0.04,
                            help='max per-channel (R/B) gain deviation from 1.0 between frames (white balance)')
        return parser

    def __init__(self, opt):
        super().__init__(opt)

        # The model predicts full-resolution flow, so every supervision tensor
        # must remain at the input resolution. Keep output_scale only to give
        # an actionable error to old training commands.
        self.output_scale = int(getattr(opt, 'output_scale', 1))
        if self.output_scale != 1:
            raise ValueError(
                f'output_scale={self.output_scale} is no longer supported; '
                'UNet_SkinRetouch_RepGhost outputs full-resolution flow, so use --output_scale 1.'
            )
        self.out_shape = self.train_shape

        # full-resolution, normalized input branch (A / A2 -> encoder)
        self.transform_input = transforms.Compose([
            transforms.Resize([self.train_shape[0], self.train_shape[1]]),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
        # GT / base / mask at the full model input/output resolution.
        self.transform_gt = transforms.Compose([
            transforms.Resize([self.out_shape[0], self.out_shape[1]]),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
        self.transform_base_out = transforms.Compose([
            transforms.Resize([self.out_shape[0], self.out_shape[1]]),
            transforms.ToTensor(),
        ])

        # --- video-simulation hyper-parameters (getattr keeps this usable even
        #     when the training options do not declare the new flags) ---
        self.video_temporal_prob = float(getattr(opt, 'video_temporal_prob', 0.8))
        self.video_max_rot = float(getattr(opt, 'video_max_rot', 2.0))
        self.video_max_trans = float(getattr(opt, 'video_max_trans', 0.02))
        self.video_max_scale = float(getattr(opt, 'video_max_scale', 0.02))
        self.video_landmark_jitter_prob = float(getattr(opt, 'video_landmark_jitter_prob', 0.8))
        self.video_landmark_small_sigma = float(getattr(opt, 'video_landmark_small_sigma', 0.01))
        self.video_landmark_outlier_prob = float(getattr(opt, 'video_landmark_outlier_prob', 0.35))
        self.video_landmark_outlier_min = float(getattr(opt, 'video_landmark_outlier_min', 0.08))
        self.video_landmark_outlier_max = float(getattr(opt, 'video_landmark_outlier_max', 0.25))
        self.video_landmark_max_outliers = max(1, int(getattr(opt, 'video_landmark_max_outliers', 2)))
        self.video_blur_prob = float(getattr(opt, 'video_blur_prob', 0.3))
        self.video_blur_max_ksize = int(getattr(opt, 'video_blur_max_ksize', 9))
        self.video_jpeg_prob = float(getattr(opt, 'video_jpeg_prob', 0.4))
        self.video_jpeg_q_min = int(getattr(opt, 'video_jpeg_q_min', 40))
        self.video_jpeg_q_max = int(getattr(opt, 'video_jpeg_q_max', 85))
        self.video_noise_prob = float(getattr(opt, 'video_noise_prob', 0.3))
        self.video_noise_sigma = float(getattr(opt, 'video_noise_sigma', 5.0))
        self.video_ae_prob = float(getattr(opt, 'video_ae_prob', 0.6))
        self.video_ae_brightness = float(getattr(opt, 'video_ae_brightness', 0.06))
        self.video_ae_contrast = float(getattr(opt, 'video_ae_contrast', 0.06))
        self.video_ae_gamma = float(getattr(opt, 'video_ae_gamma', 0.08))
        self.video_awb_gain = float(getattr(opt, 'video_awb_gain', 0.04))

    # ------------------------------------------------------------------ #
    # per-frame video degradations (applied to the input branch only)     #
    # ------------------------------------------------------------------ #
    def _apply_motion_blur(self, img_bgr):
        ksize = random.choice([k for k in range(3, self.video_blur_max_ksize + 1, 2)])
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        angle = random.uniform(0, 180)
        # draw a line through the kernel center -> directional (motion) blur
        center = ksize // 2
        rad = np.deg2rad(angle)
        dx, dy = np.cos(rad), np.sin(rad)
        for t in np.linspace(-center, center, ksize * 2):
            x = int(round(center + dx * t))
            y = int(round(center + dy * t))
            if 0 <= x < ksize and 0 <= y < ksize:
                kernel[y, x] = 1.0
        s = kernel.sum()
        if s <= 0:
            return img_bgr
        kernel /= s
        return cv2.filter2D(img_bgr, -1, kernel)

    def _apply_jpeg(self, img_bgr):
        quality = random.randint(self.video_jpeg_q_min, self.video_jpeg_q_max)
        ok, enc = cv2.imencode('.jpg', img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return img_bgr
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)

    def _apply_gauss_noise(self, img_bgr):
        sigma = random.uniform(1.0, self.video_noise_sigma)
        noise = np.random.randn(*img_bgr.shape).astype(np.float32) * sigma
        out = img_bgr.astype(np.float32) + noise
        return np.clip(out, 0, 255).astype(np.uint8)

    def _apply_video_degradation(self, img_bgr):
        """Randomly compose the per-frame artifacts of a camera stream."""
        out = img_bgr
        if random.random() < self.video_blur_prob:
            out = self._apply_motion_blur(out)
        if random.random() < self.video_noise_prob:
            out = self._apply_gauss_noise(out)
        # JPEG last so its block artifacts sit on top of noise/blur
        if random.random() < self.video_jpeg_prob:
            out = self._apply_jpeg(out)
        return out

    def _sample_interframe_photometric(self):
        """Sample once so frame2 input and clean GT receive identical AE/AWB."""
        return {
            "contrast": 1.0 + random.uniform(-self.video_ae_contrast, self.video_ae_contrast),
            "brightness": random.uniform(-self.video_ae_brightness, self.video_ae_brightness) * 255.0,
            "gain_b": 1.0 + random.uniform(-self.video_awb_gain, self.video_awb_gain),
            "gain_r": 1.0 + random.uniform(-self.video_awb_gain, self.video_awb_gain),
            "gamma": 1.0 + random.uniform(-self.video_ae_gamma, self.video_ae_gamma),
        }

    def _apply_interframe_photometric(self, img_bgr, params=None):
        """Apply one shared auto-exposure/white-balance drift to frame2."""
        params = params or self._sample_interframe_photometric()
        out = img_bgr.astype(np.float32)
        if self.video_ae_contrast > 0:
            mean = out.mean()
            out = (out - mean) * params["contrast"] + mean
        if self.video_ae_brightness > 0:
            out += params["brightness"]
        if self.video_awb_gain > 0:
            out[..., 0] *= params["gain_b"]
            out[..., 2] *= params["gain_r"]
        out = np.clip(out, 0, 255)
        if self.video_ae_gamma > 0:
            out = np.power(out / 255.0, params["gamma"]) * 255.0
        return np.clip(out, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------ #
    # temporal (inter-frame) motion                                       #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _to_homogeneous(m):
        return np.vstack([np.asarray(m, dtype=np.float64), [0.0, 0.0, 1.0]])

    def _jitter_landmarks(self, landmarks, image_shape, add_outliers=False):
        """Simulate normal detector jitter and partial-occlusion failures."""
        points = np.asarray(landmarks, dtype=np.float32).copy()
        eye_distance = max(float(np.linalg.norm(points[1] - points[0])), 1.0)
        sigma = self.video_landmark_small_sigma * eye_distance
        if random.random() < self.video_landmark_jitter_prob and sigma > 0:
            points += np.random.normal(0.0, sigma, points.shape).astype(np.float32)

        if add_outliers and random.random() < self.video_landmark_outlier_prob:
            # The current FFHQ crop uses eyes/mouth corners. The nose (index 2)
            # still receives small jitter but cannot affect this particular aligner.
            active_indices = [0, 1, 3, 4]
            count = random.randint(1, min(self.video_landmark_max_outliers, len(active_indices)))
            for point_index in random.sample(active_indices, count):
                magnitude = random.uniform(
                    self.video_landmark_outlier_min, self.video_landmark_outlier_max
                ) * eye_distance
                angle = random.uniform(0.0, 2.0 * np.pi)
                points[point_index] += magnitude * np.array(
                    [np.cos(angle), np.sin(angle)], dtype=np.float32
                )

        h, w = image_shape[:2]
        points[:, 0] = np.clip(points[:, 0], 0.0, max(w - 1.0, 0.0))
        points[:, 1] = np.clip(points[:, 1], 0.0, max(h - 1.0, 0.0))
        return points

    def _sample_temporal_params(self):
        if random.random() >= self.video_temporal_prob:
            return 0.0, 1.0, 0.0, 0.0  # identity motion (frame2 == frame1 geometry)
        angle = random.uniform(-self.video_max_rot, self.video_max_rot)
        scale = 1.0 + random.uniform(-self.video_max_scale, self.video_max_scale)
        tx = random.uniform(-self.video_max_trans, self.video_max_trans)
        ty = random.uniform(-self.video_max_trans, self.video_max_trans)
        return angle, scale, tx, ty

    @staticmethod
    def _build_pixel_affine(h, w, angle, scale, tx_frac, ty_frac):
        """2x3 pixel affine mapping frame1 -> frame2 (rotate about the center)."""
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        m[0, 2] += tx_frac * w
        m[1, 2] += ty_frac * h
        return m

    @staticmethod
    def _pixel_affine_to_theta(m, h, w):
        """Convert a pixel-space affine that maps target->source pixels into the
        normalized 2x3 ``theta`` expected by ``F.affine_grid(align_corners=True)``.
        """
        a, b, c = m[0, 0], m[0, 1], m[0, 2]
        d, e, f = m[1, 0], m[1, 1], m[1, 2]
        dx = (w - 1) / 2.0
        dy = (h - 1) / 2.0
        theta = np.array([
            [a,            b * dy / dx, (a * dx + b * dy + c - dx) / dx],
            [d * dx / dy,  e,           (d * dx + e * dy + f - dy) / dy],
        ], dtype=np.float32)
        return theta

    def _apply_temporal_motion(self, frame2_bgr, target_to_source):
        """Add the existing rigid motion and compose its frame2-to-frame1 map."""
        h, w = frame2_bgr.shape[:2]
        angle, scale, tx, ty = self._sample_temporal_params()
        m_full = self._build_pixel_affine(h, w, angle, scale, tx, ty)
        frame2_bgr = cv2.warpAffine(
            frame2_bgr, m_full, (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT,
        )
        composed = target_to_source @ np.linalg.inv(self._to_homogeneous(m_full))
        return frame2_bgr, composed, m_full

    @staticmethod
    def _warp_aligned(img_rgb, matrix, out_size):
        return cv2.warpAffine(
            img_rgb, matrix, out_size, flags=cv2.INTER_AREA,
            borderMode=cv2.BORDER_CONSTANT,
        )

    # ------------------------------------------------------------------ #
    def __getitem__(self, index):
        AB_path = self.AB_paths[index]
        AB_dir, AB_name = os.path.split(AB_path)
        AB_name_pre, AB_name_post = os.path.splitext(AB_name)
        if 'CelebAHQ_' in AB_path:
            A_name = AB_name_pre.split('_')[1] + AB_name_post
        elif 'ID_Photo_V2' in AB_path:
            AB_name_pre = AB_name_pre.replace('ID_Photo_V2_', '')
            A_name = str('_').join(AB_name_pre.split('_')[0:-1]) + AB_name_post
        elif 'PR_Photo' in AB_path:
            AB_name_pre = AB_name_pre.replace('PR_Photo_', '')
            A_name = str('_').join(AB_name_pre.split('_')[0:-1]) + AB_name_post
        else:
            A_name = AB_name

        if random.random() > 0.5:
            AB = Image.open(AB_path).convert('RGB')
        else:
            AB = cv2.imread(AB_path, cv2.IMREAD_COLOR)
            AB = Image.fromarray(cv2.cvtColor(AB.astype(np.uint8), cv2.COLOR_BGR2RGB))

        # shared photometric jitter on the whole strip (same for A and B)
        AB = cv2.cvtColor(np.asarray(copy.deepcopy(AB)), cv2.COLOR_RGB2BGR)
        if 0.5 < random.random() < 0.75:
            AB = self.color_jitter_opencv(AB)
        elif 0.75 <= random.random() < 1.0:
            AB = self.color_jitter_opencv(AB, brightness=0.4, contrast=0.15, saturation=0.3)
        AB = Image.fromarray(cv2.cvtColor(AB.astype(np.uint8), cv2.COLOR_BGR2RGB))

        w, h = AB.size
        A_name_pre, A_name_post = os.path.splitext(A_name)
        face_points = self.face_bboxes[A_name]
        face_landmarks = np.array(face_points[4:]).astype(np.int32).reshape(-1, 2)

        # split the strip into GT (B) and source (A)
        ratio_mask_2 = ratio_A_2 = 1.0
        w2 = int(w / 2)
        B = AB.crop((0, 0, w2, h))
        A = AB.crop((w2, 0, w, h))

        # shared lightness jitter in LAB (same ratio for A and B)
        A = cv2.cvtColor(np.asarray(copy.deepcopy(A)), cv2.COLOR_RGB2BGR)
        B = cv2.cvtColor(np.asarray(copy.deepcopy(B)), cv2.COLOR_RGB2BGR)
        A_LAB, B_LAB = cv2.cvtColor(A, cv2.COLOR_BGR2LAB), cv2.cvtColor(B, cv2.COLOR_BGR2LAB)
        ratio = random.choice(list(np.array(range(80, 120, 1)) / 100))
        A_LAB[:, :, 0] = np.clip(A_LAB[:, :, 0] * ratio, 0, 255)
        B_LAB[:, :, 0] = np.clip(B_LAB[:, :, 0] * ratio, 0, 255)
        A = cv2.cvtColor(A_LAB.astype(np.uint8), cv2.COLOR_LAB2BGR)
        B = cv2.cvtColor(B_LAB.astype(np.uint8), cv2.COLOR_LAB2BGR)
        A = Image.fromarray(cv2.cvtColor(A.astype(np.uint8), cv2.COLOR_BGR2RGB))
        B = Image.fromarray(cv2.cvtColor(B.astype(np.uint8), cv2.COLOR_BGR2RGB))

        # --- Two alignments from independently jittered five-point detections ---
        if AB_name in self.full_profile_files:
            pad_min, pad_max = 75, 100
        elif AB_name in self.profile_files:
            pad_min, pad_max = 85, 105
        else:
            pad_min, pad_max = 90, 105

        A_rgb, B_rgb = np.asarray(A), np.asarray(B)
        align_ratio = random.choice(list(np.array(range(pad_min, pad_max, 2)) / 100))
        landmarks1 = self._jitter_landmarks(face_landmarks, A_rgb.shape, add_outliers=False)
        landmarks2 = self._jitter_landmarks(face_landmarks, A_rgb.shape, add_outliers=True)
        quad_ref = self.ffhq_face_alignment(face_landmarks, pad_min, pad_max, ratio=align_ratio)
        quad1 = self.ffhq_face_alignment(landmarks1, pad_min, pad_max, ratio=align_ratio)
        quad2 = self.ffhq_face_alignment(landmarks2, pad_min, pad_max, ratio=align_ratio)

        eye_h = max(2, int(np.linalg.norm(quad_ref[0] - quad_ref[1])))
        eye_w = max(2, int(np.linalg.norm(quad_ref[0] - quad_ref[3])))
        eye_quad = np.array([
            [0, 0], [0, eye_h - 1],
            [eye_w - 1, eye_h - 1], [eye_w - 1, 0],
        ], dtype=np.float32)
        matrix1 = cv2.getAffineTransform(quad1[:3].astype(np.float32), eye_quad[:3])
        matrix2 = cv2.getAffineTransform(quad2[:3].astype(np.float32), eye_quad[:3])
        out_size = (eye_w, eye_h)

        frame1_rgb = self._warp_aligned(A_rgb, matrix1, out_size)
        target1_rgb = self._warp_aligned(B_rgb, matrix1, out_size)
        frame2_rgb = self._warp_aligned(A_rgb, matrix2, out_size)
        target2_rgb = self._warp_aligned(B_rgb, matrix2, out_size)
        # For a point p in the final frame2, this matrix returns the matching
        # point in frame1. It is exactly what grid_sample/affine_grid require.
        target_to_source = self._to_homogeneous(matrix1) @ np.linalg.inv(
            self._to_homogeneous(matrix2)
        )

        # Preserve the original shared flip/profile-rotation augmentation and
        # conjugate the known inter-frame map by the same post transform.
        if random.random() > 0.5:
            frame1_rgb = cv2.flip(frame1_rgb, 1)
            target1_rgb = cv2.flip(target1_rgb, 1)
            frame2_rgb = cv2.flip(frame2_rgb, 1)
            target2_rgb = cv2.flip(target2_rgb, 1)
            shared = np.array([[-1.0, 0.0, eye_w - 1.0],
                               [0.0, 1.0, 0.0],
                               [0.0, 0.0, 1.0]], dtype=np.float64)
            target_to_source = shared @ target_to_source @ np.linalg.inv(shared)

        shared_angle = None
        if AB_name in self.profile_files:
            shared_angle = random.uniform(-5, 5)
        elif AB_name in self.full_profile_files:
            shared_angle = random.uniform(-7.5, 7.5)
        if shared_angle is not None:
            rotate = cv2.getRotationMatrix2D(
                ((eye_w - 1) / 2.0, (eye_h - 1) / 2.0), shared_angle, 1.0
            )
            frame1_rgb = cv2.warpAffine(frame1_rgb, rotate, out_size,
                                             flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
            target1_rgb = cv2.warpAffine(target1_rgb, rotate, out_size,
                                              flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
            frame2_rgb = cv2.warpAffine(frame2_rgb, rotate, out_size,
                                             flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
            target2_rgb = cv2.warpAffine(target2_rgb, rotate, out_size,
                                              flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
            rotate_h = self._to_homogeneous(rotate)
            target_to_source = rotate_h @ target_to_source @ np.linalg.inv(rotate_h)

        # Keep the previous independent physical inter-frame motion. Apply the
        # identical transform to the clean second-frame target.
        frame1_bgr = cv2.cvtColor(frame1_rgb, cv2.COLOR_RGB2BGR)
        frame2_bgr = cv2.cvtColor(frame2_rgb, cv2.COLOR_RGB2BGR)
        target2_bgr = cv2.cvtColor(target2_rgb, cv2.COLOR_RGB2BGR)
        frame2_bgr, target_to_source, motion = self._apply_temporal_motion(
            frame2_bgr, target_to_source
        )
        target2_bgr = cv2.warpAffine(
            target2_bgr, motion, out_size, flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

        # Keep AE/AWB drift. Input and clean GT share its sampled parameters;
        # blur/noise/JPEG below remain independent and input-only.
        if random.random() < self.video_ae_prob:
            photo = self._sample_interframe_photometric()
            frame2_bgr = self._apply_interframe_photometric(frame2_bgr, photo)
            target2_bgr = self._apply_interframe_photometric(target2_bgr, photo)

        frame1_bgr = self._apply_video_degradation(frame1_bgr)
        frame2_bgr = self._apply_video_degradation(frame2_bgr)

        A_img = Image.fromarray(cv2.cvtColor(frame1_bgr, cv2.COLOR_BGR2RGB))
        A2_img = Image.fromarray(cv2.cvtColor(frame2_bgr, cv2.COLOR_BGR2RGB))
        B = Image.fromarray(target1_rgb.astype(np.uint8))
        B2 = Image.fromarray(cv2.cvtColor(target2_bgr, cv2.COLOR_BGR2RGB))
        M = Image.fromarray(np.zeros_like(target1_rgb, dtype=np.uint8))

        A_t = self.transform_input(A_img)
        A2_t = self.transform_input(A2_img)
        B_t = self.transform_gt(B)
        B2_t = self.transform_gt(B2)
        A_b = self.transform_base_out(A_img)
        A2_b = self.transform_base_out(A2_img)
        B_b = self.transform_base_out(B)
        B2_b = self.transform_base_out(B2)
        M_t = self.transform_base_out(M)

        temporal_theta = self._pixel_affine_to_theta(
            target_to_source[:2].astype(np.float32), eye_h, eye_w
        )
        temporal_theta_t = torch.from_numpy(temporal_theta)

        return {
            'A': A_t, 'B': B_t, 'B2': B2_t,
            'A_b': A_b, 'B_b': B_b,
            'A2': A2_t, 'A2_b': A2_b, 'B2_b': B2_b,
            'M': M_t,
            'temporal_theta': temporal_theta_t,
            'A_paths': AB_path, 'B_paths': AB_path,
            'ratio_mask': ratio_mask_2, 'ratio_A': ratio_A_2,
        }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', default=300, type=int)
    parser.add_argument('--dataroot', default='/mnt/liudawei/dataset/DarkCircle/clean_data/FFHQR', type=str)
    parser.add_argument('--phase', default='train_align_7_align', type=str)
    parser.add_argument('--max_dataset_size', type=int, default=float("inf"))
    parser.add_argument('--input_nc', type=int, default=3)
    parser.add_argument('--output_nc', type=int, default=3)
    parser.add_argument('--direction', type=str, default='BtoA')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoint')
    parser.add_argument('--output_scale', type=int, default=1)
    args = parser.parse_args()
    dataset = AlignedVideoDataset(args)
    sample = dataset[5]
    for k, v in sample.items():
        try:
            print(k, getattr(v, 'shape', v))
        except Exception:
            print(k, type(v))
