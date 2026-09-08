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
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
import torchvision.transforms as transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True  # prevent PIL from hanging on truncated JPEGs

from data.wrinkles_dataset import AlignedDataset
from data.AffinePseudoVideoDataset import AffinePseudoVideoDataset
import torchvision.transforms.functional as TF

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
        parser.add_argument('--video_num_frames', type=int, default=6,
                            help='number of frames in each affine pseudo-video')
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
        # simulate part of the face falling outside the camera frame
        parser.add_argument('--video_edge_occlusion_prob', type=float, default=0.15,
                            help='prob. of blacking out a straight band at one edge of the aligned crop, '
                                 'simulating part of the face being outside the camera frame')
        parser.add_argument('--video_edge_occlusion_min_ratio', type=float, default=0.05,
                            help='min occluded band width/height as a fraction of the aligned crop size')
        parser.add_argument('--video_edge_occlusion_max_ratio', type=float, default=0.35,
                            help='max occluded band width/height as a fraction of the aligned crop size')
        parser.add_argument('--video_edge_occlusion_triangle_prob', type=float, default=0.4,
                            help='given an occlusion triggers, prob. it is a corner triangle '
                                 '(angled frame cut) instead of a straight edge band')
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
        
        # self.align_shape = (192, 352)
        self.out_shape = self.train_shape

        # full-resolution, normalized input branch (A / A2 -> encoder)
        self.transform_input = transforms.Compose([
            transforms.Resize([self.out_shape[0], self.out_shape[1]]),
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
        self.video_num_frames = max(2, int(getattr(opt, 'video_num_frames', 6)))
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
        self.video_edge_occlusion_prob = float(getattr(opt, 'video_edge_occlusion_prob', 0.15))
        self.video_edge_occlusion_min_ratio = float(getattr(opt, 'video_edge_occlusion_min_ratio', 0.05))
        self.video_edge_occlusion_max_ratio = float(getattr(opt, 'video_edge_occlusion_max_ratio', 0.35))
        self.video_edge_occlusion_triangle_prob = float(getattr(opt, 'video_edge_occlusion_triangle_prob', 0.4))

        # Filter out oversized images at init time so workers never encounter them.
        # Decoding a 16384-wide JPEG inside a DataLoader worker peaks at ~800 MB RAM;
        # with 12 concurrent workers this causes OOM / swap → DataLoader timeout.

        with open('/data/liudawei/dataset/SkinRetouch/highres_images.txt', 'r', encoding='utf-8') as f:
            highres_images = [line.strip() for line in f]

        _MAX_STRIP_W, _MAX_STRIP_H = 4096, 2048  # 2× the standard 2048×1024
        _before = len(self.AB_paths)
        _kept = []
        for _p in self.AB_paths:
            try:
                from PIL import Image as _PIL
                # with _PIL.open(_p) as _im:
                #     _w, _h = _im.size
                AB_name = Path(_p).name
                # if _w > _MAX_STRIP_W or _h > _MAX_STRIP_H:
                if AB_name in highres_images:
                    # print(f"[wrinkle_dataset_video] skipping oversized image "
                    #       f"({_w}×{_h}): {_p}", flush=True)
                    pass
                else:
                    _kept.append(_p)
            except Exception:
                _kept.append(_p)  # keep on read error; let __getitem__ handle it
        self.AB_paths = _kept
        if len(self.AB_paths) < _before:
            print(f"[wrinkle_dataset_video] filtered {_before - len(self.AB_paths)} "
                  f"oversized images; {len(self.AB_paths)} remain.", flush=True)

    def _apply_paired_video_augmentation(self, a_bgr, b_bgr):
        """Apply identical sampled appearance augmentation to a paired A/B image."""
        if random.random() < self.video_ae_prob:
            params = self._sample_interframe_photometric()
            a_bgr = self._apply_interframe_photometric(a_bgr, params)
            b_bgr = self._apply_interframe_photometric(b_bgr, params)

        # Restore both RNG states before B so blur kernel, noise realization and
        # JPEG quality are exactly the same for the paired supervision target.
        py_state, np_state = random.getstate(), np.random.get_state()
        a_bgr = self._apply_video_degradation(a_bgr)
        random.setstate(py_state)
        np.random.set_state(np_state)
        b_bgr = self._apply_video_degradation(b_bgr)
        return a_bgr, b_bgr

    def _apply_edge_occlusion(self, a_rgb, b_rgb):
        """Simulate part of the face falling outside the camera frame.

        Zeros a region touching one edge of the already-aligned crop,
        identically in A and B: the camera genuinely captured nothing there, so
        the GT has nothing there either. Without this, the model never sees a
        real black-frame-edge / clean-output pair during training and instead
        hallucinates retouch noise along the edge (see the frame-edge screenshot
        that motivated this augmentation).

        Two shapes, matching how a rectangular camera frame actually clips a
        face: a straight band (frame edge roughly parallel to the crop edge)
        and a corner triangle (frame edge cuts across at an angle, common when
        the phone is tilted).
        """
        if random.random() >= self.video_edge_occlusion_prob:
            return a_rgb, b_rgb
        h, w = a_rgb.shape[:2]
        a_rgb, b_rgb = a_rgb.copy(), b_rgb.copy()
        if random.random() < self.video_edge_occlusion_triangle_prob:
            self._occlude_corner_triangle(a_rgb, b_rgb, h, w)
        else:
            self._occlude_edge_band(a_rgb, b_rgb, h, w)
        return a_rgb, b_rgb

    def _occlude_edge_band(self, a_rgb, b_rgb, h, w):
        """Zero a straight band touching one randomly chosen edge, in place."""
        ratio = random.uniform(self.video_edge_occlusion_min_ratio, self.video_edge_occlusion_max_ratio)
        edge = random.choice(('left', 'right', 'top', 'bottom'))
        if edge in ('left', 'right'):
            cut = min(w - 1, max(1, int(round(w * ratio))))
            sl = (slice(None), slice(0, cut)) if edge == 'left' else (slice(None), slice(w - cut, w))
        else:
            cut = min(h - 1, max(1, int(round(h * ratio))))
            sl = (slice(0, cut), slice(None)) if edge == 'top' else (slice(h - cut, h), slice(None))
        a_rgb[sl] = 0
        b_rgb[sl] = 0

    def _occlude_corner_triangle(self, a_rgb, b_rgb, h, w):
        """Zero a right triangle at one randomly chosen corner, in place.

        The two legs run along the crop's own edges (independent random
        lengths, so the diagonal hypotenuse can be shallow or steep) and the
        same triangle is filled into both A and B.
        """
        corner = random.choice(('tl', 'tr', 'bl', 'br'))
        leg_w = min(w - 1, max(1, int(round(w * random.uniform(
            self.video_edge_occlusion_min_ratio * 1.5, self.video_edge_occlusion_max_ratio * 1.5)))))
        leg_h = min(h - 1, max(1, int(round(h * random.uniform(
            self.video_edge_occlusion_min_ratio * 1.5, self.video_edge_occlusion_max_ratio * 1.5)))))
        if corner == 'tl':
            pts = [(0, 0), (leg_w, 0), (0, leg_h)]
        elif corner == 'tr':
            pts = [(w - 1, 0), (w - 1 - leg_w, 0), (w - 1, leg_h)]
        elif corner == 'bl':
            pts = [(0, h - 1), (leg_w, h - 1), (0, h - 1 - leg_h)]
        else:
            pts = [(w - 1, h - 1), (w - 1 - leg_w, h - 1), (w - 1, h - 1 - leg_h)]
        poly = np.array([pts], dtype=np.int32)
        cv2.fillPoly(a_rgb, poly, (0, 0, 0))
        cv2.fillPoly(b_rgb, poly, (0, 0, 0))

    # ------------------------------------------------------------------ #
    # per-frame video degradations (applied to the input branch only)    #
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

    # WFLW 98-point indices actually consumed by ffhq_face_alignment
    # (left-eye corners 60/64, right-eye corners 68/72, nose lower 55-59).
    # MUST stay in sync with wrinkles_dataset.AlignedDataset.ffhq_face_alignment.
    _WFLW98_LEFT_EYE = (60, 64)
    _WFLW98_RIGHT_EYE = (68, 72)
    _WFLW98_ALIGN_INDICES = (55, 56, 57, 58, 59, 60, 64, 68, 72)

    def _landmark_scheme(self, points):
        """Return (eye_distance, active_indices) adapted to the landmark count.

        - 5-point [left_eye, right_eye, nose, left_mouth, right_mouth]:
              eye_distance = ‖pt1 - pt0‖, outlier targets = eyes + mouth corners.
        - WFLW 98-point (>=73 pts, ffhq_face_alignment reads up to index 72):
              eye_distance from the true eye centers; outlier targets are exactly
              the points ffhq_face_alignment uses, so occlusion jitter actually
              perturbs the alignment.
        """
        n = points.shape[0]
        if n >= 73:  # WFLW 98-point
            left_eye = points[list(self._WFLW98_LEFT_EYE)].mean(axis=0)
            right_eye = points[list(self._WFLW98_RIGHT_EYE)].mean(axis=0)
            eye_distance = float(np.linalg.norm(right_eye - left_eye))
            active = [i for i in self._WFLW98_ALIGN_INDICES if i < n]
        else:        # 5-point (also the safe default)
            eye_distance = float(np.linalg.norm(points[1] - points[0])) if n >= 2 else 0.0
            active = [i for i in (0, 1, 3, 4) if i < n]
        return max(eye_distance, 1.0), active

    def _jitter_landmarks(self, landmarks, image_shape, add_outliers=False):
        """Simulate normal detector jitter and partial-occlusion failures.

        Auto-adapts to 5-point or WFLW 98-point input (see _landmark_scheme).
        """
        points = np.asarray(landmarks, dtype=np.float32).copy()
        eye_distance, active_indices = self._landmark_scheme(points)

        sigma = self.video_landmark_small_sigma * eye_distance
        if random.random() < self.video_landmark_jitter_prob and sigma > 0:
            points += np.random.normal(0.0, sigma, points.shape).astype(np.float32)

        # Outlier / partial-occlusion jitter: restrict to the points that the
        # aligner actually reads, so it has a real effect on the crop.
        if add_outliers and active_indices and random.random() < self.video_landmark_outlier_prob:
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
            _bgr = cv2.imread(AB_path, cv2.IMREAD_COLOR)
            if _bgr is None:
                AB = Image.open(AB_path).convert('RGB')
            else:
                AB = Image.fromarray(cv2.cvtColor(_bgr.astype(np.uint8), cv2.COLOR_BGR2RGB))

        # shared photometric jitter on the whole strip (same for A and B)
        AB = cv2.cvtColor(np.asarray(copy.deepcopy(AB)), cv2.COLOR_RGB2BGR)
        if 0.5 < random.random() < 0.75:
            AB = self.color_jitter_opencv(AB)
        elif 0.75 <= random.random() < 1.0:
            AB = self.color_jitter_opencv(AB, brightness=0.4, contrast=0.15, saturation=0.3)
        AB = Image.fromarray(cv2.cvtColor(AB.astype(np.uint8), cv2.COLOR_BGR2RGB))

        w, h = AB.size
        A_name_pre, A_name_post = os.path.splitext(A_name)
        if A_name not in self.face_bboxes:
            raise KeyError(
                f"[wrinkle_dataset_video] A_name={A_name!r} not found in face_bboxes "
                f"(AB_path={AB_path!r}). Check that the CSV covers all training images."
            )
        # split the strip into GT (B) and source (A) — w2 needed by _jitter_landmarks below
        w2 = int(w / 2)
        face_points = self.face_bboxes[A_name]
        face_bboxes = np.array(face_points[:4]).astype(np.float32).astype(np.int32).reshape(1, -1)
        face_landmarks = np.array(face_points[4:]).astype(np.float32).astype(np.int32).reshape(-1, 2)
        face_landmarks = self._jitter_landmarks(
            face_landmarks, (h, w2), add_outliers=True  # w2: A-image width, not full strip
        )

        # print("face_landmarks shape: {}".format(face_landmarks.shape))

        ratio_mask_2 = ratio_A_2 = 1.0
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

        if AB_name in self.full_profile_files:
            pad_min, pad_max = 75, 100
        elif AB_name in self.profile_files:
            pad_min, pad_max = 90, 120
        else:
            pad_min, pad_max = 90, 130

        self.quad = self.ffhq_face_alignment(face_landmarks, face_bboxes, pad_min, pad_max)
        eye_h = int(np.sqrt(np.sum((self.quad[0] - self.quad[1])**2)))
        eye_w = int(np.sqrt(np.sum((self.quad[0] - self.quad[3])**2)))
        # Safety cap: degenerate landmarks can produce a huge quad and cause OOM / hang.
        # With the jitter clip fix (w2 bounds), legitimate eye_h peaks at ~3000px for
        # a 1024-wide A-image; cap at 4000 to catch only truly degenerate quads.
        _max_eye = 4000
        if eye_h > _max_eye or eye_w > _max_eye:
            import sys, os as _os
            _rank = _os.environ.get('LOCAL_RANK', '?')
            print(
                f"[wrinkle_dataset_video rank={_rank}] WARNING: eye_h={eye_h} eye_w={eye_w} "
                f"exceeds cap {_max_eye}; clamping. index={index} path={AB_path}",
                flush=True, file=sys.stderr,
            )
            eye_h = min(eye_h, _max_eye)
            eye_w = min(eye_w, _max_eye)
        self.eye_quad = np.array([
            [0, 0],                     # 左上角
            [0, eye_h - 1],             # 左下角
            [eye_w - 1, eye_h - 1],     # 右下角
            [eye_w - 1, 0]              # 右上角
        ], dtype=np.float32)

        matrix = cv2.getAffineTransform(src=self.quad[0:3, :].astype(np.float32), dst=self.eye_quad[0:3, :])
        
        A, B = np.array(A), np.array(B)
        A = cv2.warpAffine(
            A,
            matrix,
            (eye_w, eye_h),
            None,
            flags=cv2.INTER_AREA,
            borderMode=cv2.BORDER_CONSTANT,
        )

        B = cv2.warpAffine(
            B,
            matrix,
            (eye_w, eye_h),
            None,
            flags=cv2.INTER_AREA,
            borderMode=cv2.BORDER_CONSTANT,
        )

        # All appearance augmentations are sampled once and applied identically
        # to the paired images before pseudo-video geometry is generated.
        A_bgr = cv2.cvtColor(A, cv2.COLOR_RGB2BGR)
        B_bgr = cv2.cvtColor(B, cv2.COLOR_RGB2BGR)
        A_bgr, B_bgr = self._apply_paired_video_augmentation(A_bgr, B_bgr)
        A = cv2.cvtColor(A_bgr, cv2.COLOR_BGR2RGB)
        B = cv2.cvtColor(B_bgr, cv2.COLOR_BGR2RGB)
        A, B = self._apply_edge_occlusion(A, B)
        M = Image.fromarray(np.zeros_like(A))

        if random.random() < self.video_temporal_prob:
            max_translate = (self.video_max_trans * eye_w, self.video_max_trans * eye_h)
            max_rotate, max_scale = self.video_max_rot, self.video_max_scale
        else:
            max_translate, max_rotate, max_scale = (0.0, 0.0), 0.0, 0.0
        affinepseudo = AffinePseudoVideoDataset(
            num_frames=self.video_num_frames, max_translate=max_translate,
            max_rotate=max_rotate, max_scale=max_scale)
        result = affinepseudo(A, B)

        A_b = result['source_seq'].clone()
        A_t = (result['source_seq'] - 0.5) / 0.5
        B_b = result['target_seq'].clone()
        B_t = (result['target_seq'] - 0.5) / 0.5
        M_b = result['masks']
        M_t = self.transform_params_base(M)
        F_b = result['flows']

        src_h, src_w = A_b.shape[-2:]
        out_h, out_w = self.out_shape
        resize_size = (out_h, out_w)
        A_b = F.interpolate(A_b, size=resize_size, mode="bilinear", align_corners=False)
        A_t = F.interpolate(A_t, size=resize_size, mode="bilinear", align_corners=False)
        B_b = F.interpolate(B_b, size=resize_size, mode="bilinear", align_corners=False)
        B_t = F.interpolate(B_t, size=resize_size, mode="bilinear", align_corners=False)
        M_b = F.interpolate(M_b, size=resize_size, mode="nearest")
        M_t = self.transform_params_base(M)
        F_b = F.interpolate(F_b, size=resize_size, mode="bilinear", align_corners=True)
        F_b[:, 0] *= (out_w - 1) / max(src_w - 1, 1)
        F_b[:, 1] *= (out_h - 1) / max(src_h - 1, 1)
        # print("A_b: {}, A_t: {}, B_b: {}, B_t: {}, M_b: {}, M_t: {}, F_b: {}".format(
        #     A_b.shape, A_t.shape, B_b.shape, B_t.shape, M_b.shape, M_t.shape, F_b.shape
        # ))

        '''
        A = Image.fromarray(A.astype(np.uint8)) 
        B = Image.fromarray(B.astype(np.uint8))
        M = Image.fromarray(M)

        if random.random() > 0.5:
            A = A.transpose(Image.FLIP_LEFT_RIGHT)
            B = B.transpose(Image.FLIP_LEFT_RIGHT)
            M = M.transpose(Image.FLIP_LEFT_RIGHT)

        if AB_name in self.profile_files:
            angle = random.uniform(-5, 5)
            A = A.rotate(angle, expand=False, resample=Image.BICUBIC, fillcolor=(0, 0, 0))
            B = B.rotate(angle, expand=False, resample=Image.BICUBIC, fillcolor=(0, 0, 0))
        elif AB_name in self.full_profile_files:
            angle = random.uniform(-7.5, 7.5)
            A = A.rotate(angle, expand=False, resample=Image.BICUBIC, fillcolor=(0, 0, 0))
            B = B.rotate(angle, expand=False, resample=Image.BICUBIC, fillcolor=(0, 0, 0))
        else:
            pass

        A_t = self.transform_params_AB(A)
        B_t = self.transform_params_AB(B)
        A_b = self.transform_params_base(A)
        B_b = self.transform_params_base(B)
        M_t = self.transform_params_base(M)

        A_t_list, B_t_list, A_b_list, B_b_list = [], [], [], []
        for i in range(self.frame_num-1):
            position = [random.randint(0, self.align_shape[0] - self.train_shape[0]), 
                        random.randint(0, self.align_shape[1] - self.train_shape[1])]
            sub_A_t = TF.crop(A_t, position[0], position[1], self.train_shape[0], self.train_shape[1])
            sub_B_t = TF.crop(B_t, position[0], position[1], self.train_shape[0], self.train_shape[1])
            sub_A_b = TF.crop(A_b, position[0], position[1], self.train_shape[0], self.train_shape[1])
            sub_B_b = TF.crop(B_b, position[0], position[1], self.train_shape[0], self.train_shape[1])

            A_t_list.append(sub_A_t)
            B_t_list.append(sub_B_t)
            A_b_list.append(sub_A_b)
            B_b_list.append(sub_B_b)
        '''

        return {
            'A': A_t, 'B': B_t,
            'A_b': A_b, 'B_b': B_b,
            'M_b': M_b, 'M': M_t,
            'F_b': F_b,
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
