"""
测试 simulate_face_detection_crop 中各增强方式的效果，
可视化增强后的图片、人脸关键点和检测框，保存为拼图。

用法:
    python test_simulate_face_detection.py \
        --image_path <AB拼接图路径> \
        --csv_path <train_align_v3.csv路径> \
        --output_dir ./test_augment_results
"""
import os
import sys
import csv
import copy
import random
import argparse
import cv2
import numpy as np
from PIL import Image


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.aligned_dataset import AlignedDataset

# 加载遮挡素材路径
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
AUGMENT_IMAGE_DIR = os.path.join(PROJECT_ROOT, 'augment_image')
AUGMENT_HAND_IMAGE_DIR = os.path.join(PROJECT_ROOT, 'augment_hand_image')
AUGMENT_IMAGE_PATHS = sorted([
    os.path.join(AUGMENT_IMAGE_DIR, f)
    for f in os.listdir(AUGMENT_IMAGE_DIR)
    if f.lower().endswith(('.png', '.jpg', '.jpeg'))
]) if os.path.isdir(AUGMENT_IMAGE_DIR) else []
AUGMENT_HAND_IMAGE_PATHS = sorted([
    os.path.join(AUGMENT_HAND_IMAGE_DIR, f)
    for f in os.listdir(AUGMENT_HAND_IMAGE_DIR)
    if f.lower().endswith(('.png', '.jpg', '.jpeg'))
]) if os.path.isdir(AUGMENT_HAND_IMAGE_DIR) else []
ALL_OCC_PATHS = AUGMENT_IMAGE_PATHS + AUGMENT_HAND_IMAGE_PATHS


def apply_occlusion(A_crop, B_crop):
    """使用真实 RGBA 素材对 A_crop 和 B_crop 施加遮挡增强"""
    if len(ALL_OCC_PATHS) == 0:
        return
    ch, cw = A_crop.shape[:2]
    num_occluders = random.randint(1, 2)
    for _ in range(num_occluders):
        occ_path = random.choice(ALL_OCC_PATHS)
        occ_img = Image.open(occ_path).convert('RGBA')

        occ_scale = random.uniform(0.15, 0.45)
        occ_w = int(cw * occ_scale)
        occ_h = int(occ_img.height * occ_w / max(occ_img.width, 1))
        occ_h = max(min(occ_h, ch), 16)
        occ_w = max(occ_w, 16)
        occ_img = occ_img.resize((occ_w, occ_h), Image.BILINEAR)

        if random.random() < 0.5:
            rot_angle = random.uniform(-30, 30)
            occ_img = occ_img.rotate(rot_angle, expand=True, resample=Image.BILINEAR)
            occ_w, occ_h = occ_img.size

        occ_x = random.randint(-occ_w // 4, max(0, cw - occ_w * 3 // 4))
        occ_y = random.randint(-occ_h // 4, max(0, ch - occ_h * 3 // 4))

        src_x1 = max(0, -occ_x)
        src_y1 = max(0, -occ_y)
        dst_x1 = max(0, occ_x)
        dst_y1 = max(0, occ_y)
        dst_x2 = min(cw, occ_x + occ_w)
        dst_y2 = min(ch, occ_y + occ_h)
        src_x2 = src_x1 + (dst_x2 - dst_x1)
        src_y2 = src_y1 + (dst_y2 - dst_y1)

        if dst_x2 <= dst_x1 or dst_y2 <= dst_y1:
            continue

        occ_np = np.array(occ_img)
        occ_rgb = occ_np[src_y1:src_y2, src_x1:src_x2, :3]
        occ_alpha = occ_np[src_y1:src_y2, src_x1:src_x2, 3:4].astype(np.float32) / 255.0

        A_crop[dst_y1:dst_y2, dst_x1:dst_x2, :] = (
            occ_rgb * occ_alpha + A_crop[dst_y1:dst_y2, dst_x1:dst_x2, :] * (1.0 - occ_alpha)
        ).astype(np.uint8)
        B_crop[dst_y1:dst_y2, dst_x1:dst_x2, :] = (
            occ_rgb * occ_alpha + B_crop[dst_y1:dst_y2, dst_x1:dst_x2, :] * (1.0 - occ_alpha)
        ).astype(np.uint8)


def draw_landmarks_and_bbox(image, landmarks, bboxes, color_lmk=(0, 255, 0), color_bbox=(0, 0, 255)):
    """在图像上绘制关键点和检测框"""
    vis = image.copy()
    if len(vis.shape) == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    # 绘制检测框
    x1, y1, x2, y2 = bboxes[0].astype(int)
    cv2.rectangle(vis, (x1, y1), (x2, y2), color_bbox, 2)

    # 绘制关键点
    for i, (px, py) in enumerate(landmarks.astype(int)):
        cv2.circle(vis, (px, py), 3, color_lmk, -1)
        cv2.putText(vis, str(i), (px + 4, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color_lmk, 1)

    return vis


def test_single_augment(A, B, landmarks, bboxes, augment_name):
    """
    强制只使用单一增强方式来测试 simulate_face_detection_crop.
    通过 monkey-patch random.sample 实现强制选择。
    """
    A_in = A.copy()
    B_in = B.copy()
    lmk_in = landmarks.astype(np.float64).copy()
    bbox_in = bboxes.astype(np.float64).copy()

    h, w = A_in.shape[:2]
    bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax = bbox_in[0]
    face_w = bbox_xmax - bbox_xmin
    face_h = bbox_ymax - bbox_ymin
    face_cx = (bbox_xmin + bbox_xmax) / 2.0
    face_cy = (bbox_ymin + bbox_ymax) / 2.0

    crop_cx, crop_cy = face_cx, face_cy
    crop_w, crop_h = float(face_w), float(face_h)

    # 1) rotation
    if augment_name == 'rotation':
        angle = random.uniform(-30, 30)
        center = (face_cx, face_cy)
        M_rot = cv2.getRotationMatrix2D(center, angle, 1.0)
        A_in = cv2.warpAffine(A_in, M_rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        B_in = cv2.warpAffine(B_in, M_rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        lmk_in = AlignedDataset._transform_points(lmk_in, M_rot)
        bbox_in[0] = AlignedDataset._transform_bbox(bbox_in[0], M_rot)
        bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax = bbox_in[0]
        face_cx = (bbox_xmin + bbox_xmax) / 2.0
        face_cy = (bbox_ymin + bbox_ymax) / 2.0
        crop_cx, crop_cy = face_cx, face_cy

    # 2) shift
    if augment_name == 'shift':
        shift_x = random.uniform(-0.1, 0.1) * face_w
        shift_y = random.uniform(-0.1, 0.1) * face_h
        crop_cx += shift_x
        crop_cy += shift_y

    # 3) scale
    if augment_name == 'scale':
        s = random.uniform(0.85, 1.2)
        crop_w *= s
        crop_h *= s

    # 保持宽高比
    target_ratio = 5.0 / 4.0
    if crop_h / crop_w < target_ratio:
        crop_h = crop_w * target_ratio
    else:
        crop_w = crop_h / target_ratio

    # 4) truncate
    if augment_name == 'truncate':
        truncate_side = random.choice(['top', 'bottom', 'left', 'right'])
        truncate_ratio = random.uniform(0.05, 0.15)
        if truncate_side == 'top':
            crop_cy += crop_h * truncate_ratio * 0.5
            crop_h *= (1.0 - truncate_ratio)
        elif truncate_side == 'bottom':
            crop_cy -= crop_h * truncate_ratio * 0.5
            crop_h *= (1.0 - truncate_ratio)
        elif truncate_side == 'left':
            crop_cx += crop_w * truncate_ratio * 0.5
            crop_w *= (1.0 - truncate_ratio)
        elif truncate_side == 'right':
            crop_cx -= crop_w * truncate_ratio * 0.5
            crop_w *= (1.0 - truncate_ratio)

    # 裁切
    x1 = int(max(0, crop_cx - crop_w / 2))
    y1 = int(max(0, crop_cy - crop_h / 2))
    x2 = int(min(w, crop_cx + crop_w / 2))
    y2 = int(min(h, crop_cy + crop_h / 2))

    if x2 - x1 < 32 or y2 - y1 < 32:
        return A_in, B_in, lmk_in, bbox_in

    A_crop = A_in[y1:y2, x1:x2, :]
    B_crop = B_in[y1:y2, x1:x2, :]

    lmk_in[:, 0] -= x1
    lmk_in[:, 1] -= y1
    bbox_in[0, 0] -= x1
    bbox_in[0, 1] -= y1
    bbox_in[0, 2] -= x1
    bbox_in[0, 3] -= y1

    crop_h_out, crop_w_out = A_crop.shape[:2]
    lmk_in[:, 0] = np.clip(lmk_in[:, 0], 0, crop_w_out - 1)
    lmk_in[:, 1] = np.clip(lmk_in[:, 1], 0, crop_h_out - 1)
    bbox_in[0] = np.clip(bbox_in[0], [0, 0, 0, 0], [crop_w_out - 1, crop_h_out - 1, crop_w_out - 1, crop_h_out - 1])

    # 5) occlusion
    if augment_name == 'occlusion':
        apply_occlusion(A_crop, B_crop)

    return A_crop, B_crop, lmk_in, bbox_in


def test_combined_augment(A, B, landmarks, bboxes, chosen_augments):
    """强制使用指定的组合增强"""
    A_in = A.copy()
    B_in = B.copy()
    lmk_in = landmarks.astype(np.float64).copy()
    bbox_in = bboxes.astype(np.float64).copy()

    h, w = A_in.shape[:2]
    bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax = bbox_in[0]
    face_w = bbox_xmax - bbox_xmin
    face_h = bbox_ymax - bbox_ymin
    face_cx = (bbox_xmin + bbox_xmax) / 2.0
    face_cy = (bbox_ymin + bbox_ymax) / 2.0

    crop_cx, crop_cy = face_cx, face_cy
    crop_w, crop_h = float(face_w), float(face_h)

    if 'rotation' in chosen_augments:
        angle = random.uniform(-30, 30)
        center = (face_cx, face_cy)
        M_rot = cv2.getRotationMatrix2D(center, angle, 1.0)
        A_in = cv2.warpAffine(A_in, M_rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        B_in = cv2.warpAffine(B_in, M_rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        lmk_in = AlignedDataset._transform_points(lmk_in, M_rot)
        bbox_in[0] = AlignedDataset._transform_bbox(bbox_in[0], M_rot)
        bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax = bbox_in[0]
        face_cx = (bbox_xmin + bbox_xmax) / 2.0
        face_cy = (bbox_ymin + bbox_ymax) / 2.0
        crop_cx, crop_cy = face_cx, face_cy

    if 'shift' in chosen_augments:
        shift_x = random.uniform(-0.1, 0.1) * face_w
        shift_y = random.uniform(-0.1, 0.1) * face_h
        crop_cx += shift_x
        crop_cy += shift_y

    if 'scale' in chosen_augments:
        s = random.uniform(0.85, 1.2)
        crop_w *= s
        crop_h *= s

    target_ratio = 5.0 / 4.0
    if crop_h / crop_w < target_ratio:
        crop_h = crop_w * target_ratio
    else:
        crop_w = crop_h / target_ratio

    if 'truncate' in chosen_augments:
        truncate_side = random.choice(['top', 'bottom', 'left', 'right'])
        truncate_ratio = random.uniform(0.05, 0.15)
        if truncate_side == 'top':
            crop_cy += crop_h * truncate_ratio * 0.5
            crop_h *= (1.0 - truncate_ratio)
        elif truncate_side == 'bottom':
            crop_cy -= crop_h * truncate_ratio * 0.5
            crop_h *= (1.0 - truncate_ratio)
        elif truncate_side == 'left':
            crop_cx += crop_w * truncate_ratio * 0.5
            crop_w *= (1.0 - truncate_ratio)
        elif truncate_side == 'right':
            crop_cx -= crop_w * truncate_ratio * 0.5
            crop_w *= (1.0 - truncate_ratio)

    x1 = int(max(0, crop_cx - crop_w / 2))
    y1 = int(max(0, crop_cy - crop_h / 2))
    x2 = int(min(w, crop_cx + crop_w / 2))
    y2 = int(min(h, crop_cy + crop_h / 2))

    if x2 - x1 < 32 or y2 - y1 < 32:
        return A_in, B_in, lmk_in, bbox_in

    A_crop = A_in[y1:y2, x1:x2, :]
    B_crop = B_in[y1:y2, x1:x2, :]

    lmk_in[:, 0] -= x1
    lmk_in[:, 1] -= y1
    bbox_in[0, 0] -= x1
    bbox_in[0, 1] -= y1
    bbox_in[0, 2] -= x1
    bbox_in[0, 3] -= y1

    crop_h_out, crop_w_out = A_crop.shape[:2]
    lmk_in[:, 0] = np.clip(lmk_in[:, 0], 0, crop_w_out - 1)
    lmk_in[:, 1] = np.clip(lmk_in[:, 1], 0, crop_h_out - 1)
    bbox_in[0] = np.clip(bbox_in[0], [0, 0, 0, 0], [crop_w_out - 1, crop_h_out - 1, crop_w_out - 1, crop_h_out - 1])

    if 'occlusion' in chosen_augments:
        apply_occlusion(A_crop, B_crop)

    return A_crop, B_crop, lmk_in, bbox_in


def resize_with_pad(image, target_h, target_w):
    """等比缩放并 pad 到目标尺寸"""
    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y_off = (target_h - new_h) // 2
    x_off = (target_w - new_w) // 2
    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized
    return canvas


IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def load_csv(csv_path):
    """加载 csv 到字典 {filename: row[1:]}"""
    face_data = {}
    with open(csv_path, encoding='utf-8-sig') as f:
        for row in csv.reader(f, skipinitialspace=True):
            face_data[row[0]] = row[1:]
    return face_data


def process_single_image(image_path, face_points, output_dir):
    """处理单张图片，结果保存到 output_dir"""
    os.makedirs(output_dir, exist_ok=True)

    AB = Image.open(image_path).convert('RGB')
    w, h = AB.size
    w2 = w // 2
    B_img = np.array(AB.crop((0, 0, w2, h)))   # RGB
    A_img = np.array(AB.crop((w2, 0, w, h)))    # RGB

    bbox_xmin = int(float(face_points[0]))
    bbox_ymin = int(float(face_points[1]))
    bbox_xmax = int(float(face_points[2]))
    bbox_ymax = int(float(face_points[3]))
    face_bboxes = np.array([bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax], dtype=np.float64).reshape(1, -1)
    face_landmarks = np.array([float(x) for x in face_points[4:]]).reshape(-1, 2)

    image_name = os.path.basename(image_path)
    print(f"  Processing: {image_name}  BBox: [{bbox_xmin},{bbox_ymin},{bbox_xmax},{bbox_ymax}]  Landmarks: {face_landmarks.shape[0]} pts")

    # --- 0) 原图可视化 (A 和 B 并排) ---
    cell_h, cell_w = 400, 320
    vis_orig_A = resize_with_pad(A_img.copy(), cell_h, cell_w)
    vis_orig_B = resize_with_pad(B_img.copy(), cell_h, cell_w)
    cv2.putText(vis_orig_A, 'A original', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(vis_orig_B, 'B original', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    orig_pair = np.concatenate([vis_orig_A, vis_orig_B], axis=1)
    cv2.imwrite(os.path.join(output_dir, '0_original.jpg'),
                cv2.cvtColor(orig_pair, cv2.COLOR_RGB2BGR))

    # --- 1) 逐个增强方式测试 (A 和 B 并排) ---
    augment_names = ['rotation', 'shift', 'scale', 'truncate', 'occlusion']

    single_results = []
    for aug_name in augment_names:
        A_aug, B_aug, lmk_aug, bbox_aug = test_single_augment(
            A_img, B_img, face_landmarks, face_bboxes, aug_name
        )
        vis_A = resize_with_pad(A_aug, cell_h, cell_w)
        vis_B = resize_with_pad(B_aug, cell_h, cell_w)
        cv2.putText(vis_A, f'A {aug_name}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(vis_B, f'B {aug_name}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        pair = np.concatenate([vis_A, vis_B], axis=1)
        single_results.append(pair)

        out_path = os.path.join(output_dir, f'1_single_{aug_name}.jpg')
        cv2.imwrite(out_path, cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))

    grid_single = np.concatenate(single_results, axis=0)
    cv2.imwrite(os.path.join(output_dir, '1_single_all.jpg'),
                cv2.cvtColor(grid_single, cv2.COLOR_RGB2BGR))

    # --- 2) 随机组合测试 (8 次, A 和 B 并排) ---
    combined_results = []
    for i in range(8):
        num_chosen = random.randint(1, 3)
        chosen = random.sample(augment_names, num_chosen)
        A_aug, B_aug, lmk_aug, bbox_aug = test_combined_augment(
            A_img, B_img, face_landmarks, face_bboxes, chosen
        )
        vis_A = resize_with_pad(A_aug, cell_h, cell_w)
        vis_B = resize_with_pad(B_aug, cell_h, cell_w)

        label = '+'.join(chosen)
        cv2.putText(vis_A, f'A {label}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        cv2.putText(vis_B, f'B {label}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        pair = np.concatenate([vis_A, vis_B], axis=1)
        combined_results.append(pair)

        out_path = os.path.join(output_dir, f'2_combined_{i:02d}_{label}.jpg')
        cv2.imwrite(out_path, cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))

    grid_combined = np.concatenate(combined_results, axis=0)
    cv2.imwrite(os.path.join(output_dir, '2_combined_all.jpg'),
                cv2.cvtColor(grid_combined, cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser(description='测试 simulate_face_detection_crop 增强效果')
    parser.add_argument('--image_path', type=str, required=True,
                        help='AB 拼接图路径（单张图片）或图片文件夹路径')
    parser.add_argument('--csv_path', type=str, required=True, help='train_align_v3.csv 路径')
    parser.add_argument('--output_dir', type=str, default='./test_augment_results', help='输出根目录')
    parser.add_argument('--max_images', type=int, default=0,
                        help='最多处理图片数量，0 表示不限制')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 加载 csv
    face_data = load_csv(args.csv_path)
    print(f"Loaded {len(face_data)} entries from {args.csv_path}")

    # 判断输入是文件还是文件夹
    if os.path.isfile(args.image_path):
        image_paths = [args.image_path]
    elif os.path.isdir(args.image_path):
        image_paths = sorted([
            os.path.join(args.image_path, f)
            for f in os.listdir(args.image_path)
            if os.path.splitext(f)[1].lower() in IMG_EXTS
        ])
    else:
        print(f"Error: {args.image_path} is neither a file nor a directory")
        sys.exit(1)

    if args.max_images > 0:
        image_paths = image_paths[:args.max_images]

    print(f"Found {len(image_paths)} images to process\n")

    processed = 0
    skipped = 0
    for img_path in image_paths:
        image_name = os.path.basename(img_path)
        if image_name not in face_data:
            print(f"  [SKIP] {image_name} not found in csv")
            skipped += 1
            continue

        # 每张图片建立子文件夹
        stem = os.path.splitext(image_name)[0]
        sub_dir = os.path.join(args.output_dir, stem)
        process_single_image(img_path, face_data[image_name], sub_dir)
        processed += 1

    print(f"\nDone! Processed: {processed}, Skipped: {skipped}")
    print(f"Results saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
