import os
import cv2
import ast
import torch
import numpy as np
import random
# from torch.utils.data import DataLoader, Dataset
from data.base_dataset import BaseDataset, get_params, get_transform
# from base_dataset import BaseDataset, get_params, get_transform
from PIL import Image, ImageStat
import csv
import torchvision.transforms as transforms
import argparse
import copy
import ast
# from degradation_algo import add_gaussian_noise, add_uniform_noise, add_poisson_noise, add_salt_pepper_noise, jpeg_compression
# import deprecation


IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
    '.tif', '.TIF', '.tiff', '.TIFF',
]


def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)


def make_dataset(dir, max_dataset_size=float("inf")):
    images = []

    # disable_images = []
    # for filename in os.listdir('/mnt/liudawei/dataset/Wrinkles_Removal/align_data/Disable'):
    #     filename_pre, filename_post = os.path.splitext(filename)
    #     filename = filename_pre + str("_wrinkle.jpg")
    #     disable_images.append(filename)
    
    # disable_images_2 = []
    # for filename in os.listdir('/mnt/liudawei/dataset/Wrinkles_Removal/align_data/Disable2'):
    #     filename_pre, filename_post = os.path.splitext(filename)
    #     filename = filename_pre + str("_wrinkle.jpg")
    #     disable_images_2.append(filename)

    # disable_images_3 = []
    # for filename in os.listdir('/mnt/liudawei/dataset/Wrinkles_Removal/align_data/Disable3'):
    #     disable_images_3.append(filename)

    disable_images = []
    for filename in os.listdir('/mnt/data/liudawei/dataset/Retouching/skin_retouch/Disable'):
        disable_images.append(filename)

    for root, _, fnames in sorted(os.walk(dir)):
        if len(fnames) <= 0:
            continue
        
        for fname in fnames:
            if is_image_file(fname):
                # if '_naevus' in fname:
                #     continue

                # if '_ance' in fname:
                #     continue

                # if '_freckle' in fname:
                #     continue

                # if 'Baidu_' in fname:
                #     continue
                
                if fname in disable_images:
                    continue

                # if 'CelebAHQ_' in fname:
                #     continue

                # if '_04.jpg' in fname or '_16.jpg' in fname or '_22.jpg' in fname:
                #     continue
                
                # if 'PR_Photo_' in fname or 'ID_Photo_V2_' in fname:
                #     continue

                path = os.path.join(root, fname)
                images.append(path)
    
    return images[:min(max_dataset_size, len(images))]


def make_dataset_A(dir):
    images = dict()
    for folder in dir:
        for root, _, fnames in sorted(os.walk(folder)):
            for fname in fnames:
                if is_image_file(fname):
                    path = os.path.join(root, fname)
                    images[fname] = path
    return images


def clean_dataset(img_list, csv_dict):
    img_list_clean = []
    for fpath in img_list:
        fdir, fname = os.path.split(fpath)
        fname_pre, fname_post = os.path.splitext(fname)
        
        # if 'CelebAHQ_' in fname:
        #     fname = fname_pre.replace('CelebAHQ_', '') + fname_post
        # elif 'ID_Photo_V2' in fname :
        #     fname_pre = fname_pre.replace('ID_Photo_V2_', '')
        #     fname = str('_').join(fname_pre.split('_')[0:-1]) + fname_post
        # elif 'PR_Photo' in fname:
        #     fname_pre = fname_pre.replace('PR_Photo_', '')
        #     fname = str('_').join(fname_pre.split('_')[0:-1]) + fname_post
        # else:
        #     # fname = fname_pre.split('_')[0] + fname_post
        #     pass
        
        fname_pre, fname_post = os.path.splitext(fname)
        # if fname_pre + str('.png') in csv_dict.keys() or fname_pre + str('.jpg') in csv_dict.keys():
        #     img_list_clean.append(fpath)

        if fname in csv_dict:
            img_list_clean.append(fpath)

    return img_list_clean


class AlignedDataset(BaseDataset):
    """A dataset class for paired image dataset.

    It assumes that the directory '/path/to/data/train' contains image pairs in the form of {A,B}.
    During test time, you need to prepare a directory '/path/to/data/test'.
    """

    @staticmethod
    def modify_commandline_options(parser, is_train):
        """Add dataset-specific augmentation knobs (only used when is_train)."""
        # ---- simulate_face_detection_crop ----
        parser.add_argument('--detection_crop_prob', type=float, default=0.3,
                            help='probability passed to simulate_face_detection_crop (currently unused inside, kept for future toggling)')
        # ---- alignment jitter (生效于 FFHQ alignment 路径) ----
        parser.add_argument('--alignment_offcenter_prob', type=float, default=0.12,
                            help='probability of large offcenter alignment jitter (single-side black border)')
        parser.add_argument('--alignment_mild_prob', type=float, default=0.60,
                            help='probability of mild alignment jitter (small rotation/scale/translation)')
        # ---- edge blackout (生效于活跃路径) ----
        parser.add_argument('--edge_blackout_prob', type=float, default=0.15,
                            help='probability of randomly blacking out 1~N edges of the aligned crop')
        parser.add_argument('--edge_blackout_min_ratio', type=float, default=0.08,
                            help='min ratio (per edge) of black region width/height')
        parser.add_argument('--edge_blackout_max_ratio', type=float, default=0.30,
                            help='max ratio (per edge) of black region width/height')
        parser.add_argument('--edge_blackout_max_edges', type=int, default=2,
                            help='max number of edges to black out simultaneously (1~4)')
        return parser

    def __init__(self, opt):
        BaseDataset.__init__(self, opt)
        # if '{' in opt.phase:
        #     phase_dict = ast.literal_eval(opt.phase)
        #     self.dir_A = [os.path.join(opt.dataroot, _) for _ in phase_dict['A']]
        #     self.dir_B = [os.path.join(opt.dataroot, _) for _ in phase_dict['B']]
        # else:
        #     self.dir_A = [os.path.join(opt.dataroot, opt.phase)]
        #     self.dir_B = [os.path.join(opt.dataroot, opt.phase)]  # get the image directory

        self.dir_AB = os.path.join(opt.dataroot, opt.phase)  # get the image directory
        self.AB_paths = sorted(make_dataset(self.dir_AB, opt.max_dataset_size))  # get image paths
        # print("train dataset path: {}, train dataset size: {}".format(self.dir_AB, len(self.AB_paths)))
        # assert(self.opt.load_size >= self.opt.crop_size)   # crop_size should be smaller than the size of loaded image
        self.input_nc = opt.output_nc if opt.direction == 'BtoA' else opt.input_nc
        self.output_nc = opt.input_nc if opt.direction == 'BtoA' else opt.output_nc
        self.file_face_bboxes = os.path.join(opt.dataroot, 'train_align_v3.csv')  # os.path.join(opt.dataroot, 'face_bboxes_ffhq_all.csv')
        self.face_bboxes = {}
        # if os.path.exists(self.file_face_bboxes):
        #     with open(self.file_face_bboxes, encoding='utf-8-sig') as f:
        #         for row in csv.reader(f, skipinitialspace=True):
        #             self.face_bboxes[row[0]] = [int(row[1]), int(row[2]), int(row[3]), int(row[4])]      # xmin, ymin, xmax, ymax
        
        if os.path.exists(self.file_face_bboxes):
            with open(self.file_face_bboxes, encoding='utf-8-sig') as f:
                # for row in csv.reader(f, skipinitialspace=True):
                #     if not os.path.exists(os.path.join(self.dir_AB, row[0])):
                #         continue

                #     self.face_bboxes[row[0]] = [float(row[1]), float(row[2]), float(row[3]), float(row[4])]

                with open(self.file_face_bboxes, encoding='utf-8-sig') as f:
                    for row in csv.reader(f, skipinitialspace=True):
                        self.face_bboxes[row[0]] = row[1:]
            
        self.AB_paths = clean_dataset(self.AB_paths, self.face_bboxes)
        print("train dataset path: {}, train dataset size: {}".format(self.dir_AB, len(self.AB_paths)))
        
        # self.dir_M = os.path.join(opt.dataroot, 'mask')
        # servers
        # self.train_shape = (640, 512)
        # mobile
        self.train_shape = (480, 384)
        print('train_shape: {}'.format(self.train_shape))
        self.transform_params_AB = transforms.Compose([
            transforms.Resize([self.train_shape[0], self.train_shape[1]]),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
        self.transform_params_base = transforms.Compose([
            transforms.Resize([self.train_shape[0], self.train_shape[1]]),
            transforms.ToTensor(),
        ])

        # 遮挡增强素材
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.augment_image_dir = os.path.join(project_root, 'augment_image')
        self.augment_hand_image_dir = os.path.join(project_root, 'augment_hand_image')
        self.augment_image_paths = sorted([
            os.path.join(self.augment_image_dir, f)
            for f in os.listdir(self.augment_image_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]) if os.path.isdir(self.augment_image_dir) else []
        self.augment_hand_image_paths = sorted([
            os.path.join(self.augment_hand_image_dir, f)
            for f in os.listdir(self.augment_hand_image_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]) if os.path.isdir(self.augment_hand_image_dir) else []
        print(f"Occlusion augment images: {len(self.augment_image_paths)} objects, {len(self.augment_hand_image_paths)} hands")

    def augment_data(self, AB_path):
        AB_dir, AB_name = os.path.split(AB_path)
        AB_name_pre, AB_name_post = os.path.splitext(AB_name)
        AB_name = AB_name_pre.split('_')[0] + AB_name_post
        face_xmin, face_ymin, face_xmax, face_ymax = self.face_bboxes[AB_name]
        face_width, face_height = face_xmax - face_xmin, face_ymax - face_ymin
        face_center = ((face_xmin + face_xmax) / 2, (face_ymin + face_ymax) / 2)
        square_length = face_height if face_height > face_width else face_width
        enlarge_ratio = random.uniform(0.9, 1.25)
        square_length = int(enlarge_ratio * square_length)
        sideScale = 1
        square_bbox = {
            'xmin': int(face_center[0] - sideScale * square_length / 2),
            'xmax': int(face_center[0] + sideScale * square_length / 2),
            'ymin': int(face_center[1] - sideScale * square_length / 2),
            'ymax': int(face_center[1] + sideScale * square_length / 2)
        }
        return square_bbox, AB_name
    
    def get_roi_without_padding(self, img, bbox):
        crop_t = max(bbox['ymin'], 0)
        crop_b = min(bbox['ymax'], img.size[1])
        crop_l = max(bbox['xmin'], 0)
        crop_r = min(bbox['xmax'], img.size[0])
        return img.crop((crop_l, crop_t, crop_r, crop_b))
    
    def randn_rotate_and_center_crop(self, image, angle, mean, target_size):
        image = image.rotate(angle, Image.BICUBIC, expand=0, fillcolor=mean)
        w, h = image.size
        tw, th = target_size, target_size
        x1 = int(round((w - tw) / 2.))
        y1 = int(round((h - th) / 2.))
        # image = image.crop((x1, y1, x1 + tw, y1 + th))  # crop()四个参数分别是：(左上角点的x坐标，左上角点的y坐标，右下角点的x坐标，右下角点的y坐标)
        return image
    
    def get_eyes_corner_landmarks(self, face_landmarks, face_h, face_w):
        leye_lx, leye_ly = int(face_landmarks[60, 0]), int(face_landmarks[60, 1])
        leye_rx, leye_ry = int(face_landmarks[64, 0]), int(face_landmarks[64, 1])
        reye_lx, reye_ly = int(face_landmarks[68, 0]), int(face_landmarks[68, 1])
        reye_rx, reye_ry = int(face_landmarks[72, 0]), int(face_landmarks[72, 1])
        
        leye_w, reye_w = leye_rx - leye_lx, reye_rx - reye_lx
        leye_lx = max(0, leye_lx - leye_w // 4)
        leye_rx = min(leye_rx + leye_w // 10, face_w - 1)
        reye_lx = max(0, reye_lx - reye_w // 15)
        reye_rx = min(reye_rx + reye_w // 4, face_h - 1)
        return (leye_lx, leye_ly), (leye_rx, leye_ry), (reye_lx, reye_ly), (reye_rx, reye_ry)
    
    # def generate_ellipse_mask(self, image_shape, point_center, width_eye, ratio=0.5):
    #     image_ellip = np.zeros(image_shape, dtype=np.uint8)
    #     # axis param
    #     axis_xbottom, axis_ybottom = int(width_eye * 0.55), int(width_eye * ratio)        # left eye bottom
    #     axis_xtop, axis_ytop = int(width_eye * 0.55), int(width_eye * random.uniform(0.25, ratio * 0.75))        # left eye top
    #     cv2.ellipse(image_ellip, (point_center[0], point_center[1]), (axis_xbottom, axis_ybottom), 0, 0, 180, (255, 255, 255), -1)
    #     if axis_ytop > 1:
    #         cv2.ellipse(image_ellip, (point_center[0], point_center[1]), (axis_xtop, axis_ytop), 0, 0, -180, (255, 255, 255), -1)
        
    #     ellipse_edge = np.where(image_ellip == 255)
    #     image_ellip_ymin, image_ellip_ymax, image_ellip_xmin, image_ellip_xmax = ellipse_edge[0].min(), \
    #         ellipse_edge[0].max(), ellipse_edge[1].min(), ellipse_edge[1].max()
        
    #     bbox = (image_ellip_xmin, image_ellip_ymin, image_ellip_xmax, image_ellip_ymax)
    #     return image_ellip, bbox

    def generate_ellipse_mask(self, image_shape, landmarks):
        image_ellip = np.zeros(image_shape, dtype=np.uint8)
        # eye coordinates
        leye_xcen, leye_ycen = np.mean(landmarks[60:68, 0], dtype=np.int32), np.mean(landmarks[60:68, 1], dtype=np.int32)
        reye_xcen, reye_ycen = np.mean(landmarks[68:76, 0], dtype=np.int32), np.mean(landmarks[68:76, 1], dtype=np.int32)
        # brow coordinates
        lbrow_ymin, rbrow_ymin = landmarks[33:42, 1].min(), landmarks[42:51, 1].min()
        # left ellipse mask
        ellipse_xaxes = (reye_xcen - leye_xcen) // 5 * 2
        ellipse_yaxes_top = leye_ycen - lbrow_ymin
        cv2.ellipse(image_ellip, (leye_xcen, leye_ycen), (ellipse_xaxes, ellipse_yaxes_top), 0, 0, 180, (255, 255, 255), -1)
        ellipse_yaxes_bot = landmarks[53, 1] - leye_ycen
        cv2.ellipse(image_ellip, (leye_xcen, leye_ycen), (ellipse_xaxes, ellipse_yaxes_bot), 0, 0, 180, (255, 255, 255), -1)
        # right ellipse mask
        ellipse_xaxes = (reye_xcen - leye_xcen) // 5 * 2
        ellipse_yaxes_top = reye_ycen - rbrow_ymin
        cv2.ellipse(image_ellip, (leye_xcen, leye_ycen), (ellipse_xaxes, ellipse_yaxes_top), 0, 0, 180, (255, 255, 255), -1)
        ellipse_yaxes_bot = landmarks[53, 1] - reye_ycen
        cv2.ellipse(image_ellip, (leye_xcen, leye_ycen), (ellipse_xaxes, ellipse_yaxes_bot), 0, 0, 180, (255, 255, 255), -1)
        return image_ellip
    
    def gaussian(self, x, mu=0, sigma=0.375):
        return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))    
            
    def generate_gradation_change_mask(self, image_shape, bbox, center):
        h, w, c = image_shape
        xmin, ymin, xmax, ymax = bbox
        xcen, ycen = center
        xmin_pad = max(0, xmin - (xmax - xmin) // 3)
        xmax_pad = min(xmax + (xmax - xmin) // 3, w - 1)
        ymin_pad = max(0, ymin - (ycen - ymin) // 4)
        ymax_pad = min(ymax + (ycen - ymin) // 4, h - 1)
        width_pad, height_pad = xmax_pad - xmin_pad, ymax_pad - ymin_pad
        
        radius = max(width_pad // 2, height_pad // 2)
        ycen_bbox, xcen_bbox = ycen - ymin_pad, xcen - xmin_pad
        
        X, Y = np.meshgrid(np.array(range(width_pad)), np.array(range(height_pad)))
        dst = ((Y - ycen_bbox)**2 + (X - xcen_bbox)**2)**0.5
        gauss_mask = self.gaussian(dst / radius)
        gauss_mask = (gauss_mask - gauss_mask.min()) / (gauss_mask.max() - gauss_mask.min())
        gradation_mask = np.zeros(image_shape, dtype=np.float32)
        gradation_mask[ymin_pad: ymax_pad, xmin_pad: xmax_pad, :] = np.expand_dims(gauss_mask, axis=2).repeat(repeats=3, axis=2)
        return gradation_mask
    
    def get_eye_align_roi_2(self, img, AB_path):
        AB_dir, AB_name = os.path.split(AB_path)
        AB_name_pre, AB_name_post = os.path.splitext(AB_name)
        AB_name = AB_name_pre.split('_')[0] + AB_name_post
        
        w, h = img.size
        landmarks = self.face_bboxes[AB_name]
        
        # left eye
        landmarkx, landmarky = [], []
        for k in [60, 61, 62, 63, 64, 65, 66, 67, 96]:
            ptx = min(max(0, int(landmarks[k * 2])), w - 1)
            pty = min(max(0, int(landmarks[k * 2 + 1])), h - 1)
            landmarkx.append(ptx)
            landmarky.append(pty)
        ptx_l_eye, pty_l_eye = int(np.mean(landmarkx)), int(np.mean(landmarky))

        # right eye
        landmarkx, landmarky, landmarkp = [], [], []
        for k in [68, 69, 70, 71, 72, 73, 74, 75, 97]:
            ptx = min(max(0, int(landmarks[k * 2])), w - 1)
            pty = min(max(0, int(landmarks[k * 2 + 1])), h - 1)
            landmarkx.append(ptx)
            landmarky.append(pty)
            landmarkp.append([ptx, pty])
        ptx_r_eye, pty_r_eye = int(np.mean(landmarkx)), int(np.mean(landmarky))
        
        # ptx_l_eye, pty_l_eye, ptx_r_eye, pty_r_eye = self.face_bboxes[AB_name]
        # ptx_l_eye, pty_l_eye, ptx_r_eye, pty_r_eye = int(ptx_l_eye), int(pty_l_eye), int(ptx_r_eye), int(pty_r_eye)
        
        eye_dist = ptx_r_eye - ptx_l_eye
        grid = eye_dist // 3

        xmin = ptx_l_eye - int(random.uniform(1.0, 1.3) * grid)
        xmax = ptx_r_eye + int(random.uniform(1.0, 1.3) * grid)
        ycen = (pty_l_eye + pty_r_eye) // 2
        ratio = random.uniform(0.8, 1.0)
        ymin = ycen - int(grid * ratio)
        ymax = ycen + int(grid * (2.3 - ratio))

        xmin, ymin, xmax, ymax = max(0, xmin), max(0, ymin), min(xmax, w), min(ymax, h)
        square_bbox = {
            'xmin': xmin,
            'xmax': xmax,
            'ymin': ymin,
            'ymax': ymax
        }
        # print('{}: {}, {}, {}, {}'.format(AB_path, xmin, xmax, ymin, ymax))
        return square_bbox
    
    def get_eye_align_roi(self, img, AB_path):
        AB_dir, AB_name = os.path.split(AB_path)
        AB_name_pre, AB_name_post = os.path.splitext(AB_name)
        if 'CelebAHQ_' in AB_path:
            AB_name = AB_name_pre.split('_')[1] + AB_name_post
        elif 'ID_Photo_V2' in AB_path :
            AB_name_pre = AB_name_pre.replace('ID_Photo_V2_', '')
            AB_name = str('_').join(AB_name_pre.split('_')[0:-1]) + AB_name_post
        elif 'PR_Photo' in AB_path:
            AB_name_pre = AB_name_pre.replace('PR_Photo_', '')
            AB_name = str('_').join(AB_name_pre.split('_')[0:-1]) + AB_name_post
        else:
            # AB_name = AB_name_pre.split('_')[0] + AB_name_post
             AB_name = AB_name
        
        w, h = img.size
        AB_name_pre, AB_name_post = os.path.splitext(AB_name)
        if AB_name_pre + str('.png') in self.face_bboxes.keys():
            landmarks = self.face_bboxes[AB_name_pre + str('.png')]
        else:
            landmarks = self.face_bboxes[AB_name_pre + str('.jpg')]
        landmarks = np.array(landmarks).astype(np.int32).reshape(-1, 2)

        face_xmin, face_xmax = landmarks[:, 0].min(), landmarks[:, 0].max()
        face_ymin, face_ymax = landmarks[:, 1].min(), landmarks[:, 1].max()
        leye_x, reye_x = landmarks[60, 0], landmarks[72, 0]
        lbrow_x, rbrow_x = landmarks[33, 0], landmarks[46, 0]
        lroi_x, rroi_x = min(leye_x, lbrow_x), max(reye_x, rbrow_x)
        gap = max(0, max(abs(lroi_x - face_xmin), abs(face_xmax - rroi_x)))
        extend = int(gap * random.uniform(0.65, 1.15))
        xmin, xmax = lroi_x - extend, rroi_x + extend

        w_roi, h_roi = xmax - xmin, face_ymax - face_ymin
        ybase = face_ymin   # landmarks[33:51, 1].mean()
        ymin, ymax = ybase - w_roi // 8 * 1, ybase +  w_roi // 8 * 5

        xmin, ymin, xmax, ymax = max(0, xmin), max(0, ymin), min(xmax, w), min(ymax, h)
        square_bbox = {
            'xmin': xmin,
            'xmax': xmax,
            'ymin': ymin,
            'ymax': ymax
        }
        # print('{}: {}, {}, {}, {}'.format(AB_path, xmin, xmax, ymin, ymax))
        
        mask_ymin = ybase
        mask_ymax = int(np.mean(landmarks[54:60, 1]))

        return square_bbox, mask_ymin, mask_ymax
    
    def change_Lab(self, lab_image, dark_mask, ref_avg_ratio, ref_std_ratio):
        in_avg, in_std = np.ones(lab_image.shape, np.float32), np.ones(lab_image.shape, np.float32)
        in_avg_t, in_std_t = cv2.meanStdDev(lab_image, mask=dark_mask)
        np.copyto(in_avg, in_avg_t.reshape(1, 1, -1))
        np.copyto(in_std, in_std_t.reshape(1, 1, -1))

        ref_avg, ref_std = np.ones(lab_image.shape, np.float32), np.ones(lab_image.shape, np.float32)
        ref_avg_t, ref_std_t = in_avg_t * ref_avg_ratio, in_std_t * ref_std_ratio
        np.copyto(ref_avg, ref_avg_t.reshape(1, 1, -1))
        np.copyto(ref_std, ref_std_t.reshape(1, 1, -1))
        
        transfered_lab = (lab_image - in_avg) / in_std * ref_std + ref_avg 
        transfered_lab = np.clip(transfered_lab, 0.0, 255.0)
        return transfered_lab
    
    def generate_change_Lab_param(self, avg_ratio):
        if avg_ratio > 0.4:
            avg_ratio_l_a, std_ratio_l_a = random.uniform(1.05, 1.15), random.uniform(1.1, 1.25)
            avg_ratio_l_b, std_ratio_l_b = random.uniform(1.05, 1.125), random.uniform(1.1, 1.25)
            mask_ratio = random.uniform(0.65, 0.85)
        elif 0.3 < avg_ratio <= 0.4:
            avg_ratio_l_a, std_ratio_l_a = random.uniform(1.025, 1.1), random.uniform(1.5, 1.75)
            avg_ratio_l_b, std_ratio_l_b = random.uniform(1.0, 1.025), random.uniform(1.1, 1.5)
            mask_ratio = random.uniform(0.5, 0.65)
        else:
            avg_ratio_l_a, std_ratio_l_a = random.uniform(1.0, 1.025), random.uniform(1.5, 1.75)
            avg_ratio_l_b, std_ratio_l_b = random.uniform(1.0, 1.025), random.uniform(1.5, 1.5)
            mask_ratio = random.uniform(0.85, 0.95)
        return avg_ratio_l_a, std_ratio_l_a, avg_ratio_l_b, std_ratio_l_b, mask_ratio
    
    def generate_eyes_mask(self, image_shape, face_landmarks):
        eyes_mask = np.zeros(image_shape, dtype=np.uint8)
        leye_landmarks = face_landmarks[60:68, :].astype(np.int32)
        cv2.fillPoly(eyes_mask, [leye_landmarks], (255, 255, 255))
        reye_landmarks = face_landmarks[68:76, :].astype(np.int32)
        cv2.fillPoly(eyes_mask, [reye_landmarks], (255, 255, 255))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        eyes_mask = cv2.dilate(eyes_mask, kernel)
        return eyes_mask

    def generate_protect_mask(self, origin_mask, landmarks, type):
        eye_mask = np.zeros(origin_mask.shape, dtype=np.float32)
        leye_marks = np.expand_dims(landmarks[60:68], axis=0).astype(np.int32)
        reye_marks = np.expand_dims(landmarks[68:76], axis=0).astype(np.int32)
        cv2.fillPoly(eye_mask, leye_marks, (255, 255, 255))
        cv2.fillPoly(eye_mask, reye_marks, (255, 255, 255))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        eye_mask = cv2.erode(eye_mask, kernel)
        eye_mask = cv2.GaussianBlur(eye_mask, (15, 15), 10, 10)
        return eye_mask
        
        # leye_x, leye_y = np.mean(landmarks[60:67, 0]), np.mean(landmarks[60:67, 1])
        # reye_x, reye_y = np.mean(landmarks[68:75, 0]), np.mean(landmarks[68:75, 1])

        # binary_mask = cv2.threshold(origin_mask, 1, 255, cv2.THRESH_BINARY)[1]
        # origin_h, origin_w, origin_c = origin_mask.shape

        # if type == '0':
        #     flood_mask = np.zeros((origin_h + 2, origin_w + 2), dtype=np.uint8)
        #     flood_mask[1: origin_h + 1, 1: origin_w + 1] = binary_mask[:, :, 0]
        #     # left eye
        #     left_protect_mask = np.zeros_like(binary_mask, dtype=np.uint8)
        #     cv2.floodFill(left_protect_mask, flood_mask, (int(leye_x), int(leye_y)), (255, 255, 255), cv2.FLOODFILL_MASK_ONLY)
        #     # right eye
        #     right_protect_mask = np.zeros_like(binary_mask, dtype=np.uint8)
        #     cv2.floodFill(right_protect_mask, flood_mask, (int(reye_x), int(reye_y)), (255, 255, 255), cv2.FLOODFILL_MASK_ONLY)
        # elif type == '1':
        #     # left eye
        #     left_boundary = int(landmarks[51:54, 0].mean())
        #     left_binary_mask = binary_mask[:, 0: left_boundary]
        #     left_mask_edge = np.where(left_binary_mask == 255)
        #     left_mask_ymin, left_mask_ymax, left_mask_xmin, left_mask_xmax = (left_mask_edge[0].min(), left_mask_edge[0].max(), 
        #                                                                       left_mask_edge[1].min(), left_mask_edge[1].max())
        #     leye_ymax = np.max(landmarks[60:68, 1])
        #     left_binary_mask_sub = binary_mask[left_mask_ymin: leye_ymax, left_mask_xmin: left_mask_xmax, :]
        #     sub_h, sub_w, sub_c = left_binary_mask_sub.shape
        #     left_flood_mask = np.zeros((sub_h + 2, sub_w + 2), dtype=np.uint8)
        #     left_flood_mask[1: sub_h+1, 1: sub_w+1] = left_binary_mask_sub[:, :, 0]
        #     left_protect_mask_sub = np.zeros_like(left_binary_mask_sub, dtype=np.uint8)
        #     cv2.floodFill(left_protect_mask_sub, left_flood_mask, (int(leye_x - left_mask_xmin), int(leye_y - left_mask_ymin)), (255, 255, 255), cv2.FLOODFILL_MASK_ONLY)
        #     left_protect_mask = np.zeros_like(binary_mask)
        #     left_protect_mask[left_mask_ymin: leye_ymax, left_mask_xmin: left_mask_xmax, :] = left_protect_mask_sub
        #     # right eye
        #     right_boundary = int(landmarks[51:54, 0].mean())
        #     right_binary_mask = binary_mask[:, right_boundary:]
        #     right_mask_edge = np.where(right_binary_mask == 255)
        #     right_mask_ymin, right_mask_ymax, right_mask_xmin, right_mask_xmax = (right_mask_edge[0].min(), right_mask_edge[0].max(), 
        #                                                                           right_mask_edge[1].min(), right_mask_edge[1].max())
        #     reye_ymax = np.max(landmarks[68:76, 1])
        #     right_binary_mask_sub = right_binary_mask[right_mask_ymin: reye_ymax, right_mask_xmin: right_mask_xmax, :]
        #     sub_h, sub_w, sub_c = right_binary_mask_sub.shape
        #     right_flood_mask = np.zeros((sub_h + 2, sub_w + 2), dtype=np.uint8)
        #     right_flood_mask[1: sub_h+1, 1: sub_w+1] = right_binary_mask_sub[:, :, 0]
        #     right_protect_mask_sub = np.zeros_like(right_binary_mask_sub, dtype=np.uint8)
        #     cv2.floodFill(right_protect_mask_sub, right_flood_mask, (int(reye_x - right_mask_xmin - right_boundary), int(reye_y - right_mask_ymin)), (255, 255, 255), cv2.FLOODFILL_MASK_ONLY)
        #     right_protect_mask = np.zeros_like(binary_mask)
        #     right_protect_mask[right_mask_ymin: reye_ymax, right_mask_xmin + right_boundary: right_mask_xmax + right_boundary, :] = right_protect_mask_sub
        # else:
        #     # left eye
        #     left_flood_mask = np.zeros((origin_h + 2, origin_w + 2), dtype=np.uint8)
        #     left_flood_mask[1: origin_h + 1, 1: origin_w + 1] = binary_mask[:, :, 0]
        #     left_protect_mask = np.zeros_like(binary_mask, dtype=np.uint8)
        #     cv2.floodFill(left_protect_mask, left_flood_mask, (int(leye_x), int(leye_y)), (255, 255, 255), cv2.FLOODFILL_MASK_ONLY)
        #     # right eye
        #     right_boundary = int(landmarks[51:54, 0].mean())
        #     right_binary_mask = binary_mask[:, right_boundary:]
        #     right_mask_edge = np.where(right_binary_mask == 255)
        #     right_mask_ymin, right_mask_ymax, right_mask_xmin, right_mask_xmax = (right_mask_edge[0].min(), right_mask_edge[0].max(), 
        #                                                                           right_mask_edge[1].min(), right_mask_edge[1].max())
        #     reye_ymax = np.max(landmarks[68:76, 1])
        #     right_binary_mask_sub = right_binary_mask[right_mask_ymin: reye_ymax, right_mask_xmin: right_mask_xmax, :]
        #     sub_h, sub_w, sub_c = right_binary_mask_sub.shape
        #     right_flood_mask = np.zeros((sub_h + 2, sub_w + 2), dtype=np.uint8)
        #     right_flood_mask[1: sub_h+1, 1: sub_w+1] = right_binary_mask_sub[:, :, 0]
        #     right_protect_mask_sub = np.zeros_like(right_binary_mask_sub, dtype=np.uint8)
        #     cv2.floodFill(right_protect_mask_sub, right_flood_mask, (int(reye_x - right_mask_xmin - right_boundary), int(reye_y - right_mask_ymin)), (255, 255, 255), cv2.FLOODFILL_MASK_ONLY)
        #     right_protect_mask = np.zeros_like(binary_mask)
        #     right_protect_mask[right_mask_ymin: reye_ymax, right_mask_xmin + right_boundary: right_mask_xmax + right_boundary, :] = right_protect_mask_sub
        
        # kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        # left_protect_mask = cv2.dilate(left_protect_mask, kernel)
        # right_protect_mask = cv2.dilate(right_protect_mask, kernel)
        # return left_protect_mask, right_protect_mask, binary_mask
    
    # def image_degradation(self, image):
    #     MULTI = True
    #     noise_num = random.choice([2, 3])
    #     if noise_num == 1:
    #         ratio = random.random()
    #         if ratio < 0.34:
    #             SIGMA = random.uniform(0.075, 0.1)
    #             image = add_gaussian_noise(image, SIGMA, True, 2.5, 1.0, MULTI)
    #         elif 0.34 <= ratio < 0.67:
    #             LIMIT = random.uniform(0.125, 0.2)
    #             image = add_uniform_noise(image, LIMIT, True, 2.5, 1.0, MULTI)
    #         else:
    #             SCALE = random.uniform(0.85, 1.25)
    #             image = add_poisson_noise(image, SCALE, True, 2.5, 1.0)
    #     elif noise_num == 2:
    #         noise_index = random.sample([1, 2, 3], 2)
    #         if noise_index == [1, 2]:
    #             SIGMA = random.uniform(0.075, 0.1)
    #             image = add_gaussian_noise(image, SIGMA, True, 2.5, 1.0, MULTI)
    #             LIMIT = random.uniform(0.125, 0.2)
    #             image = add_uniform_noise(image, LIMIT, True, 2.5, 1.0, MULTI)
    #         elif noise_index == [1, 3]:
    #             SIGMA = random.uniform(0.075, 0.1)
    #             image = add_gaussian_noise(image, SIGMA, True, 2.5, 1.0, MULTI)
    #             SCALE = random.uniform(0.85, 1.25)
    #             image = add_poisson_noise(image, SCALE, True, 2.5, 1.0)
    #         else:
    #             LIMIT = random.uniform(0.125, 0.2)
    #             image = add_uniform_noise(image, LIMIT, True, 2.5, 1.0, MULTI)
    #             SCALE = random.uniform(0.85, 1.25)
    #             image = add_poisson_noise(image, SCALE, True, 2.5, 1.0)
    #     elif noise_num == 3:
    #         SIGMA = random.uniform(0.075, 0.1)
    #         image = add_gaussian_noise(image, SIGMA, True, 2.5, 1.0, MULTI)
    #         LIMIT = random.uniform(0.125, 0.2)
    #         image = add_uniform_noise(image, LIMIT, True, 2.5, 1.0, MULTI)
    #         SCALE = random.uniform(0.85, 1.25)
    #         image = add_poisson_noise(image, SCALE, True, 2.5, 1.0)
    #     else:
    #         pass

    #     if random.random() < 0.65:
    #         ratio = random.random()
    #         kernel_size = random.choice([5, 7, 9])
    #         if ratio <= 0.35:
    #             image = cv2.GaussianBlur(image, ksize=(kernel_size, kernel_size), sigmaX=2, sigmaY=2)
    #         elif 0.35 < ratio <= 0.7:
    #             image = cv2.boxFilter(image, ddepth=-1, ksize=(kernel_size, kernel_size))
    #         else:
    #             image = cv2.medianBlur(image, ksize=kernel_size)
    #     else:
    #         quality_factor = random.randint(30, 45)
    #         image = jpeg_compression(image, quality_factor)

    #     return image
    
    # def image_degradation(self, img):
    #     img = cv2.cvtColor(np.asarray(img.copy()), cv2.COLOR_RGB2BGR)
    #     if random.random() > 0.5:
    #         img = deprecation.random_add_poisson_noise(img, gray_noise=1)
    #     else:
    #         img = deprecation.random_add_gaussian_noise(img, gray_noise=1)

    #     img = deprecation. random_add_jpg_compression(img, quality_range=(20, 50))
    #     h, w, c = img.shape
    #     img = cv2.resize(img, (w//3, h//3), interpolation=cv2.INTER_NEAREST)
    #     img = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
    #     return img

    def warp_affine_transform(self, image, scale=0.8, angle=5, interp=cv2.INTER_AREA):
        h, w = image.shape[:2]

        # 构建仿射矩阵
        center = (w / 2, h / 2)
        M = cv2.getRotationMatrix2D(center, angle, scale)

        # 计算变换后图像的边界尺寸
        corners = np.array([
            [0, 0],
            [w, 0],
            [w, h],
            [0, h]
        ])
        ones = np.ones((4, 1))
        corners = np.hstack([corners, ones])    # [x, y, 1]
        new_corners = M @ corners.T             # shape: (2, 4)
        x_coords, y_coords = new_corners[0], new_corners[1]
        new_w = int(np.ceil(x_coords.max() - x_coords.min()))
        new_h = int(np.ceil(y_coords.max() - y_coords.min()))

        # 为了避免图像偏移，需要调整 M 的平移量
        dx = -x_coords.min()
        dy = -y_coords.min()
        M[0, 2] += dx
        M[1, 2] += dy

        warped = cv2.warpAffine(image, M, (new_w, new_h), flags=interp, borderMode=cv2.BORDER_CONSTANT)

        return warped
    
    def add_salt_pepper_noise(self, image):
        noisy = image.copy()
        h, w = noisy.shape[:2]

        # 添加salt（白点）
        amount=np.random.uniform(0.005, 0.01)
        num_noise = int(amount * h * w)
        coords = [np.random.randint(0, i - 1, num_noise) for i in (h, w)]
        noisy[coords[0], coords[1]] = 255

        # 添加pepper（黑点）
        amount=np.random.uniform(0.02, 0.05)
        num_noise = int(amount * h * w)
        coords = [np.random.randint(0, i - 1, num_noise) for i in (h, w)]
        noisy[coords[0], coords[1]] = 0

        return noisy

    @staticmethod
    def _transform_points(points, M):
        """用 2x3 仿射矩阵变换点集, points: (N, 2), M: (2, 3)"""
        ones = np.ones((points.shape[0], 1), dtype=np.float64)
        pts_h = np.hstack([points.astype(np.float64), ones])  # (N, 3)
        transformed = (M @ pts_h.T).T  # (N, 2)
        return transformed

    @staticmethod
    def _transform_bbox(bbox, M):
        """用 2x3 仿射矩阵变换 bbox [xmin,ymin,xmax,ymax]，取变换后的外接矩形"""
        x1, y1, x2, y2 = bbox
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
        transformed = AlignedDataset._transform_points(corners, M)
        new_x1, new_y1 = transformed.min(axis=0)
        new_x2, new_y2 = transformed.max(axis=0)
        return np.array([new_x1, new_y1, new_x2, new_y2])

    def simulate_face_detection_crop(self, A, B, landmarks, bboxes, prob=0.5):
        """
        模拟自然场景下人脸检测器的结果，对 A 和 B 施加一致的变换，
        同步更新人脸关键点和检测框坐标。
        从 5 种增强策略中随机选取 1~3 种进行组合：
          - rotation: 旋转残差
          - shift: 偏心裁切
          - scale: 尺度抖动
          - truncate: 边缘截断
          - occlusion: 局部遮挡

        Args:
            A, B: numpy RGB uint8, shape (H, W, 3)
            landmarks: (N, 2) 人脸关键点
            bboxes: (1, 4) [xmin, ymin, xmax, ymax]
        Returns:
            A_crop, B_crop: 增强后的结果, numpy RGB uint8
            landmarks_out: (N, 2) 变换后的关键点坐标
            bboxes_out: (1, 4) 变换后的检测框坐标
        """
        landmarks = landmarks.astype(np.float64).copy()
        bboxes = bboxes.astype(np.float64).copy()

        # if random.random() > prob:
        #     return A, B, landmarks, bboxes

        h, w = A.shape[:2]
        bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax = bboxes[0]
        face_w = bbox_xmax - bbox_xmin
        face_h = bbox_ymax - bbox_ymin
        face_cx = (bbox_xmin + bbox_xmax) / 2.0
        face_cy = (bbox_ymin + bbox_ymax) / 2.0

        all_augments = ['rotation', 'shift', 'scale', 'truncate', 'occlusion']
        num_chosen = random.randint(1, 3)
        chosen_augments = random.sample(all_augments, num_chosen)

        crop_cx, crop_cy = face_cx, face_cy
        crop_w, crop_h = float(face_w), float(face_h)

        # 1) 旋转残差：模拟歪头、侧头等真实场景 (±30°)
        if 'rotation' in chosen_augments:
            angle = random.uniform(-30, 30)
            center = (face_cx, face_cy)
            M_rot = cv2.getRotationMatrix2D(center, angle, 1.0)
            A = cv2.warpAffine(A, M_rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            B = cv2.warpAffine(B, M_rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            landmarks = self._transform_points(landmarks, M_rot)
            bboxes[0] = self._transform_bbox(bboxes[0], M_rot)
            # 更新旋转后的 bbox 参数
            bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax = bboxes[0]
            face_cx = (bbox_xmin + bbox_xmax) / 2.0
            face_cy = (bbox_ymin + bbox_ymax) / 2.0
            crop_cx, crop_cy = face_cx, face_cy

        # 2) 偏心裁切：检测框中心随机偏移
        if 'shift' in chosen_augments:
            shift_x = random.uniform(-0.1, 0.1) * face_w
            shift_y = random.uniform(-0.1, 0.1) * face_h
            crop_cx += shift_x
            crop_cy += shift_y

        # 3) 尺度抖动：检测框大小随机缩放
        if 'scale' in chosen_augments:
            s = random.uniform(0.85, 1.2)
            crop_w *= s
            crop_h *= s

        # 保持宽高比约 4:5 (与 train_shape 384:480 一致)
        target_ratio = 5.0 / 4.0
        if crop_h / crop_w < target_ratio:
            crop_h = crop_w * target_ratio
        else:
            crop_w = crop_h / target_ratio

        # 4) 边缘截断：模拟检测框切掉部分额头/下巴/侧脸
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

        # 计算裁切坐标并 clamp
        x1 = int(max(0, crop_cx - crop_w / 2))
        y1 = int(max(0, crop_cy - crop_h / 2))
        x2 = int(min(w, crop_cx + crop_w / 2))
        y2 = int(min(h, crop_cy + crop_h / 2))

        if x2 - x1 < 32 or y2 - y1 < 32:
            return A, B, landmarks, bboxes

        A_crop = A[y1:y2, x1:x2, :]
        B_crop = B[y1:y2, x1:x2, :]

        # 同步平移关键点和检测框到裁切后的坐标系
        landmarks[:, 0] -= x1
        landmarks[:, 1] -= y1
        bboxes[0, 0] -= x1
        bboxes[0, 1] -= y1
        bboxes[0, 2] -= x1
        bboxes[0, 3] -= y1

        # clamp 到裁切区域边界
        crop_h_out, crop_w_out = A_crop.shape[:2]
        landmarks[:, 0] = np.clip(landmarks[:, 0], 0, crop_w_out - 1)
        landmarks[:, 1] = np.clip(landmarks[:, 1], 0, crop_h_out - 1)
        bboxes[0, 0] = np.clip(bboxes[0, 0], 0, crop_w_out - 1)
        bboxes[0, 1] = np.clip(bboxes[0, 1], 0, crop_h_out - 1)
        bboxes[0, 2] = np.clip(bboxes[0, 2], 0, crop_w_out - 1)
        bboxes[0, 3] = np.clip(bboxes[0, 3], 0, crop_h_out - 1)

        # 5) 局部遮挡：用真实素材图（物体/手部）遮挡部分人脸
        if 'occlusion' in chosen_augments:
            ch, cw = A_crop.shape[:2]
            num_occluders = random.randint(1, 2)
            for _ in range(num_occluders):
                # 随机选择素材来源
                all_occ_paths = self.augment_image_paths + self.augment_hand_image_paths
                if len(all_occ_paths) == 0:
                    break
                occ_path = random.choice(all_occ_paths)
                occ_img = Image.open(occ_path).convert('RGBA')

                # 随机缩放到合适大小 (占画面 15%~45%)
                occ_scale = random.uniform(0.15, 0.45)
                occ_w = int(cw * occ_scale)
                occ_h = int(occ_img.height * occ_w / max(occ_img.width, 1))
                occ_h = max(min(occ_h, ch), 16)
                occ_w = max(occ_w, 16)
                occ_img = occ_img.resize((occ_w, occ_h), Image.BILINEAR)

                # 随机旋转
                if random.random() < 0.5:
                    rot_angle = random.uniform(-30, 30)
                    occ_img = occ_img.rotate(rot_angle, expand=True, resample=Image.BILINEAR)
                    occ_w, occ_h = occ_img.size

                # 随机放置位置（允许部分超出边界）
                occ_x = random.randint(-occ_w // 4, max(0, cw - occ_w * 3 // 4))
                occ_y = random.randint(-occ_h // 4, max(0, ch - occ_h * 3 // 4))

                # 计算有效重叠区域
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

                # alpha 混合，对 A 和 B 施加相同遮挡
                A_crop[dst_y1:dst_y2, dst_x1:dst_x2, :] = (
                    occ_rgb * occ_alpha + A_crop[dst_y1:dst_y2, dst_x1:dst_x2, :] * (1.0 - occ_alpha)
                ).astype(np.uint8)
                B_crop[dst_y1:dst_y2, dst_x1:dst_x2, :] = (
                    occ_rgb * occ_alpha + B_crop[dst_y1:dst_y2, dst_x1:dst_x2, :] * (1.0 - occ_alpha)
                ).astype(np.uint8)

        return A_crop, B_crop, landmarks, bboxes

    def ffhq_face_alignment(self, landmarks, bboxes, pad_min=0, pad_max=0):
        # Calculate auxiliary vectors.
        eye_left     = landmarks[0]
        eye_right    = landmarks[1]
        eye_avg      = (eye_left + eye_right) * 0.5
        eye_to_eye   = eye_right - eye_left
        mouth_left   = landmarks[3]
        mouth_right  = landmarks[4]
        mouth_avg    = (mouth_left + mouth_right) * 0.5
        eye_to_mouth = mouth_avg - eye_avg
        # Choose oriented crop rectangle.
        x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
        x /= np.hypot(*x)

        # 支持 pad_min == pad_max 的固定 ratio 用法（之前用 random.choice + range 会
        # 在两者相等时抛 IndexError: Cannot choose from an empty sequence）
        assert pad_min <= pad_max, f"pad_min ({pad_min}) must be <= pad_max ({pad_max})"
        ratio = random.randint(pad_min, pad_max) / 100.0
        if np.hypot(*eye_to_eye) * 2.0 >= np.hypot(*eye_to_mouth) * 1.8:
            x *= np.hypot(*eye_to_eye) * 2.0 * 0.7 * ratio
        else:
            x *= np.hypot(*eye_to_mouth) * 1.8 * 0.75 * ratio
            
        y = np.flipud(x) * [-1, 1] * 1.25
        c = eye_avg + eye_to_mouth * 0.1
        c[0] = (bboxes[0, 0] + bboxes[0, 2]) / 2
        quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
        return quad

    def _build_alignment_jitter_matrix(self, eye_w, eye_h, mode='mild'):
        """构造在 (eye_w, eye_h) 输出坐标系下的 jitter affine (2x3)。

        与 FFHQ alignment 的 matrix 复合后只 warp 一次，模拟不同检测模型
        给出的对齐结果差异。

        Args:
            eye_w, eye_h: 对齐输出尺寸
            mode:
                'mild':      常规检测抖动（小幅 rotation/scale/translation）
                'offcenter': 侧脸/极端角度场景，大幅平移使人脸偏向一侧
        Returns:
            2x3 affine matrix (np.float64)
        """
        cx, cy = eye_w / 2.0, eye_h / 2.0

        if mode == 'offcenter':
            angle = random.uniform(-5, 5)      if random.random() < 0.4 else 0.0
            scale = random.uniform(0.90, 1.05) if random.random() < 0.5 else 1.0
            if random.random() < 0.85:
                tx = random.uniform(0.15, 0.35) * eye_w * random.choice([-1, 1])
                ty = random.uniform(-0.05, 0.05) * eye_h
            else:
                tx = random.uniform(-0.05, 0.05) * eye_w
                ty = random.uniform(0.15, 0.30) * eye_h * random.choice([-1, 1])
        else:  # 'mild'
            angle = random.uniform(-6, 6)      if random.random() < 0.6 else 0.0
            scale = random.uniform(0.95, 1.10) if random.random() < 0.7 else 1.0
            tx = random.uniform(-0.06, 0.06) * eye_w if random.random() < 0.7 else 0.0
            ty = random.uniform(-0.06, 0.06) * eye_h if random.random() < 0.7 else 0.0

        M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        return M

    def _random_edge_blackout(self, A, B, landmarks=None, bboxes=None,
                              prob=0.15, min_ratio=0.08, max_ratio=0.30,
                              max_edges=2):
        """以一定概率将 A/B 图像的 1~max_edges 条边用黑色遮挡，
        模拟检测器单边偏置导致的黑边场景。

        上下左右共 4 条边，每条被选中的边按 [min_ratio, max_ratio] 的比例
        从该侧向内填黑。若提供 landmarks / bboxes，则同步把落入黑区的
        关键点 / bbox 坐标 clamp 到可见区域。

        Args:
            A, B: numpy RGB uint8, shape (H, W, 3)
            landmarks: (N, 2) or None
            bboxes: (1, 4) or None
            prob: 触发概率
            min_ratio, max_ratio: 单边遮挡比例上下限
            max_edges: 最多同时遮挡几条边 (1~4)
        Returns:
            A, B, landmarks, bboxes
        """
        if random.random() > prob:
            return A, B, landmarks, bboxes

        h, w = A.shape[:2]
        edges = ['top', 'bottom', 'left', 'right']
        n = random.randint(1, max(1, min(max_edges, 4)))
        chosen = random.sample(edges, n)

        A = A.copy()
        B = B.copy()
        top_cut = bot_cut = left_cut = right_cut = 0
        for edge in chosen:
            ratio = random.uniform(min_ratio, max_ratio)
            if edge == 'top':
                top_cut = int(h * ratio)
                A[:top_cut, :, :] = 0
                B[:top_cut, :, :] = 0
            elif edge == 'bottom':
                bot_cut = int(h * ratio)
                A[h - bot_cut:, :, :] = 0
                B[h - bot_cut:, :, :] = 0
            elif edge == 'left':
                left_cut = int(w * ratio)
                A[:, :left_cut, :] = 0
                B[:, :left_cut, :] = 0
            elif edge == 'right':
                right_cut = int(w * ratio)
                A[:, w - right_cut:, :] = 0
                B[:, w - right_cut:, :] = 0

        if landmarks is not None:
            landmarks = landmarks.copy()
            landmarks[:, 0] = np.clip(landmarks[:, 0], left_cut, w - 1 - right_cut)
            landmarks[:, 1] = np.clip(landmarks[:, 1], top_cut,  h - 1 - bot_cut)
        if bboxes is not None:
            bboxes = bboxes.copy()
            bboxes[0, 0] = np.clip(bboxes[0, 0], left_cut, w - 1 - right_cut)
            bboxes[0, 2] = np.clip(bboxes[0, 2], left_cut, w - 1 - right_cut)
            bboxes[0, 1] = np.clip(bboxes[0, 1], top_cut,  h - 1 - bot_cut)
            bboxes[0, 3] = np.clip(bboxes[0, 3], top_cut,  h - 1 - bot_cut)
        return A, B, landmarks, bboxes

    def color_jitter_opencv(
        self,
        img,
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.05
    ):
        """
        img: BGR uint8 image (OpenCV 读入)
        return: BGR uint8 image
        """

        assert img.dtype == np.uint8
        out = img.astype(np.float32)

        # ----------------------
        # Brightness
        # ----------------------
        if brightness > 0:
            b = random.uniform(-brightness, brightness) * 255
            out += b

        # ----------------------
        # Contrast
        # ----------------------
        if contrast > 0:
            c = random.uniform(1 - contrast, 1 + contrast)
            mean = out.mean(axis=(0, 1), keepdims=True)
            out = (out - mean) * c + mean

        out = np.clip(out, 0, 255).astype(np.uint8)

        # ----------------------
        # Saturation & Hue
        # ----------------------
        if saturation > 0 or hue > 0:
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)

            # Saturation
            if saturation > 0:
                s = random.uniform(1 - saturation, 1 + saturation)
                hsv[..., 1] *= s

            # Hue
            if hue > 0:
                h = random.uniform(-hue, hue) * 180
                hsv[..., 0] = (hsv[..., 0] + h) % 180

            hsv[..., 1:] = np.clip(hsv[..., 1:], 0, 255)
            out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        return out

    def __getitem__(self, index):
        """Return a data point and its metadata information.

        Parameters:
            index - - a random integer for data indexing

        Returns a dictionary that contains A, B, A_paths and B_paths
            A (tensor) - - an image in the input domain
            B (tensor) - - its corresponding image in the target domain
            A_paths (str) - - image paths
            B_paths (str) - - image paths (same as A_paths)
        """
        # read a image given a random integer index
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
            # A_name = AB_name_pre.split('_')[0] + AB_name_post
            A_name= AB_name
        
        A_name_pre, A_name_post = os.path.splitext(A_name)
        '''
        if random.random() > 2:
            AB = Image.open(AB_path).convert('RGB')
            w, h = AB.size
            
            # split AB image into A / B / M
            ratio_mask_2 = ratio_A_2 = 1.0
            w2 = int(w / 3)
            B = AB.crop((0, 0, w2, h))
            A = AB.crop((w2, 0, w2 * 2, h))
            M = AB.crop((w2 * 2, 0, w, h))
            
            w, h = A.size

            B = cv2.cvtColor(np.asarray(copy.deepcopy(B)), cv2.COLOR_RGB2BGR)
            A = cv2.cvtColor(np.asarray(copy.deepcopy(A)), cv2.COLOR_RGB2BGR)
            M = cv2.cvtColor(np.asarray(copy.deepcopy(M)), cv2.COLOR_RGB2BGR)
        else:
            AB = cv2.imread(AB_path, cv2.IMREAD_COLOR)
            h, w = AB.shape[:2]

            # split AB image into A / B / M
            ratio_mask_2 = ratio_A_2 = 1.0
            w2 = int(w / 3)
            B = AB[:, 0: w2, :]
            A = AB[:, w2: w2 * 2, :]
            M = AB[:, w2 * 2: w, :]

            h, w = A.shape[:2]
        '''

        if random.random() > 0.5:
            AB = Image.open(AB_path).convert('RGB')
        else:
            AB = cv2.imread(AB_path, cv2.IMREAD_COLOR)
            AB = Image.fromarray(cv2.cvtColor(AB.astype(np.uint8), cv2.COLOR_BGR2RGB))

        AB = cv2.cvtColor(np.asarray(copy.deepcopy(AB)), cv2.COLOR_RGB2BGR)
        if 0.5 < random.random() < 0.75:
            AB = self.color_jitter_opencv(AB)
        elif 0.75 <= random.random() < 1.0:
            AB = self.color_jitter_opencv(AB, brightness=0.4, contrast=0.15, saturation=0.3)
        AB = Image.fromarray(cv2.cvtColor(AB.astype(np.uint8), cv2.COLOR_BGR2RGB))  

        w, h = AB.size

        # crop by face bbox
        '''
        face_bbox = self.face_bboxes[A_name]
        xmin, ymin, xmax, ymax = int(face_bbox[0]), int(face_bbox[1]), int(face_bbox[2]), int(face_bbox[3])
        face_h, face_w = ymax - ymin, xmax - xmin
        if face_h / face_w > 1.25:
            face_w_mod = int(face_h / 1.25)
            gap = (face_w_mod - face_w)
            xmin = xmin - gap // 2
            xmax = xmin + face_w_mod
        elif face_h / face_w < 1.25:
            face_h_mod = int(face_w * 1.25)
            gap = face_h_mod - face_h
            ymin = ymin - gap // 2
            ymax = ymin + face_h_mod
        else:
            pass

        face_h, face_w = ymax - ymin, xmax - xmin
        ratio = random.choice(list(np.array(range(90, 115, 2)) / 100))
        face_w_ext, face_h_ext = int(face_w * ratio), int(face_h * ratio)
        gap_w, gap_h = face_w_ext - face_w, face_h_ext - face_h
        xmin = max(xmin - gap_w // 2, 0)
        xmax = min(xmin + face_w_ext, w - 1)
        ymin = max(0, ymin - gap_h // 2)
        ymax = min(ymin + face_h_ext, h - 1)
        
        A = A[ymin: ymax, xmin: xmax, :]    # A.crop((xmin, ymin, xmax, ymax))
        B = B[ymin: ymax, xmin: xmax, :]    # B.crop((xmin, ymin, xmax, ymax))
        M = M[ymin: ymax, xmin: xmax, :]    # M.crop((xmin, ymin, xmax, ymax))
        '''

        face_points = self.face_bboxes[A_name]
        bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax = int(float(face_points[0])), \
            int(float(face_points[1])), int(float(face_points[2])), int(float(face_points[3]))
        
        face_bboxes = np.array([bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax]).astype(np.uint32).reshape(1, -1)
        face_landmarks = np.array(face_points[4:]).astype(np.int32).reshape(-1, 2)

        ratio_mask_2 = ratio_A_2 = 1.0
        w2 = int(w / 2)
        B = AB.crop((0, 0, w2, h))
        A = AB.crop((w2, 0, w, h))
        A_copy = copy.deepcopy(A)
        B_copy = copy.deepcopy(B)
       
        A = cv2.cvtColor(np.asarray(copy.deepcopy(A)), cv2.COLOR_RGB2BGR)
        B = cv2.cvtColor(np.asarray(copy.deepcopy(B)), cv2.COLOR_RGB2BGR)
        A_LAB, B_LAB = cv2.cvtColor(A, cv2.COLOR_BGR2LAB), cv2.cvtColor(B, cv2.COLOR_BGR2LAB)
        ratio = random.choice(list(np.array(range(80, 120, 1)) / 100))
        A_LAB[:, :, 0] = np.clip(A_LAB[:, :, 0] * ratio, 0, 255)
        B_LAB[:, :, 0] = np.clip(B_LAB[:, :, 0] * ratio, 0, 255)
        A = cv2.cvtColor(A_LAB.astype(np.uint8), cv2.COLOR_LAB2BGR)
        B = cv2.cvtColor(B_LAB.astype(np.uint8), cv2.COLOR_LAB2BGR)

        # A = cv2.resize(A, (self.train_shape[1], self.train_shape[0]), interpolation=cv2.INTER_LINEAR)
        # B = cv2.resize(B, (self.train_shape[1], self.train_shape[0]), interpolation=cv2.INTER_LINEAR)
        # M = cv2.resize(M, (self.train_shape[1], self.train_shape[0]), interpolation=cv2.INTER_LINEAR)

        # if random.random() > 0.5:
        #     A_h, A_w = A.shape[:2]

        #     scale = np.random.uniform(0.15, 0.35)
        #     if 0.0 < random.random() <= 0.25:
        #         interp=cv2.INTER_AREA
        #     elif 0.25 < random.random() <= 0.5:
        #         interp=cv2.INTER_NEAREST
        #     elif 0.5 < random.random() <= 0.75:
        #         interp=cv2.INTER_LINEAR
        #     else:
        #         interp=cv2.INTER_CUBIC

        #     A = self.warp_affine_transform(A, scale=scale, angle=0, interp=interp)
        #     A = cv2.resize(A, (A_w, A_h), interpolation=cv2.INTER_LINEAR)

        # A = Image.fromarray(cv2.cvtColor(A.astype(np.uint8), cv2.COLOR_BGR2RGB)) 
        # B = Image.fromarray(cv2.cvtColor(B.astype(np.uint8), cv2.COLOR_BGR2RGB))
        A = cv2.cvtColor(A.astype(np.uint8), cv2.COLOR_BGR2RGB)
        B = cv2.cvtColor(B.astype(np.uint8), cv2.COLOR_BGR2RGB)
        # M = Image.fromarray(cv2.cvtColor(M.astype(np.uint8), cv2.COLOR_BGR2RGB))

        # w, h = A.size
        h, w = A.shape[:2]
        
        pad_min, pad_max = 100, 105
        self.quad = self.ffhq_face_alignment(face_landmarks, face_bboxes, pad_min, pad_max)
        eye_h, eye_w = int(np.sqrt(np.sum((self.quad[0] - self.quad[1])**2))), int(np.sqrt(np.sum((self.quad[0] - self.quad[3])**2)))
        self.eye_quad = np.array([
            [0, 0],                     # 左上角
            [0, eye_h - 1],             # 左下角
            [eye_w - 1, eye_h - 1],     # 右下角
            [eye_w - 1, 0]              # 右上角
        ], dtype=np.float32)
        
        matrix = cv2.getAffineTransform(src=self.quad[0:3, :].astype(np.float32), dst=self.eye_quad[0:3, :])

        # === alignment jitter：按概率选择模式，模拟不同检测器的对齐差异 ===
        p_off  = self.opt.alignment_offcenter_prob          # e.g. 0.12
        p_mild = self.opt.alignment_mild_prob               # e.g. 0.60
        r = random.random()
        if r < p_off:                               # offcenter（侧脸单边黑边）
            jitter_mode = 'offcenter'
            border_mode  = cv2.BORDER_CONSTANT
            border_value = 0
        elif r < p_off + p_mild:                    # mild（常规几何抖动）
            jitter_mode = 'mild'
            border_mode  = cv2.BORDER_REFLECT_101
            border_value = 0
        else:                                       # 其余概率不做 jitter，原行为
            jitter_mode = None
            border_mode  = cv2.BORDER_CONSTANT
            border_value = 0

        if jitter_mode is not None:
            M_jitter   = self._build_alignment_jitter_matrix(eye_w, eye_h, mode=jitter_mode)
            matrix_3x3 = np.vstack([matrix,   [0, 0, 1]])
            jitter_3x3 = np.vstack([M_jitter, [0, 0, 1]])
            matrix     = (jitter_3x3 @ matrix_3x3)[:2, :].astype(np.float32)
        # ================================================================

        A, B = np.array(A), np.array(B)
        A = cv2.warpAffine(
            A,
            matrix,
            (eye_w, eye_h),
            None,
            flags=cv2.INTER_AREA,
            borderMode=border_mode,
            borderValue=border_value,
        )

        B = cv2.warpAffine(
            B,
            matrix,
            (eye_w, eye_h),
            None,
            flags=cv2.INTER_AREA,
            borderMode=border_mode,
            borderValue=border_value,
        )

        # 将关键点和检测框同步变换到对齐后的坐标系
        face_landmarks_aligned = self._transform_points(face_landmarks.astype(np.float64), matrix)
        face_bboxes_aligned = np.array([self._transform_bbox(face_bboxes[0], matrix)]).reshape(1, -1)
        

        # 模拟真实人脸检测器裁切结果（旋转残差、偏心裁切、遮挡等）
        # A, B, face_landmarks_aligned, face_bboxes_aligned = self.simulate_face_detection_crop(
        #     A, B, face_landmarks, face_bboxes, prob=self.opt.detection_crop_prob
        # )

        # 模拟检测器单边偏置导致的黑边（任选 1~max_edges 条边用黑色遮挡）
        A, B, face_landmarks_aligned, face_bboxes_aligned = self._random_edge_blackout(
            A, B, face_landmarks_aligned, face_bboxes_aligned,
            prob=self.opt.edge_blackout_prob,
            min_ratio=self.opt.edge_blackout_min_ratio,
            max_ratio=self.opt.edge_blackout_max_ratio,
            max_edges=self.opt.edge_blackout_max_edges,
        )

        M = np.zeros_like(A)

        A = Image.fromarray(A.astype(np.uint8)) 
        B = Image.fromarray(B.astype(np.uint8))
        M = Image.fromarray(M)

        if random.random() > 0.5:
            A = A.transpose(Image.FLIP_LEFT_RIGHT)
            B = B.transpose(Image.FLIP_LEFT_RIGHT)
            M = M.transpose(Image.FLIP_LEFT_RIGHT)


        # apply the same transform to both A and B
        A_t = self.transform_params_AB(A)
        B_t = self.transform_params_AB(B)
        A_b = self.transform_params_base(A)
        B_b = self.transform_params_base(B)
        M_t = self.transform_params_base(M)
        # B_Base = self.transform_params_base(B)

        return {'A': A_t, 'B': B_t, 'A_b' : A_b, 'B_b' : B_b, 'M': M_t, 'A_paths': AB_path, 'B_paths': AB_path, 'ratio_mask': ratio_mask_2, 'ratio_A': ratio_A_2}

    def __len__(self):
        """Return the total number of images in the dataset."""
        return len(self.AB_paths)
    

# if __name__ == '__main__':
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--epoch', default=300, type=int)
#     parser.add_argument('--dataroot', default='/mnt/liudawei/dataset/Wrinkles_Removal', type=str, help='train data path')
#     # parser.add_argument('--phase', default='{"A":["RealA2", "RealA1"], "B": ["RealA2_Fusion_2", "RealA1_Fusion_2"]}', type=str, help='')
#     parser.add_argument('--phase', default='train_align_eye', type=str, help='')
#     parser.add_argument('--max_dataset_size', type=int, default=float("inf"), help='Maximum number of samples allowed per dataset. If the dataset directory contains more than max_dataset_size, only a subset is loaded.')
#     parser.add_argument('--input_nc', type=int, default=3, help='# of input image channels: 3 for RGB and 1 for grayscale')
#     parser.add_argument('--output_nc', type=int, default=3, help='# of output image channels: 3 for RGB and 1 for grayscale')
#     parser.add_argument('--direction', type=str, default='BtoA', help='AtoB or BtoA')
#     parser.add_argument('--checkpoint_dir', type=str, default='./checkpoint')
#     args = parser.parse_args()
#     aligndataset = AlignedDataset(args)
    
# for i in range(1313):
#     print(i)
#     bb = aligndataset[i]


