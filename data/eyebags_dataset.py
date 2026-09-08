import os
import cv2
import ast
import torch
import numpy as np
import random
# from torch.utils.data import DataLoader, Dataset
from data.base_dataset import BaseDataset, get_params, get_transform
# from base_dataset import BaseDataset, get_params, get_transform
from PIL import Image, ImageStat, ImageChops
import csv
import torchvision.transforms as transforms
import argparse
import copy
import ast
import albumentations as A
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

    disable_images_1 = os.listdir('/mnt/data/liudawei/dataset/EyebagsRetouch/C2/')
    disable_images_2 = os.listdir('/mnt/data/liudawei/dataset/EyebagsRetouch/train_align_relight_bad/')
    disable_images_3 = os.listdir('/mnt/data/liudawei/dataset/EyebagsRetouch/train_align_straylight_error')
    disable_images = disable_images_2 + disable_images_3
    for root, _, fnames in sorted(os.walk(dir)):
        if len(fnames) <= 0:
            continue
        
        for fname in fnames:
            if is_image_file(fname):
                # if '.png' in fname:
                #     continue
                
                if fname in disable_images:
                    continue

                if 'straylight_' in fname:
                    continue

                # if 'HMT_' in fname or 'procure_id_' in fname:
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
        if not os.path.exists(fpath):
            continue

        fdir, fname = os.path.split(fpath)
        fname_pre, fname_post = os.path.splitext(fname)
        
        if 'CelebAHQ_' in fname:
            fname = fname_pre.replace('CelebAHQ_', '') + fname_post
        elif 'ID_Photo_V2' in fname :
            fname_pre = fname_pre.replace('ID_Photo_V2_', '')
            fname = str('_').join(fname_pre.split('_')[0:-1]) + fname_post
        elif 'PR_Photo' in fname:
            fname_pre = fname_pre.replace('PR_Photo_', '')
            fname = str('_').join(fname_pre.split('_')[0:-1]) + fname_post
        else:
            # fname = fname_pre.split('_')[0] + fname_post
            pass
        
        fname_pre, fname_post = os.path.splitext(fname)
        if fname_pre + str('.png') in csv_dict.keys() or fname_pre + str('.jpg') in csv_dict.keys():
            img_list_clean.append(fpath)
    return img_list_clean


class AlignedDataset(BaseDataset):
    """A dataset class for paired image dataset.

    It assumes that the directory '/path/to/data/train' contains image pairs in the form of {A,B}.
    During test time, you need to prepare a directory '/path/to/data/test'.
    """

    def __init__(self, opt):
        # if '{' in opt.phase:
        #     phase_dict = ast.literal_eval(opt.phase)
        #     self.dir_A = [os.path.join(opt.dataroot, _) for _ in phase_dict['A']]
        #     self.dir_B = [os.path.join(opt.dataroot, _) for _ in phase_dict['B']]
        # else:
        #     self.dir_A = [os.path.join(opt.dataroot, opt.phase)]
        #     self.dir_B = [os.path.join(opt.dataroot, opt.phase)]  # get the image directory

        self.dir_AB = os.path.join(opt.dataroot, opt.phase)  # get the image directory
        self.AB_paths = sorted(make_dataset(self.dir_AB, opt.max_dataset_size))  # get image paths
        print("train dataset path: {}, train dataset size: {}".format(self.dir_AB, len(self.AB_paths)))
        # assert(self.opt.load_size >= self.opt.crop_size)   # crop_size should be smaller than the size of loaded image
        self.input_nc = opt.output_nc if opt.direction == 'BtoA' else opt.input_nc
        self.output_nc = opt.input_nc if opt.direction == 'BtoA' else opt.output_nc
        self.file_face_bboxes = os.path.join(opt.dataroot, 'train_align_straylight.csv')  # os.path.join(opt.dataroot, 'face_bboxes_ffhq_all.csv')
        self.face_bboxes = {}
        # if os.path.exists(self.file_face_bboxes):
        #     with open(self.file_face_bboxes, encoding='utf-8-sig') as f:
        #         for row in csv.reader(f, skipinitialspace=True):
        #             self.face_bboxes[row[0]] = [int(row[1]), int(row[2]), int(row[3]), int(row[4])]      # xmin, ymin, xmax, ymax

        if os.path.exists(self.file_face_bboxes):
            with open(self.file_face_bboxes, encoding='utf-8-sig') as f:
                for row in csv.reader(f, skipinitialspace=True):
                    self.face_bboxes[row[0]] = row[1:]
        
        self.AB_paths = clean_dataset(self.AB_paths, self.face_bboxes)
        print("train dataset path: {}, train dataset size: {}".format(self.dir_AB, len(self.AB_paths)))
        
        # self.dir_M = os.path.join(opt.dataroot, 'mask')
        # servers
        # self.train_shape = (384, 640)  # (384, 640)   # (384, 640)   # (512, 512)   (288, 480)
        # mobile
        self.train_shape = (144, 256)   # (112, 192)  #(224, 384)  
        self.transform_params_AB = transforms.Compose([
            transforms.Resize([self.train_shape[0], self.train_shape[1]]),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
        self.transform_params_base = transforms.Compose([
            transforms.Resize([self.train_shape[0], self.train_shape[1]]),
            transforms.ToTensor(),
        ])

        self.transform_params_augment = A.Compose([
            # --- 色彩变换 (Color/Photometric) ---
            # 在通用美颜中，亮度和色相必须同步，保持环境光一致
            A.RandomBrightnessContrast(p=0.5),
            A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=20, val_shift_limit=10, p=0.5),
            # 模拟色温偏差 (冷暖光)
            A.RGBShift(r_shift_limit=15, g_shift_limit=15, b_shift_limit=15, p=0.3),
        ], additional_targets={'gt': 'image'}) 

        self.frontal_files = os.listdir("/mnt/data/liudawei/dataset/EyebagsRetouch/train_align_ratio/0")
        self.profile_files = os.listdir("/mnt/data/liudawei/dataset/EyebagsRetouch/train_align_ratio/75")
        self.full_profile_files = os.listdir("/mnt/data/liudawei/dataset/EyebagsRetouch/train_align_ratio/90")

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
        extend = int(gap * random.uniform(0.65, 1.0))
        xmin, xmax = lroi_x - extend, rroi_x + extend

        w_roi, h_roi = xmax - xmin, face_ymax - face_ymin
        ybase = face_ymin   # landmarks[33:51, 1].mean()
        # servers
        # ymin, ymax = ybase - w_roi // 8 * 1, ybase +  w_roi // 8 * 5
        # mobile
        ymin, ymax = ybase - w_roi // 16 * 1, ybase +  w_roi // 16 * 7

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

    def ffhq_face_alignment(self, landmarks, pad_min=0, pad_max=0, ratio=None):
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
        
        # Optional fixed ratio lets two video frames share crop scale.
        # When omitted, image training keeps the original random behaviour.
        if ratio is None:
            ratio = random.choice(list(np.array(range(pad_min, pad_max, 2)) / 100))
        if np.hypot(*eye_to_eye) * 2.0 >= np.hypot(*eye_to_mouth) * 1.8:
            x *= np.hypot(*eye_to_eye) * 2.0 * 0.5 * ratio
        else:
            x *= np.hypot(*eye_to_mouth) * 1.8 * 0.5 * ratio
            
        y = np.flipud(x) * [-1, 1]

        c = eye_avg #+ eye_to_mouth * 0.1
        # c[0] = (bboxes[0, 0] + bboxes[0, 2]) / 2
        quad = np.stack([c - x - y * 0.4, c - x + y * 0.8, c + x + y * 0.8, c + x - y * 0.4])
        return quad
    
    def random_color_lab(self, img_bgr, delta_a=0, delta_b=0):
        # 转换到 Lab
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        L, A, B = cv2.split(lab)
        # 添加偏移
        A = np.clip(A + delta_a, 0, 255)
        B = np.clip(B + delta_b, 0, 255)
        
        lab_shifted = cv2.merge([L, A, B]).astype(np.uint8)
        
        # 转回 BGR
        img_out = cv2.cvtColor(lab_shifted, cv2.COLOR_LAB2BGR)
        return img_out
    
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
        elif 'ID_Photo_V2' in AB_path :
            AB_name_pre = AB_name_pre.replace('ID_Photo_V2_', '')
            A_name = str('_').join(AB_name_pre.split('_')[0:-1]) + AB_name_post
        elif 'PR_Photo' in AB_path:
            AB_name_pre = AB_name_pre.replace('PR_Photo_', '')
            A_name = str('_').join(AB_name_pre.split('_')[0:-1]) + AB_name_post
        else:
            # A_name = AB_name_pre.split('_')[0] + AB_name_post
            A_name= AB_name

        # relight_orange_AB_name = "relight_orange_" + AB_name
        # relight_pinegreen_AB_name = "relight_pinegreen_" + AB_name
        # relight_purple_AB_name = "relight_purple_" + AB_name

        # AB_names = []
        # if os.path.exists(os.path.join(AB_dir, relight_orange_AB_name)):
        #     AB_names.append(relight_orange_AB_name)

        # if os.path.exists(os.path.join(AB_dir, relight_pinegreen_AB_name)):
        #     AB_names.append(relight_pinegreen_AB_name)

        # if os.path.exists(os.path.join(AB_dir, relight_purple_AB_name)):
        #     AB_names.append(relight_purple_AB_name)

        # if len(AB_names) > 0 and random.random() >= 0.5:
        #     AB_name = random.choice(AB_names)
        #     AB_path = os.path.join(AB_dir, AB_name)
        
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
        
        A_name_pre, A_name_post = os.path.splitext(A_name)
        
        # if A_name_pre + str('.png') in self.face_bboxes.keys():
        #     face_points = self.face_bboxes[A_name_pre + str('.png')]
        # else:
        #     face_points = self.face_bboxes[A_name_pre + str('.jpg')]
        face_points = self.face_bboxes[A_name]
        
        bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax = int(float(face_points[0])), \
            int(float(face_points[1])), int(float(face_points[2])), int(float(face_points[3]))
        
        face_landmarks = np.array(face_points[4:]).astype(np.int32).reshape(-1, 2)
        
        '''
        if 'CelebAHQ_' not in AB_path:
            w2 = int(w / 3)

            B = AB.crop((0, 0, w2, h))
            A = AB.crop((w2, 0, w2 * 2, h))
            M = AB.crop((w2 * 2, 0, w, h))

            A = cv2.cvtColor(np.asarray(copy.deepcopy(A)), cv2.COLOR_RGB2BGR)
            B = cv2.cvtColor(np.asarray(copy.deepcopy(B)), cv2.COLOR_RGB2BGR)
            M = cv2.cvtColor(np.asarray(copy.deepcopy(M)), cv2.COLOR_RGB2BGR)
            
            if '_02' in AB_name or '_04' in AB_name or '_13' in AB_name:
                ksize_x, ksize_y = random.choice([9, 11, 13]), random.choice([11, 13, 15, 17])
                type = '0'
            elif '_03' in AB_name or '_16' in AB_name:
                type = '1'
                ksize_x, ksize_y = random.choice([9, 11, 13]), random.choice([19, 21, 23, 25, 27])
            else:
                type = '2'
                ksize_x, ksize_y = random.choice([9, 11, 13]), random.choice([11, 13, 15, 17])
            
            protect_M = self.generate_protect_mask(M, face_landmarks, type)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize_x, ksize_y))
            binary_M_dilate = cv2.dilate(M, kernel) - protect_M

            ratio_mask = random.choice(list(np.array(range(55, 73, 1)) / 100))    # random.uniform(0.5, 0.85)
            ratio_mask_2 = ratio_mask
            # ratio_mask_shake = np.random.randint(80, 120, M.shape) / 100
            ratio_mask = np.clip(ratio_mask, 0.0, 1.0)
            M = cv2.GaussianBlur(binary_M_dilate, (15, 15), 13, 13)
            mask = np.clip(M / 255.0, 0.0, 1.0) * ratio_mask
            ratio_A = random.choice(list(np.array(range(80, 105, 2)) / 100))
            ratio_A_2 = ratio_A
            # ratio_A_shake = np.random.randint(85, 115, M.shape) / 100
            # ratio_A = ratio_A * ratio_A_shake
            if random.random() > 0.5:
                # A = self.image_degradation(A.astype(np.uint8))
                # A = np.clip(A, 0.0, 255.0)
                A = (A / 255.0 * ratio_A) * B
                A = np.clip(A, 0.0, 255.0)
            else:
                A = (A / 255.0 * ratio_A) * B
                A = np.clip(A, 0.0, 255.0)
                # A = self.image_degradation(A.astype(np.uint8))
                # A = np.clip(A, 0.0, 255.0)
            A = A * mask + B * (1.0 - mask)
            A = np.clip(A, 0.0, 255.0)
            # A = cv2.cvtColor(A.astype(np.uint8), cv2.COLOR_BGR2LAB)
            # A = np.expand_dims(A[:, :, 0], 2).repeat(3, axis=2)
            # B = cv2.cvtColor(B.astype(np.uint8), cv2.COLOR_BGR2LAB)
            # B = np.expand_dims(B[:, :, 0], 2).repeat(3, axis=2)
            A = Image.fromarray(cv2.cvtColor(A.astype(np.uint8), cv2.COLOR_BGR2RGB)) 
            B = Image.fromarray(cv2.cvtColor(B.astype(np.uint8), cv2.COLOR_BGR2RGB))
        else:
            ratio_mask_2 = ratio_A_2 = 1.0
            w2 = int(w / 2)
            B = AB.crop((0, 0, w2, h))
            A = AB.crop((w2, 0, w, h))
            # A = cv2.cvtColor(np.asarray(copy.deepcopy(A)), cv2.COLOR_RGB2BGR)
            # B = cv2.cvtColor(np.asarray(copy.deepcopy(B)), cv2.COLOR_RGB2BGR)
            # A = cv2.cvtColor(A.astype(np.uint8), cv2.COLOR_BGR2LAB)
            # A = np.expand_dims(A[:, :, 0], 2).repeat(3, axis=2)
            # B = cv2.cvtColor(B.astype(np.uint8), cv2.COLOR_BGR2LAB)
            # B = np.expand_dims(B[:, :, 0], 2).repeat(3, axis=2)
            # A = Image.fromarray(cv2.cvtColor(A.astype(np.uint8), cv2.COLOR_BGR2RGB)) 
            # B = Image.fromarray(cv2.cvtColor(B.astype(np.uint8), cv2.COLOR_BGR2RGB))
        '''

        ratio_mask_2 = ratio_A_2 = 1.0
        w2 = int(w / 2)
        B = AB.crop((0, 0, w2, h))
        A = AB.crop((w2, 0, w, h))
        A_copy = copy.deepcopy(A)
        B_copy = copy.deepcopy(B)
        
        A = cv2.cvtColor(np.asarray(copy.deepcopy(A)), cv2.COLOR_RGB2BGR)
        B = cv2.cvtColor(np.asarray(copy.deepcopy(B)), cv2.COLOR_RGB2BGR)
        # if random.random() > 0.5 or "Relight" in AB_path:
        A_LAB, B_LAB = cv2.cvtColor(A, cv2.COLOR_BGR2LAB), cv2.cvtColor(B, cv2.COLOR_BGR2LAB)
        ratio = random.choice(list(np.array(range(80, 120, 1)) / 100))
        A_LAB[:, :, 0] = np.clip(A_LAB[:, :, 0] * ratio, 0, 255)
        B_LAB[:, :, 0] = np.clip(B_LAB[:, :, 0] * ratio, 0, 255)
        A = cv2.cvtColor(A_LAB.astype(np.uint8), cv2.COLOR_LAB2BGR)
        B = cv2.cvtColor(B_LAB.astype(np.uint8), cv2.COLOR_LAB2BGR)
        # else:
        #     # print('augmented')
        #     augmented = self.transform_params_augment(image=A, gt=B)
        #     A = augmented['image']
        #     B = augmented['gt']
            # print('augmented done')
        A = Image.fromarray(cv2.cvtColor(A.astype(np.uint8), cv2.COLOR_BGR2RGB)) 
        B = Image.fromarray(cv2.cvtColor(B.astype(np.uint8), cv2.COLOR_BGR2RGB))
        # print('A and B done')

        # do_reight = False
        # if random.random() >= 0.67:
        #     max_shift = 30  # 最大色偏范围，可调
        #     delta_a = np.random.choice(np.arange(-max_shift, max_shift, 2))      # random.uniform(-max_shift, max_shift)
        #     delta_b = np.random.choice(np.arange(-max_shift, max_shift, 2))      # random.uniform(-max_shift, max_shift)
        #     A = cv2.cvtColor(np.asarray(copy.deepcopy(A)), cv2.COLOR_RGB2BGR)
        #     B = cv2.cvtColor(np.asarray(copy.deepcopy(B)), cv2.COLOR_RGB2BGR)
        #     A = self.random_color_lab(A, delta_a, delta_b)
        #     B = self.random_color_lab(B, delta_a, delta_b)
        #     A = Image.fromarray(cv2.cvtColor(A.astype(np.uint8), cv2.COLOR_BGR2RGB)) 
        #     B = Image.fromarray(cv2.cvtColor(B.astype(np.uint8), cv2.COLOR_BGR2RGB))
        #     do_reight = True
        
        # split AB image into A and B
        w, h = A.size

        # if random.random() > 0.5 and do_reight:
        #     A_h = A_copy.crop((0, 0, w // 2, h))
        #     B_h = B_copy.crop((0, 0, w // 2, h))
        #     A.paste(A_h, (0, 0, w//2, h))
        #     B.paste(B_h, (0, 0, w//2, h))
            
        
        # load face landmarks
        # source_image = cv2.cvtColor(np.asarray(copy.deepcopy(B)), cv2.COLOR_RGB2BGR)
        # light_mask = cv2.cvtColor(np.asarray(copy.deepcopy(A)), cv2.COLOR_RGB2BGR) / 255.0

        # eyes_mask = self.generate_eyes_mask(source_image.shape, face_landmarks)

        # leye_l, leye_r, reye_l, reye_r = self.get_eyes_corner_landmarks(face_landmarks, h, w)
        # leye_cx, leye_cy = (leye_l[0] + leye_r[0]) // 2, (leye_l[1] + leye_r[1]) // 2
        # reye_cx, reye_cy = (reye_l[0] + reye_r[0]) // 2, (reye_l[1] + reye_r[1]) // 2
        # leye_w, reye_w = leye_r[0] - leye_l[0], reye_r[0] - reye_l[0]
        
        # oval_ratio = random.uniform(0.4, 0.6)
        # ratio_l, ratio_r = oval_ratio * random.uniform(0.85, 1.2), oval_ratio * random.uniform(0.85, 1.2)
        # ellipse_mask_l, ellipse_bbox_l = self.generate_ellipse_mask(source_image.shape, (leye_cx, leye_cy), leye_w, ratio_l)
        # ellipse_mask_r, ellipse_bbox_r = self.generate_ellipse_mask(source_image.shape, (reye_cx, reye_cy), reye_w, ratio_r)
        # ellipse_mask = ellipse_mask_l + ellipse_mask_r

        # gradation_mask_l = self.generate_gradation_change_mask(source_image.shape, ellipse_bbox_l, (leye_cx, leye_cy))
        # gradation_mask_r = self.generate_gradation_change_mask(source_image.shape, ellipse_bbox_r, (reye_cx, reye_cy))
        # gradation_mask = gradation_mask_l + gradation_mask_r

        # source_image_lab = cv2.cvtColor(source_image, cv2.COLOR_BGR2Lab)
        # source_image_lightness = source_image_lab[:, :, 0].copy()

        # dark_mask_l = ellipse_mask_l * gradation_mask_l * light_mask

        # avg_ratio, std_ratio = random.uniform(0.2, 0.5), random.uniform(1.25, 2.0)
        # avg_ratio_l_L, std_ratio_l_L = avg_ratio * random.uniform(0.9, 1.1), std_ratio * random.uniform(0.9, 1.1)
        # avg_ratio_l_a, std_ratio_l_a, avg_ratio_l_b, std_ratio_l_b, mask_ratio = self.generate_change_Lab_param(avg_ratio)
        # avg_ratio_l, std_ratio_l = np.array([[avg_ratio_l_L], [avg_ratio_l_a], [avg_ratio_l_b]]), np.array([[std_ratio_l_L], [std_ratio_l_a], [std_ratio_l_b]])
        # transfered_lab = self.change_Lab(source_image_lab, dark_mask_l.astype(np.uint8)[:, :, 0], avg_ratio_l, std_ratio_l)
        # source_image_lightness = source_image_lightness * (1 - dark_mask_l[:, :, 0]) + source_image_lightness * dark_mask_l[:, :, 0] * ratio
        # dark_mask_l = cv2.GaussianBlur(dark_mask_l, (25, 25), 0, 0)
        # dark_mask_l = np.clip(dark_mask_l - eyes_mask, 0.0, 255.0)
        # dark_mask_l = (dark_mask_l) / 255.0 * mask_ratio
        # source_image_lab[:, :, 0] = source_image_lab[:, :, 0] * (1 - dark_mask_l[:, :, 0]) + transfered_lab[:, :, 0] * dark_mask_l[:, :, 0]
        
        # dark_mask_r = ellipse_mask_r * gradation_mask_r * light_mask
        # avg_ratio_r_L, std_ratio_r_L = avg_ratio * random.uniform(0.9, 1.1), std_ratio * random.uniform(0.9, 1.1)
        # avg_ratio_r_a, std_ratio_r_a, avg_ratio_r_b, std_ratio_r_b, mask_ratio = self.generate_change_Lab_param(avg_ratio)
        # avg_ratio_r, std_ratio_r = np.array([[avg_ratio_r_L], [avg_ratio_r_a], [avg_ratio_r_b]]), np.array([[std_ratio_r_L], [std_ratio_r_a], [std_ratio_r_b]])
        # source_image_lightness = source_image_lightness * (1 - dark_mask_r[:, :, 0]) + source_image_lightness * dark_mask_r[:, :, 0] * ratio
        # transfered_lab = self.change_Lab(source_image_lab, dark_mask_r.astype(np.uint8)[:, :, 0], avg_ratio_r, std_ratio_r)
        # dark_mask_r = cv2.GaussianBlur(dark_mask_r, (25, 25), 0, 0)
        # dark_mask_r = np.clip(dark_mask_r - eyes_mask, 0.0, 255.0)
        # dark_mask_r = (dark_mask_r) / 255.0 * mask_ratio
        # source_image_lab[:, :, 0] = source_image_lab[:, :, 0] * (1 - dark_mask_r[:, :, 0]) + transfered_lab[:, :, 0] * dark_mask_r[:, :, 0]

        # source_image_lab[:, :, 0] = source_image_lightness
        # source_image_bgr = cv2.cvtColor(source_image_lab.astype(np.uint8), cv2.COLOR_Lab2BGR)
        # A = Image.fromarray(cv2.cvtColor(source_image_bgr, cv2.COLOR_BGR2RGB)) 

        # augment by eye bbox
        '''
        eye_l_x, eye_l_y = int(face_landmarks[0, 0]), int(face_landmarks[0, 1])
        eye_r_x, eye_r_y = int(face_landmarks[1, 0]), int(face_landmarks[1, 1])
        eye_c_x, eye_c_y = (eye_l_x + eye_r_x) // 2, (eye_l_y + eye_r_y) // 2
        top_d, left_d, right_d = eye_c_y - bbox_ymin, eye_c_x - bbox_xmin, bbox_xmax - eye_c_x
        ratio = random.choice(list(np.array(range(85, 105, 1)) / 100))
        # print(ratio)
        pad_d = int(max(top_d, max(left_d, right_d)) * ratio)
        crop_xmin, crop_ymin = max(0, eye_c_x - pad_d), max(0, eye_c_y - pad_d * 0.4)
        crop_xmax, crop_ymax = min(eye_c_x + pad_d, w - 1), min(eye_c_y + pad_d * 0.8, h - 1)
        A = A.crop((crop_xmin, crop_ymin, crop_xmax, crop_ymax))
        B = B.crop((crop_xmin, crop_ymin, crop_xmax, crop_ymax))
        '''

        if AB_name in self.full_profile_files:
            pad_min, pad_max = 75, 100
        elif AB_name in self.profile_files:
            pad_min, pad_max = 85, 105
        else:
            pad_min, pad_max = 90, 105
        
        self.quad = self.ffhq_face_alignment(face_landmarks, pad_min, pad_max)
        eye_h, eye_w = int(np.sqrt(np.sum((self.quad[0] - self.quad[1])**2))), int(np.sqrt(np.sum((self.quad[0] - self.quad[3])**2)))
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

        M = np.zeros_like(A)

        A = Image.fromarray(A.astype(np.uint8)) 
        B = Image.fromarray(B.astype(np.uint8))
        M = Image.fromarray(M)

        # M = np.zeros((h, w, 3), dtype=np.uint8)
        # M = Image.fromarray(M)
        # M = M.crop((crop_xmin, crop_ymin, crop_xmax, crop_ymax))


        # square_bbox, mask_ymin, mask_ymax = self.get_eye_align_roi(B, AB_path)
        # A = A.crop((square_bbox['xmin'], square_bbox['ymin'], square_bbox['xmax'], square_bbox['ymax']))
        # B = B.crop((square_bbox['xmin'], square_bbox['ymin'], square_bbox['xmax'], square_bbox['ymax']))
        # M = np.zeros((h, w, 3), dtype=np.uint8)
        # M[mask_ymin:mask_ymax, square_bbox['xmin']:square_bbox['xmax'], :] = 255
        # M = Image.fromarray(cv2.cvtColor(M, cv2.COLOR_BGR2RGB)) 
        # M = M.crop((square_bbox['xmin'], square_bbox['ymin'], square_bbox['xmax'], square_bbox['ymax']))

        # print('ratio_mask: {}, ratio_A: {}'.format(ratio_mask, ratio_A))
        # A.save('A.png'), B.save('B.png'), M.save('M.png')
        # import pdb;pdb.set_trace()
        
        # M = self.get_roi_without_padding(M, square_bbox)
        bbox_w, bbox_h = A.size
        # if random.random() > 0.35:
        #     angle = np.random.randint(-13, 13)
        #     A_lt = A.crop((0, 0, 50, 50))
        #     A_rt = A.crop((bbox_w-100, 0, bbox_w, 100))
        #     A_rb = A.crop((bbox_w-100, bbox_h-100, bbox_w, bbox_h))
        #     A_lb = A.crop((0, bbox_h-50, 50, bbox_h))
        #     stat_lt, stat_rt = ImageStat.Stat(A_lt), ImageStat.Stat(A_rt)
        #     stat_rb, stat_lb = ImageStat.Stat(A_rb), ImageStat.Stat(A_lb)
        #     mean = ( int((stat_lt.mean[0] + stat_rt.mean[0] + stat_rb.mean[0] + stat_lb.mean[0]) / 4), 
        #                 int((stat_lt.mean[1] + stat_rt.mean[1] + stat_rb.mean[1] + stat_lb.mean[1]) / 4), 
        #                 int((stat_lt.mean[2] + stat_rt.mean[2] + stat_rb.mean[2] + stat_lb.mean[2]) / 4)
        #             )
        #     A = self.randn_rotate_and_center_crop(A, angle, mean, bbox_h)
        #     B = self.randn_rotate_and_center_crop(B, angle, mean, bbox_h)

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
        
        

        # diff = ImageChops.difference(A, B)
        # if diff.getbbox() is None:
        #     print("{}: A and B same".format(AB_path))
        # print(AB_path)
        # A_image = util.tensor2im(A)
        # B_image = util.tensor2im(B)
        # A_image.save(os.path.join('/mnt/liudawei/project/pytorch-CycleGAN-and-pix2pix/datasets/retouchs/crop/', AB_name))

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
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', default=300, type=int)
    parser.add_argument('--dataroot', default='/mnt/liudawei/dataset/DarkCircle/clean_data/FFHQR', type=str, help='train data path')
    # parser.add_argument('--phase', default='{"A":["RealA2", "RealA1"], "B": ["RealA2_Fusion_2", "RealA1_Fusion_2"]}', type=str, help='')
    parser.add_argument('--phase', default='train_align_7_align', type=str, help='')
    parser.add_argument('--max_dataset_size', type=int, default=float("inf"), help='Maximum number of samples allowed per dataset. If the dataset directory contains more than max_dataset_size, only a subset is loaded.')
    parser.add_argument('--input_nc', type=int, default=3, help='# of input image channels: 3 for RGB and 1 for grayscale')
    parser.add_argument('--output_nc', type=int, default=3, help='# of output image channels: 3 for RGB and 1 for grayscale')
    parser.add_argument('--direction', type=str, default='BtoA', help='AtoB or BtoA')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoint')
    args = parser.parse_args()
    aligndataset = AlignedDataset(args)
    bb = aligndataset[5]


