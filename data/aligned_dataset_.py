import os
from data.base_dataset import BaseDataset, get_params, get_transform
from data.image_folder import make_dataset
from PIL import Image
import csv
from util import util


class AlignedDataset(BaseDataset):
    """A dataset class for paired image dataset.

    It assumes that the directory '/path/to/data/train' contains image pairs in the form of {A,B}.
    During test time, you need to prepare a directory '/path/to/data/test'.
    """

    def __init__(self, opt):
        """Initialize this dataset class.

        Parameters:
            opt (Option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseDataset.__init__(self, opt)
        self.dir_AB = os.path.join(opt.dataroot, opt.phase)  # get the image directory
        self.AB_paths = sorted(make_dataset(self.dir_AB, opt.max_dataset_size))  # get image paths
        assert(self.opt.load_size >= self.opt.crop_size)   # crop_size should be smaller than the size of loaded image
        self.input_nc = self.opt.output_nc if self.opt.direction == 'BtoA' else self.opt.input_nc
        self.output_nc = self.opt.input_nc if self.opt.direction == 'BtoA' else self.opt.output_nc
        
        self.file_face_bboxes = os.path.join(opt.dataroot, 'face_bboxes.csv')
        # self.file_face_bboxes = os.path.join('/mnt/liudawei/project/pytorch-CycleGAN-and-pix2pix/datasets/retouchs/face_bboxes.csv')
        self.face_bboxes = {}
        if os.path.exists(self.file_face_bboxes):
            with open(self.file_face_bboxes, encoding='utf-8-sig') as f:
                for row in csv.reader(f, skipinitialspace=True):
                    self.face_bboxes[row[0]] = [int(row[1]), int(row[2]), int(row[3]), int(row[4])]      # xmin, ymin, xmax, ymax

        self.dir_M = os.path.join(opt.dataroot, 'mask')

    def augment_data(self, AB_path):
        AB_dir, AB_name = os.path.split(AB_path)
        AB_name_pre, AB_name_post = os.path.splitext(AB_name)
        AB_name = AB_name_pre.split('_')[0] + AB_name_post
        face_xmin, face_ymin, face_xmax, face_ymax = self.face_bboxes[AB_name]
        face_width, face_height = face_xmax - face_xmin, face_ymax - face_ymin
        face_center = ((face_xmin + face_xmax) / 2, (face_ymin + face_ymax) / 2)
        square_length = face_height if face_height > face_width else face_width
        enlarge_ratio = 1.15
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
        A_name = AB_name_pre.split('_')[0] + AB_name_post

        AB = Image.open(AB_path).convert('RGB')
        # split AB image into A and B
        w, h = AB.size
        w2 = int(w / 2)
        A = AB.crop((0, 0, w2, h))
        B = AB.crop((w2, 0, w, h))
        # load mask
        M_path = os.path.join(self.dir_M, A_name)
        M = Image.open(M_path) 

        # augment by face bbox
        square_bbox, AB_name = self.augment_data(AB_path)
        A = self.get_roi_without_padding(A, square_bbox)
        B = self.get_roi_without_padding(B, square_bbox)
        M = self.get_roi_without_padding(M, square_bbox)
        
        # print(AB_path)
        # A_image = util.tensor2im(A)
        # B_image = util.tensor2im(B)
        # A_image.save(os.path.join('/mnt/liudawei/project/pytorch-CycleGAN-and-pix2pix/datasets/retouchs/crop/', AB_name))

        # apply the same transform to both A and B
        transform_params = get_params(self.opt, A.size)
        A_transform = get_transform(self.opt, transform_params, grayscale=(self.input_nc == 1))
        B_transform = get_transform(self.opt, transform_params, grayscale=(self.output_nc == 1))

        A = A_transform(A)
        B = B_transform(B)

        return {'A': A, 'B': B, 'A_paths': AB_path, 'B_paths': AB_path}

    def __len__(self):
        """Return the total number of images in the dataset."""
        return len(self.AB_paths)
