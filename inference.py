import os
import torch
import torch.onnx
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from models.unet_deploy import UNet, IFNet_RepVGG_Retouch, IFNet_RepVGG_Retouch_ONNX
from models.repvgg import repvgg_model_convert
import numpy as np
import cv2
import onnx 
from onnxsim import simplify
import numpy as np
import onnxruntime



def ffhq_face_alignment(landmarks, bboxes):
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
    if np.hypot(*eye_to_eye) * 2.0 >= np.hypot(*eye_to_mouth) * 1.8:
        x *= np.hypot(*eye_to_eye) * 1.0     # 2.0 * 0.5
    else:
        x *= np.hypot(*eye_to_mouth) * 0.9     # 1.8 * 0.5
        
    y = np.flipud(x) * [-1, 1]

    c = eye_avg #+ eye_to_mouth * 0.1
    # c[0] = (bboxes[0, 0] + bboxes[0, 2]) / 2
    quad = np.stack([c - x - y * 0.4, c - x + y * 0.8, c + x + y * 0.8, c + x - y * 0.4])
    return quad


def transformation_from_points(self, points1, points2):
    c1 = np.mean(points1, axis=0)
    c2 = np.mean(points2, axis=0)
    points1 -= c1
    points2 -= c2
    s1 = np.std(points1)
    s2 = np.std(points2)
    points1 /= s1
    points2 /= s2
    U, S, Vt = np.linalg.svd(np.matmul(points1.T, points2))
    R = np.matmul(U, Vt).T

    return np.vstack(
        [
            np.hstack(((s2 / s1) * R, (c2.T - np.matmul((s2 / s1) * R, c1.T))[:, None])),
            np.matrix([0.0, 0.0, 1.0]),
        ]
    )


def init_torch(ckpt_path):
    net = IFNet_RepVGG_Retouch(input_nc=3)
    net.load_state_dict(torch.load(ckpt_path, map_location='cpu'), strict=True)
    net.eval()
    return net

def inference_torch(net, image, landmarks, bboxes):
    transform_params = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    retouching_size = (640, 384)
    standard_quad = np.array([
        [0, 0],                                               # 左上角
        [0, retouching_size[1] - 1],                          # 左下角
        [retouching_size[0] - 1, retouching_size[1] - 1],     # 右下角
        [retouching_size[0] - 1, 0]                           # 右上角
    ], dtype=np.float32)
    
    image_height, image_width = image.shape[0:2]

    # get eye roi
    quad = ffhq_face_alignment(landmarks, bboxes).astype(np.int32)      # quad[0, :]: left top / quad[1, :]: left bottom / quad[2, :]: right bottom / quad[3, :]: right top
    crop_xmin, crop_xmax = max(0, int(quad[:, 0].min())), min(int(quad[:, 0].max()), image_width - 1)
    crop_ymin, crop_ymax = max(0, int(quad[:, 1].min())), min(int(quad[:, 1].max()), image_height - 1)
    crop_tblr = (crop_ymin, crop_ymax, crop_xmin, crop_xmax)

    # crop eye roi image from full image
    image_crop = image[crop_ymin: crop_ymax, crop_xmin: crop_xmax, :]
    landmarks[:, 0] -= crop_xmin
    landmarks[:, 1] -= crop_ymin
    quad[:, 0] -= crop_xmin
    quad[:, 1] -= crop_ymin

    image_crop_height, image_crop_width = image_crop.shape[:2]

    # resize eye roi image downscale
    eye_h, eye_w = int(np.sqrt(np.sum((quad[0] - quad[1])**2))), int(np.sqrt(np.sum((quad[0] - quad[3])**2)))
    image_crop_resize = cv2.resize(image_crop, dsize=None, fx=retouching_size[0] / eye_w, 
                                    fy=retouching_size[1] / eye_h, interpolation=cv2.INTER_AREA)
    image_crop_resize_height, image_crop_resize_width = image_crop_resize.shape[:2]
    quad[:, 0] = quad[:, 0] * retouching_size[0] / eye_w
    quad[:, 1] = quad[:, 1] * retouching_size[1] / eye_h
    
    # rotate eye roi image
    points1, points2 = quad[0:3, :].astype(np.float32).copy(), standard_quad[0:3, :].copy()
    matrix = transformation_from_points(points1, points2)
    matrix_inv = np.linalg.inv(matrix)
    
    roi = cv2.warpAffine(
        image_crop_resize,
        matrix[:2],
        (int(retouching_size[0]), int(retouching_size[1])),
        None,
        flags=cv2.INTER_AREA,
        borderMode=cv2.BORDER_CONSTANT,
    )

    # preprocess input
    roi_pil = Image.fromarray(roi)
    retouching_roi = transform_params(roi_pil)
    retouching_roi = retouching_roi.cpu().numpy()
    import pdb; pdb.set_trace()
    
    return




'''
class EyeBagsRetouchTorch:
    def __init__(self, ckpt_dir: str ='./', ckpt_path: str = ''):
        self.ckpt_dir = ckpt_dir
        self.ckpt_path = ckpt_path
        self.ckpt_path = os.path.join(self.ckpt_dir, self.ckpt_path)
        self.   # (384, 224)   # (640, 384)   # (480, 288)  (384, 224)
        

        

        ################# init onnxruntime session #################
        self.retouching_neutralgrey_sess = onnxruntime.InferenceSession(self.ckpt_path, providers=['CUDAExecutionProvider'])
        self.retouching_neutralgrey_input_name = self.retouching_neutralgrey_sess.get_inputs()[0].name
        self.retouching_neutralgrey_output_name = [output.name for output in self.retouching_neutralgrey_sess.get_outputs()]
        #############################################################
    
    
    
    
    
    def __call__(self, image: np.array, landmarks: np.array, bboxes: np.array):
        # input:  image: format is RGB / landmarks: shape: (5, 2) / bboxes shape: (1, 4): [xmin, ymin, xmax, ymax]
        # output: result: format is RGB / crop_tblr = (crop_ymin, crop_ymax, crop_xmin, crop_xmax)

        image_height, image_width = image.shape[0:2]
        
        # get eye roi
        quad = self.ffhq_face_alignment(landmarks, bboxes).astype(np.int32)      # quad[0, :]: left top / quad[1, :]: left bottom / quad[2, :]: right bottom / quad[3, :]: right top
        crop_xmin, crop_xmax = max(0, int(quad[:, 0].min())), min(int(quad[:, 0].max()), image_width - 1)
        crop_ymin, crop_ymax = max(0, int(quad[:, 1].min())), min(int(quad[:, 1].max()), image_height - 1)
        crop_tblr = (crop_ymin, crop_ymax, crop_xmin, crop_xmax)
        
        # crop eye roi image from full image
        image_crop = image[crop_ymin: crop_ymax, crop_xmin: crop_xmax, :]
        landmarks[:, 0] -= crop_xmin
        landmarks[:, 1] -= crop_ymin
        quad[:, 0] -= crop_xmin
        quad[:, 1] -= crop_ymin
        
        image_crop_height, image_crop_width = image_crop.shape[:2]

        # resize eye roi image downscale
        eye_h, eye_w = int(np.sqrt(np.sum((quad[0] - quad[1])**2))), int(np.sqrt(np.sum((quad[0] - quad[3])**2)))
        image_crop_resize = cv2.resize(image_crop, dsize=None, fx=self.retouching_size[0] / eye_w, 
                                       fy=self.retouching_size[1] / eye_h, interpolation=cv2.INTER_AREA)
        image_crop_resize_height, image_crop_resize_width = image_crop_resize.shape[:2]
        quad[:, 0] = quad[:, 0] * self.retouching_size[0] / eye_w
        quad[:, 1] = quad[:, 1] * self.retouching_size[1] / eye_h
        
        # rotate eye roi image
        points1, points2 = quad[0:3, :].astype(np.float32).copy(), self.standard_quad[0:3, :].copy()
        matrix = self.transformation_from_points(points1, points2)
        matrix_inv = np.linalg.inv(matrix)
        
        roi = cv2.warpAffine(
            image_crop_resize,
            matrix[:2],
            (int(self.retouching_size[0]), int(self.retouching_size[1])),      # (eye_w, eye_h),         # 
            None,
            flags=cv2.INTER_AREA,
            borderMode=cv2.BORDER_CONSTANT,
        )

        # preprocess input
        roi_pil = Image.fromarray(roi)
        retouching_roi = self.transform_params(roi_pil)
        retouching_roi = retouching_roi.cpu().numpy()
        retouching_roi = np.expand_dims(retouching_roi, axis=0)
        
        ################# onnxruntime inference #################
        outputs = self.retouching_neutralgrey_sess.run(self.retouching_neutralgrey_output_name, 
                                                       {self.retouching_neutralgrey_input_name: retouching_roi})
        #########################################################
        output = outputs[0][0].transpose(1, 2, 0)

        image_ngray = cv2.warpAffine(
            output,
            matrix_inv[:2],
            (image_crop_resize_width, image_crop_resize_height),     # (image_crop_width, image_crop_height), 
            None,
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.5, 0.5, 0.5)
        )
        image_ngray_resize = cv2.resize(image_ngray, (image_crop_width, image_crop_height), interpolation=cv2.INTER_LANCZOS4)
        
        image_input = image_crop / 255.0
        image_pred = (1 - 2 * image_ngray_resize) * image_input * image_input + 2 * image_ngray_resize * image_input
        result = (np.clip(image_pred, 0.0, 1.0) * 255.0).astype(np.uint8)
        return result, crop_tblr
'''


def roi_to_tensor(img):
    img = torch.from_numpy(img.transpose((2, 0, 1)))[None, ...]
    return img

def preprocess_roi(img):
    img = img.float() / 255.0
    img = (img - 0.5) * 2
    return img

def get_roi_without_padding(img, bbox):
    crop_t = max(bbox['y1'], 0)
    crop_b = min(bbox['y2'], img.shape[0])
    crop_l = max(bbox['x1'], 0)
    crop_r = min(bbox['x2'], img.shape[1])
    roi = img[crop_t:crop_b, crop_l:crop_r]
    return roi, 0, [crop_t, crop_b, crop_l, crop_r]


def do_torch2onnx(net, export_onnx_file, input_size):
    torch.onnx.export(net,  # 待转换的网络模型和参数
                      torch.randn(input_size, device='cpu'), # 虚拟的输入，用于确定输入尺寸和推理计算图每个节点的尺寸
                      export_onnx_file,                          # 输出文件的名称
                      verbose=False,                             # 是否以字符串的形式显示计算图
                      input_names=["input"],                     # + ["params_%d"%i for i in range(120)],  # 输入节点的名称，这里也可以给一个list，list中名称分别对应每一层可学习的参数，便于后续查询
                      output_names=["output"],                   # 输出节点的名称
                      opset_version=11,                          # onnx 支持采用的operator set, 应该和pytorch版本相关，目前我这里最高支持10
                      do_constant_folding=True,                  # 是否压缩常量
    )

    # simplify onnx model
    onnx_model = onnx.load(export_onnx_file)
    model_simp, check = simplify(onnx_model)
    onnx.save(model_simp, export_onnx_file)


def convert_repvgg_train2deploy(net, source_path, target_path):
    net.load_state_dict(torch.load(source_path, map_location='cpu'), strict=True)
    net.eval()
    repvgg_model_convert(net, target_path, do_copy=True)





if __name__ == "__main__":
    import copy
    import torchlm
    from torchlm.tools import faceboxesv2
    from torchlm.models import pipnet

    torchlm.runtime.bind(faceboxesv2(device="cuda"))
    torchlm.runtime.bind(pipnet(
        backbone="resnet18", 
        pretrained=True, 
        num_nb=10, 
        num_lms=98, 
        net_stride=32, 
        input_size=256, 
        meanface_type="wflw", 
        map_location="cpu", 
        checkpoint=None
    ))

    net = init_torch("/home/zhangdawei/project/pytorch-CycleGAN-and-pix2pix/checkpoints/retouchs_pix2pix_darkcircle_internet_istock_repvgg_wc_profile_relight_2/104_net_G.pth")

    image_dir = "/mnt/liudawei/project/NeutralGreyRetouching/test_input/dark_cycle_profile"
    for root, dirs, files in os.walk(image_dir):
        files.sort()
        for i, filename in enumerate(files):
            basename, _ = os.path.splitext(filename)

            print("{} / {}: {}".format(i, len(files), filename))
            
            image = cv2.imread(os.path.join(root, filename), cv2.IMREAD_COLOR)
            # cv2.imwrite("../../image.jpg", image)

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image2 = copy.deepcopy(image)
            
            h, w = image.shape[:2]

            landmarks, bboxes = torchlm.runtime.forward(image)
            if len(landmarks) == 0:
                continue
            
            landmarks5 = np.zeros((5, 2), dtype=np.float32)
            landmarks5[0] = landmarks[0][96]
            landmarks5[1] = landmarks[0][97]
            landmarks5[2] = landmarks[0][57]
            landmarks5[3] = landmarks[0][76]
            landmarks5[4] = landmarks[0][82]

            result, crop_tblr = inference_torch(net, image, landmarks5, bboxes[:, 0:4])