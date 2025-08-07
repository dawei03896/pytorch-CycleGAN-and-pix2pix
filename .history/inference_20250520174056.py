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


def do_torch2onnx(net, image_pil, export_onnx_file, input_size, do_wrinkle=False):
    transform_params = transforms.Compose([
                transforms.Resize([input_size[0], input_size[1]]),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    image_w, image_h = image_pil.size
    
    # convert pil image to torch tensor
    if do_wrinkle:
        image_cv2 = np.array(image_pil)
        image_G = cv2.GaussianBlur(image_cv2, (21, 21), 5)
        # target = image_one.astype(np.float32) + image_G.astype(np.float32)
        target = (1 - image_cv2.astype(np.float32) / (1 + image_G.astype(np.float32))) * 255
        target = np.clip(target, 0.0, 255.0)
        target = np.max(target, axis=2)
        target = np.expand_dims(target, 2).repeat(3, axis=2)
        target = target.astype(np.uint8)

    input_roi = transform_params(image_pil).to('cpu')
    input_roi = torch.unsqueeze(input_roi, 0)
    
    # inference torch model
    with torch.no_grad():
        pred_image = net(input_roi)
        pred_image = pred_image.cpu().numpy()
    
    pred_image = pred_image[0].transpose(1, 2, 0)
    pred_image = cv2.resize(pred_image, (image_w, image_h), interpolation=cv2.INTER_CUBIC)

    roi = np.array(image_pil) / 255.0
    pred = (1 - 2 * pred_image) * roi * roi + 2 * pred_image * roi
    pred = np.clip(pred, 0.0, 1.0)
    pred = (pred * 255.0).astype(np.uint8)
    # cv2.imwrite("pytorch_out.jpg", cv2.cvtColor(np.asarray(pred), cv2.COLOR_RGB2BGR))
    cv2.imwrite("pytorch_out.jpg", pred)
    
    ######## convert pth to onnx
    torch.onnx.export(net,                                          # 待转换的网络模型和参数
                      input_roi,                                    # 虚拟的输入，用于确定输入尺寸和推理计算图每个节点的尺寸
                      export_onnx_file,                             # 输出文件的名称
                      verbose=False,                                # 是否以字符串的形式显示计算图
                      input_names=["input"],                        # + ["params_%d"%i for i in range(120)],  # 输入节点的名称，这里也可以给一个list，list中名称分别对应每一层可学习的参数，便于后续查询
                      output_names=["output"],                      # 输出节点的名称
                      opset_version=11,                             # onnx 支持采用的operator set, 应该和pytorch版本相关，目前我这里最高支持10
                      do_constant_folding=True,                     # 是否压缩常量
    )
    
    ######## simplify onnx model
    onnx_model = onnx.load(export_onnx_file)
    model_simp, check = simplify(onnx_model)
    onnx.save(model_simp, export_onnx_file)

    retouching_neutralgrey_sess = onnxruntime.InferenceSession(export_onnx_file, providers=['CPUExecutionProvider'])
    retouching_neutralgrey_input_name = retouching_neutralgrey_sess.get_inputs()[0].name
    retouching_neutralgrey_output_name = [output.name for output in retouching_neutralgrey_sess.get_outputs()]

    input_roi = input_roi.cpu().numpy()
    outputs = retouching_neutralgrey_sess.run(retouching_neutralgrey_output_name, {retouching_neutralgrey_input_name: input_roi})
    output = outputs[0]
    output = output[0].transpose(1, 2, 0)
    output = cv2.resize(output, (image_w, image_h), interpolation=cv2.INTER_CUBIC)
    pred = (1 - 2 * output) * roi * roi + 2 * output * roi
    pred = np.clip(pred, 0.0, 1.0)
    pred = (pred * 255.0).astype(np.uint8)
    # cv2.imwrite("onnx_out.jpg", cv2.cvtColor(np.asarray(pred), cv2.COLOR_RGB2BGR))
    cv2.imwrite("onnx_out.jpg", pred)

    print(np.mean(pred_image - outputs[0]))


def convert_repvgg_train2deploy(net, source_path, target_path):
    net.load_state_dict(torch.load(source_path, map_location='cpu'), strict=True)
    net.eval()
    repvgg_model_convert(net, target_path, do_copy=True)


if __name__ == "__main__":
    # input_image_file = f'/mnt/liudawei/project/modelscope/skin_retouching_examples_1.jpg'
    # output_image_file = f'/mnt/liudawei/project/pytorch-CycleGAN-and-pix2pix/inference.png'
    # input_torch_file = f'/mnt/liudawei/project/pytorch-CycleGAN-and-pix2pix/checkpoints/retouchs_pix2pix/latest_net_G.pth'

    # input_size = (512, 512)
    # image_list = []
    # if os.path.isdir(input_image_file):
    #     for root, dirs, files in os.walk(input_image_file):
    #         if len(files) <= 0:
    #             continue

    #         image_list += files
    # else:
    #     image_list.append(input_image_file)

    # net = UNet(3, 3).to('cpu')
    # net.load_state_dict(torch.load(input_torch_file, map_location='cpu'), strict=True)
    # net.eval()

    # # bbox = {'x1': -34, 'x2': 662, 'y1': 72, 'y2': 769}
    # # bbox = {'x1': 120, 'x2': 520, 'y1': 140, 'y2': 650}
    # # for fname in image_list:
    # #     input_image_source = np.array(Image.open(fname))
    # #     roi, expand, crop_tblr = get_roi_without_padding(input_image_source, bbox)
    # #     input_image_roi = roi_to_tensor(roi).cuda()
    # #     input_image_roi = preprocess_roi(input_image_roi)
    # #     input_image_convert = F.interpolate(input_image_roi, input_size, mode='bicubic')
    # #     with torch.no_grad():
    # #         pred_mg = net(input_image_convert)  # value: -1 ~ 1
    # #         pred_mg = ((pred_mg.permute(0, 2, 3, 1).cpu().numpy() / 2 + 0.5) * 255)[0].astype('uint8')
    # #         pred_mg = Image.fromarray(pred_mg)
    # #         pred_mg = pred_mg.resize((roi.shape[1], roi.shape[0]))
    # #         pred_mg.save(output_image_file)


    # # convert pth to onnx
    # export_onnx_file = "./face_retouch_pix2pix.onnx"
    # torch.onnx.export(net,  # 待转换的网络模型和参数
    #                   torch.randn(1, 3, 512, 512, device='cpu'), # 虚拟的输入，用于确定输入尺寸和推理计算图每个节点的尺寸
    #                   export_onnx_file,                          # 输出文件的名称
    #                   verbose=False,                             # 是否以字符串的形式显示计算图
    #                   input_names=["input"],                     # + ["params_%d"%i for i in range(120)],  # 输入节点的名称，这里也可以给一个list，list中名称分别对应每一层可学习的参数，便于后续查询
    #                   output_names=["output"],                   # 输出节点的名称
    #                   opset_version=11,                          # onnx 支持采用的operator set, 应该和pytorch版本相关，目前我这里最高支持10
    #                   do_constant_folding=True,                  # 是否压缩常量
    # )

    # # simplify onnx model
    # onnx_model = onnx.load(export_onnx_file)
    # model_simp, check = simplify(onnx_model)
    # onnx.save(model_simp, export_onnx_file)


    # net = IFNet_RepVGG_Retouch(input_nc=4)
    # source_path = "/home/zhangdawei/project/pytorch-CycleGAN-and-pix2pix/checkpoints/retouchs_pix2pix_wrinkles_eye_repvgg_istock/438_net_G.pth"
    # target_path = "/mnt/liudawei/project/NeutralGreyRetouching/ckpt/wrinkle_retouching/server/torch/438_net_G_convert.pth"
    # convert_repvgg_train2deploy(net, source_path, target_path)

    net = IFNet_RepVGG_Retouch_ONNX(input_nc=4, deploy=True)
    net.load_state_dict(torch.load("/mnt/liudawei/project/NeutralGreyRetouching/ckpt/wrinkle_retouching/server/torch/438_net_G_convert.pth", map_location='cpu'), strict=True)
    net.eval()
    export_onnx_file = "/mnt/liudawei/project/NeutralGreyRetouching/ckpt/wrinkle_retouching/server/onnx/438_net_G_convert.onnx"
    input_size = (640, 512)
    image_pil = Image.fromarray(cv2.imread("/mnt/liudawei/project/NeutralGreyRetouching/skin_onnx_model_test.jpg"))
    do_torch2onnx(net, image_pil, export_onnx_file, input_size)