import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_, DropPath
from timm.models.registry import register_model
import onnx 
from onnxsim import simplify
import numpy as np
import onnxruntime


class Block(nn.Module):
    r""" ConvNeXt Block. There are two equivalent implementations:
    (1) DwConv -> LayerNorm (channels_first) -> 1x1 Conv -> GELU -> 1x1 Conv; all in (N, C, H, W)
    (2) DwConv -> Permute to (N, H, W, C); LayerNorm (channels_last) -> Linear -> GELU -> Linear; Permute back
    We use (2) as we find it slightly faster in PyTorch
    
    Args:
        dim (int): Number of input channels.
        drop_path (float): Stochastic depth rate. Default: 0.0
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
    """
    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim) # depthwise conv
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim) # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)), 
                                    requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1) # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2) # (N, H, W, C) -> (N, C, H, W)

        x = input + self.drop_path(x)
        return x


class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first. 
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with 
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs 
    with shape (batch_size, channels, height, width).
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError 
        self.normalized_shape = (normalized_shape, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            import pdb;pdb.set_trace()
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x
        

# unet model
# class in_convnext(nn.Module):

#     def __init__(self, in_ch):
#         super(in_convnext, self).__init__()
#         # self.conv = double_conv(in_ch, out_ch)
#         self.conv = Block(dim=in_ch)

#     def forward(self, x):
#         x = self.conv(x)
#         return x


class down_convnext(nn.Module):

    def __init__(self, in_ch, out_ch):
        super(down_convnext, self).__init__()
        # self.mpconv = nn.Sequential(
        #     nn.MaxPool2d(2), double_conv(in_ch, out_ch))
        # self.mpconv = double_conv(in_ch, out_ch, stride=2)

        self.ln_layer = LayerNorm(in_ch, eps=1e-6, data_format="channels_first"),
        self.stride_layer = nn.Conv2d(in_ch, out_ch, kernel_size=2, stride=2),
        self.mpconv = Block(dim=out_ch)

    def forward(self, x):
        
        x = self.ln_layer(x)
        x = self.stride_layer(x)
        x = self.mpconv(x)
        return x


class up_convnext(nn.Module):

    def __init__(self, in_ch, out_ch, merge_mode='concat', bilinear=True):
        super(up_convnext, self).__init__()
        self.merge_mode = merge_mode

        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)

        # self.conv = double_conv(in_ch, out_ch)
        self.conv = Block(dim=in_ch)
        self.ln_layer = LayerNorm(in_ch, eps=1e-6, data_format="channels_first"),
        self.stride_layer = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1),

    def forward(self, x1, x2):
        x1 = self.up(x1)

        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(
            x1,
            (diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2))

        if self.merge_mode == 'sum':
            x = x2 + x1
        else:
            x = torch.cat([x2, x1], dim=1)
        
        x = self.conv(x)
        x = self.ln_layer(x)
        x = self.stride_layer(x)
        return x


class out_convnext(nn.Module):

    def __init__(self, in_ch, out_ch):
        super(out_convnext, self).__init__()
        # self.conv = nn.Conv2d(in_ch, out_ch, 1)
        self.conv = Block(dim=in_ch)
        self.ln_layer = LayerNorm(in_ch, eps=1e-6, data_format="channels_first"),
        self.stride_layer = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1),

    def forward(self, x):
        x = self.conv(x)
        x = self.ln_layer(x)
        x = self.stride_layer(x)
        return x
    


if __name__ == "__main__":
    net = down_convnext(in_ch=32, out_ch=64).to('cpu')
    ######## convert pth to onnx
    export_onnx_file = "./down_convnext.onnx"
    torch.onnx.export(net,                                          # 待转换的网络模型和参数
                      torch.randn(1, 32, 480, 640, device='cpu'),    # 虚拟的输入，用于确定输入尺寸和推理计算图每个节点的尺寸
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