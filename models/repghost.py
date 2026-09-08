# @Author  : chengpeng.chen
# @Email   : chencp@live.com
"""
RepGhost: A Hardware-Efficient Ghost Module via Re-parameterization By Chengpeng Chen, Zichao Guo, Haien Zeng, Pengfei Xiong, and Jian Dong.
https://arxiv.org/abs/2211.06088

Segmentation encoder layout (depth=5, official blocks[9] expansion skipped):
  features[0]  3 ch     stride /1   (input passthrough)
  features[1]  stem+blk0 stride /2
  features[2]  blk1-2   stride /4
  features[3]  blk3-4   stride /8
  features[4]  blk5-6   stride /16
  features[5]  blk7-8   stride /32  (pre-expansion, blocks[9] excluded)

Pretrained weights: /mnt/data/liudawei/ckpt/RepGhostNet/
"""
import copy
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    'repghostnet_0_5x',
    'repghostnet_repid_0_5x',
    'repghostnet_norep_0_5x',
    'repghostnet_wo_0_5x',
    'repghostnet_0_58x',
    'repghostnet_0_8x',
    'repghostnet_1_0x',
    'repghostnet_1_11x',
    'repghostnet_1_3x',
    'repghostnet_1_5x',
    'repghostnet_2_0x',
    'repghostnet',
]


def _make_divisible(v, divisor, min_value=None):
    """
    This function is taken from the original tf repo.
    It ensures that all layers have a channel number that is divisible by 8
    It can be seen here:
    https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet/mobilenet.py
    """
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def hard_sigmoid(x, inplace: bool = False):
    if inplace:
        return x.add_(3.0).clamp_(0.0, 6.0).div_(6.0)
    else:
        return F.relu6(x + 3.0) / 6.0


class SqueezeExcite(nn.Module):
    def __init__(
        self,
        in_chs,
        se_ratio=0.25,
        reduced_base_chs=None,
        act_layer=nn.ReLU,
        gate_fn=hard_sigmoid,
        divisor=4,
        **_,
    ):
        super(SqueezeExcite, self).__init__()
        self.gate_fn = gate_fn
        reduced_chs = _make_divisible(
            (reduced_base_chs or in_chs) * se_ratio, divisor,
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_reduce = nn.Conv2d(in_chs, reduced_chs, 1, bias=True)
        self.act1 = act_layer(inplace=True)
        self.conv_expand = nn.Conv2d(reduced_chs, in_chs, 1, bias=True)

        self.apply(self.weights_init(init_type='xavier'))

    def weights_init(self, init_type='kaiming', gain=0.02):
        def init_func(m):
            classname = m.__class__.__name__
            if hasattr(m, 'weight') and (classname.find('Conv') != -1
                                        or classname.find('Linear') != -1):

                if init_type == 'normal':
                    nn.init.normal_(m.weight.data, 0.0, gain)
                elif init_type == 'xavier':
                    nn.init.xavier_normal_(m.weight.data, gain=gain)
                elif init_type == 'kaiming':
                    nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
                elif init_type == 'orthogonal':
                    nn.init.orthogonal_(m.weight.data, gain=gain)

                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)

            elif classname.find('BatchNorm2d') != -1:
                nn.init.normal_(m.weight.data, 1.0, gain)
                nn.init.constant_(m.bias.data, 0.0)

        return init_func

    def forward(self, x):
        x_se = self.avg_pool(x)
        x_se = self.conv_reduce(x_se)
        x_se = self.act1(x_se)
        x_se = self.conv_expand(x_se)
        x = x * self.gate_fn(x_se)
        return x


class ConvBnAct(nn.Module):
    def __init__(self, in_chs, out_chs, kernel_size, stride=1, act_layer=nn.ReLU):
        super(ConvBnAct, self).__init__()
        self.conv = nn.Conv2d(
            in_chs, out_chs, kernel_size, stride, kernel_size // 2, bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_chs)
        self.act1 = act_layer(inplace=True)

        self.apply(self.weights_init(init_type='xavier'))

    def weights_init(self, init_type='kaiming', gain=0.02):
        def init_func(m):
            classname = m.__class__.__name__
            if hasattr(m, 'weight') and (classname.find('Conv') != -1
                                        or classname.find('Linear') != -1):

                if init_type == 'normal':
                    nn.init.normal_(m.weight.data, 0.0, gain)
                elif init_type == 'xavier':
                    nn.init.xavier_normal_(m.weight.data, gain=gain)
                elif init_type == 'kaiming':
                    nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
                elif init_type == 'orthogonal':
                    nn.init.orthogonal_(m.weight.data, gain=gain)

                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)

            elif classname.find('BatchNorm2d') != -1:
                nn.init.normal_(m.weight.data, 1.0, gain)
                nn.init.constant_(m.bias.data, 0.0)

        return init_func

    def forward(self, x):
        x = self.conv(x)
        x = self.bn1(x)
        x = self.act1(x)
        return x


class RepGhostModule(nn.Module):
    def __init__(
        self, inp, oup, kernel_size=1, dw_size=3, stride=1, relu=True, deploy=False, reparam_bn=True, reparam_identity=False
    ):
        super(RepGhostModule, self).__init__()
        init_channels = oup
        new_channels = oup
        self.deploy = deploy

        self.primary_conv = nn.Sequential(
            nn.Conv2d(
                inp, init_channels, kernel_size, stride, kernel_size // 2, bias=False,
            ),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True) if relu else nn.Sequential(),
        )
        fusion_conv = []
        fusion_bn = []
        if not deploy and reparam_bn:
            fusion_conv.append(nn.Identity())
            fusion_bn.append(nn.BatchNorm2d(init_channels))
        if not deploy and reparam_identity:
            fusion_conv.append(nn.Identity())
            fusion_bn.append(nn.Identity())

        self.fusion_conv = nn.Sequential(*fusion_conv)
        self.fusion_bn = nn.Sequential(*fusion_bn)

        self.cheap_operation = nn.Sequential(
            nn.Conv2d(
                init_channels,
                new_channels,
                dw_size,
                1,
                dw_size // 2,
                groups=init_channels,
                bias=deploy,
            ),
            nn.BatchNorm2d(new_channels) if not deploy else nn.Sequential(),
            # nn.ReLU(inplace=True) if relu else nn.Sequential(),
        )
        if deploy:
            self.cheap_operation = self.cheap_operation[0]
        if relu:
            self.relu = nn.ReLU(inplace=False)
        else:
            self.relu = nn.Sequential()

        self.apply(self.weights_init(init_type='xavier'))

    def weights_init(self, init_type='kaiming', gain=0.02):
        def init_func(m):
            classname = m.__class__.__name__
            if hasattr(m, 'weight') and (classname.find('Conv') != -1
                                        or classname.find('Linear') != -1):

                if init_type == 'normal':
                    nn.init.normal_(m.weight.data, 0.0, gain)
                elif init_type == 'xavier':
                    nn.init.xavier_normal_(m.weight.data, gain=gain)
                elif init_type == 'kaiming':
                    nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
                elif init_type == 'orthogonal':
                    nn.init.orthogonal_(m.weight.data, gain=gain)

                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)

            elif classname.find('BatchNorm2d') != -1:
                nn.init.normal_(m.weight.data, 1.0, gain)
                nn.init.constant_(m.bias.data, 0.0)

        return init_func

    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        for conv, bn in zip(self.fusion_conv, self.fusion_bn):
            x2 = x2 + bn(conv(x1))
        return self.relu(x2)

    def get_equivalent_kernel_bias(self):
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.cheap_operation[0], self.cheap_operation[1])
        for conv, bn in zip(self.fusion_conv, self.fusion_bn):
            kernel, bias = self._fuse_bn_tensor(conv, bn, kernel3x3.shape[0], kernel3x3.device)
            kernel3x3 += self._pad_1x1_to_3x3_tensor(kernel)
            bias3x3 += bias
        return kernel3x3, bias3x3

    @staticmethod
    def _pad_1x1_to_3x3_tensor(kernel1x1):
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1, 1, 1, 1])

    @staticmethod
    def _fuse_bn_tensor(conv, bn, in_channels=None, device=None):
        in_channels = in_channels if in_channels else bn.running_mean.shape[0]
        device = device if device else bn.weight.device
        if isinstance(conv, nn.Conv2d):
            kernel = conv.weight
            assert conv.bias is None
        else:
            assert isinstance(conv, nn.Identity)
            kernel_value = np.zeros((in_channels, 1, 1, 1), dtype=np.float32)
            for i in range(in_channels):
                kernel_value[i, 0, 0, 0] = 1
            kernel = torch.from_numpy(kernel_value).to(device)

        if isinstance(bn, nn.BatchNorm2d):
            running_mean = bn.running_mean
            running_var = bn.running_var
            gamma = bn.weight
            beta = bn.bias
            eps = bn.eps
            std = (running_var + eps).sqrt()
            t = (gamma / std).reshape(-1, 1, 1, 1)
            return kernel * t, beta - running_mean * gamma / std
        assert isinstance(bn, nn.Identity)
        return kernel, torch.zeros(in_channels).to(kernel.device)

    def switch_to_deploy(self):
        if len(self.fusion_conv) == 0 and len(self.fusion_bn) == 0:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.cheap_operation = nn.Conv2d(in_channels=self.cheap_operation[0].in_channels,
                                         out_channels=self.cheap_operation[0].out_channels,
                                         kernel_size=self.cheap_operation[0].kernel_size,
                                         padding=self.cheap_operation[0].padding,
                                         dilation=self.cheap_operation[0].dilation,
                                         groups=self.cheap_operation[0].groups,
                                         bias=True)
        self.cheap_operation.weight.data = kernel
        self.cheap_operation.bias.data = bias
        self.__delattr__('fusion_conv')
        self.__delattr__('fusion_bn')
        self.fusion_conv = []
        self.fusion_bn = []
        self.deploy = True


class RepGhostBottleneck(nn.Module):
    """RepGhost bottleneck w/ optional SE"""

    def __init__(
        self,
        in_chs,
        mid_chs,
        out_chs,
        dw_kernel_size=3,
        stride=1,
        se_ratio=0.0,
        shortcut=True,
        reparam=True,
        reparam_bn=True,
        reparam_identity=False,
        deploy=False,
    ):
        super(RepGhostBottleneck, self).__init__()
        has_se = se_ratio is not None and se_ratio > 0.0
        self.stride = stride
        self.enable_shortcut = shortcut
        self.in_chs = in_chs
        self.out_chs = out_chs

        # Point-wise expansion
        self.ghost1 = RepGhostModule(
            in_chs,
            mid_chs,
            relu=True,
            reparam_bn=reparam and reparam_bn,
            reparam_identity=reparam and reparam_identity,
            deploy=deploy,
        )

        # Depth-wise convolution
        if self.stride > 1:
            self.conv_dw = nn.Conv2d(
                mid_chs,
                mid_chs,
                dw_kernel_size,
                stride=stride,
                padding=(dw_kernel_size - 1) // 2,
                groups=mid_chs,
                bias=False,
            )
            self.bn_dw = nn.BatchNorm2d(mid_chs)

        # Squeeze-and-excitation
        if has_se:
            self.se = SqueezeExcite(mid_chs, se_ratio=se_ratio)
        else:
            self.se = None

        # Point-wise linear projection
        self.ghost2 = RepGhostModule(
            mid_chs,
            out_chs,
            relu=False,
            reparam_bn=reparam and reparam_bn,
            reparam_identity=reparam and reparam_identity,
            deploy=deploy,
        )

        # shortcut
        if in_chs == out_chs and self.stride == 1:
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_chs,
                    in_chs,
                    dw_kernel_size,
                    stride=stride,
                    padding=(dw_kernel_size - 1) // 2,
                    groups=in_chs,
                    bias=False,
                ),
                nn.BatchNorm2d(in_chs),
                nn.Conv2d(
                    in_chs, out_chs, 1, stride=1,
                    padding=0, bias=False,
                ),
                nn.BatchNorm2d(out_chs),
            )

        self.apply(self.weights_init(init_type='xavier'))

    def weights_init(self, init_type='kaiming', gain=0.02):
        def init_func(m):
            classname = m.__class__.__name__
            if hasattr(m, 'weight') and (classname.find('Conv') != -1
                                        or classname.find('Linear') != -1):

                if init_type == 'normal':
                    nn.init.normal_(m.weight.data, 0.0, gain)
                elif init_type == 'xavier':
                    nn.init.xavier_normal_(m.weight.data, gain=gain)
                elif init_type == 'kaiming':
                    nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
                elif init_type == 'orthogonal':
                    nn.init.orthogonal_(m.weight.data, gain=gain)

                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)

            elif classname.find('BatchNorm2d') != -1:
                nn.init.normal_(m.weight.data, 1.0, gain)
                nn.init.constant_(m.bias.data, 0.0)

        return init_func

    def forward(self, x):
        residual = x

        # 1st repghost bottleneck
        x1 = self.ghost1(x)

        # Depth-wise convolution
        if self.stride > 1:
            x = self.conv_dw(x1)
            x = self.bn_dw(x)
        else:
            x = x1

        # Squeeze-and-excitation
        if self.se is not None:
            x = self.se(x)

        # 2nd repghost bottleneck
        x = self.ghost2(x)
        if not self.enable_shortcut and self.in_chs == self.out_chs and self.stride == 1:
            return x
        return x + self.shortcut(residual)


class RepGhostNet(nn.Module):
    def __init__(
        self,
        cfgs,
        out_channels,
        num_classes=1000,
        width=1.0,
        dropout=0.2,
        shortcut=True,
        reparam=True,
        reparam_bn=True,
        reparam_identity=False,
        deploy=False,
        depth=5,
        return_x32=False
    ) -> None:
        super(RepGhostNet, self).__init__()
        # super().__init__()

        # setting of inverted residual blocks
        self.cfgs = cfgs
        self.dropout = dropout
        self.num_classes = num_classes
        # The default segmentation interface ends at /16.  Construct /32 only
        # when it is explicitly requested so it cannot become unused in DDP.
        self.return_x32 = return_x32
        self._depth = min(depth, 5 if return_x32 else 4)
        self._in_channels = 3
        self._out_channels = out_channels

        # building first layer
        output_channel = _make_divisible(16 * width, 4)
        self.conv_stem = nn.Conv2d(3, output_channel, 3, 2, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(output_channel)
        self.act1 = nn.ReLU(inplace=True)
        input_channel = output_channel

        # building inverted residual blocks
        stages = []
        block = RepGhostBottleneck
        for cfg in self.cfgs:
            layers = []
            for k, exp_size, c, se_ratio, s in cfg:
                output_channel = _make_divisible(c * width, 4)
                hidden_channel = _make_divisible(exp_size * width, 4)
                layers.append(
                    block(
                        input_channel,
                        hidden_channel,
                        output_channel,
                        k,
                        s,
                        se_ratio=se_ratio,
                        shortcut=shortcut,
                        reparam=reparam,
                        reparam_bn=reparam_bn,
                        reparam_identity=reparam_identity,
                        deploy=deploy
                    ),
                )
                input_channel = output_channel
            stages.append(nn.Sequential(*layers))

        # Classification expansion (official blocks[9]) is unused for segmentation —
        # never register it, otherwise DDP fails with unused parameters.
        # Also drop backbone stages deeper than ``depth`` so truncated encoders
        # do not leave trainable but never-forwarded blocks.
        # stage depth → last blocks index: 1→0, 2→2, 3→4, 4→6, 5→8
        if depth < 1 or depth > 5:
            raise ValueError(f"RepGhostNet depth must be in [1, 5], got {depth}")
        last_block = {1: 0, 2: 2, 3: 4, 4: 6, 5: 8}[self._depth]
        self.blocks = nn.Sequential(*stages[: last_block + 1])

    def get_stages(self):
        """Map RepGhostNet blocks to /1~/16, optionally including /32.

        Blocks beyond the requested output depth (and the classification
        expansion) are not built.
        """
        stages = [
            nn.Identity(),
            nn.Sequential(self.conv_stem, self.bn1, self.act1, self.blocks[0]),
        ]
        if self._depth >= 2:
            stages.append(nn.Sequential(self.blocks[1], self.blocks[2]))
        if self._depth >= 3:
            stages.append(nn.Sequential(self.blocks[3], self.blocks[4]))
        if self._depth >= 4:
            stages.append(nn.Sequential(self.blocks[5], self.blocks[6]))
        if self._depth >= 5:
            stages.append(nn.Sequential(self.blocks[7], self.blocks[8]))
        return stages

    def forward(self, x):
        stages = self.get_stages()
        features = []
        for i in range(self._depth + 1):
            x = stages[i](x)
            features.append(x)
        return features

    def load_state_dict(self, state_dict, strict=False, **kwargs):
        """Load official RepGhostNet checkpoints; drop classification head keys."""
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        sd = {
            k.replace("module.", "", 1): v
            for k, v in state_dict.items()
        }
        enc_sd = {
            k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")
        }
        if enc_sd:
            sd = enc_sd

        drop_prefixes = ("conv_head.", "classifier.", "head.")
        model_sd = self.state_dict()
        filtered = {
            k: v for k, v in sd.items()
            if k in model_sd
            and model_sd[k].shape == v.shape
            and not k.startswith(drop_prefixes)
        }
        return super().load_state_dict(filtered, strict=False)

    def set_in_channels(self, in_channels, pretrained=True):
        """Change first convolution channels"""
        if in_channels == 3:
            return

        # self._in_channels = in_channels
        # self._out_channels = tuple([in_channels] + list(self._out_channels)[1:])
        # utils.patch_first_conv(
        #     model=self.stage0.rbr_conv,
        #     new_in_channels=in_channels,
        #     pretrained=pretrained,
        # )
        # utils.patch_first_conv(
        #     model=self.stage0.rbr_scale,
        #     new_in_channels=in_channels,
        #     pretrained=pretrained,
        # )

    def convert_to_deploy(self):
        repghost_model_convert(self, do_copy=False)


def repghost_model_convert(model:torch.nn.Module, save_path=None, do_copy=True):
    """
    taken from from https://github.com/DingXiaoH/RepVGG/blob/main/repvgg.py
    """
    if do_copy:
        model = copy.deepcopy(model)
    for module in model.modules():
        if hasattr(module, 'switch_to_deploy'):
            module.switch_to_deploy()
    if save_path is not None:
        torch.save(model.state_dict(), save_path)
    return model


def repghostnet(enable_se=True, **kwargs):
    """
    Constructs a RepGhostNet model
    """
    return RepGhostNet(_get_repghost_cfgs(enable_se), **kwargs)


def repghostnet_0_5x(**kwargs):
    return repghostnet(width=0.5, **kwargs)


def repghostnet_repid_0_5x(**kwargs):
    return repghostnet(width=0.5, reparam_bn=False, reparam_identity=True, **kwargs)


def repghostnet_norep_0_5x(**kwargs):
    return repghostnet(width=0.5, reparam=False, **kwargs)


def repghostnet_wo_0_5x(**kwargs):
    return repghostnet(width=0.5, shortcut=False, **kwargs)


def repghostnet_0_58x(**kwargs):
    return repghostnet(width=0.58, **kwargs)


def repghostnet_0_8x(**kwargs):
    return repghostnet(width=0.8, **kwargs)


def repghostnet_1_0x(**kwargs):
    return repghostnet(width=1.0, **kwargs)


def repghostnet_1_11x(**kwargs):
    return repghostnet(width=1.11, **kwargs)


def repghostnet_1_3x(**kwargs):
    return repghostnet(width=1.3, **kwargs)


def repghostnet_1_5x(**kwargs):
    return repghostnet(width=1.5, **kwargs)


def repghostnet_2_0x(**kwargs):
    return repghostnet(width=2.0, **kwargs)


# if __name__ == "__main__":
#     model = repghostnet_norep_0_5x().eval()
#     print(model)
#     input = torch.randn(1, 3, 224, 224)
#     # y = model(input)
#     # print(y.size())

#     import sys

#     sys.path.append("../")
#     from tools import cal_flops_params

#     flops, params = cal_flops_params(model, input_size=input.shape)

enable_se = False

_CKPT_DIR = "/mnt/data/liudawei/ckpt/RepGhostNet"
_IMAGENET_NORM = {
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "input_space": "RGB",
    "input_range": [0, 1],
}


def _get_repghost_cfgs(enable_se=True):
    """Official RepGhostNet block config (https://github.com/ChengpengChen/RepGhost)."""
    return [
        [[3, 8, 16, 0, 1]],
        [[3, 24, 24, 0, 2]],
        [[3, 36, 24, 0, 1]],
        [[5, 36, 40, 0.25 if enable_se else 0, 2]],
        [[5, 60, 40, 0.25 if enable_se else 0, 1]],
        [[3, 120, 80, 0, 2]],
        [
            [3, 100, 80, 0, 1],
            [3, 120, 80, 0, 1],
            [3, 120, 80, 0, 1],
            # [3, 240, 112, 0.25 if enable_se else 0, 1],
            # [3, 336, 112, 0.25 if enable_se else 0, 1],
        ],
        [[5, 336, 160, 0.25 if enable_se else 0, 2]],
        [
            [5, 480, 160, 0, 1],
            [5, 480, 160, 0.25 if enable_se else 0, 1],
            [5, 480, 160, 0, 1],
            [5, 480, 160, 0.25 if enable_se else 0, 1],
        ],
    ]


'''
return {
    0.5:  (3, 8,  12, 20, 40,  80),
    0.58: (3, 12, 16, 24, 48,  92),
    0.65: (3, 12, 16, 28, 52, 104),
    0.8:  (3, 12, 20, 32, 64, 128),
    1.0:  (3, 16, 24, 40, 80, 160),
    1.11: (3, 16, 28, 44, 88, 176),
    1.2:  (3, 20, 28, 48, 96, 192),
    1.3:  (3, 20, 32, 52, 104, 208),
    1.5:  (3, 24, 36, 60, 120, 240),
    2.0:  (3, 32, 48, 80, 160, 320),
}[width]
'''

def _seg_out_channels(width):
    """Per-stage channel counts for segmentation (blocks[9] expansion excluded)."""
    return {
        0.5: (3, 8, 12, 20, 40, 80),
        0.58: (3, 12, 16, 24, 48, 92),
        0.65: (3, 12, 16, 28, 52, 104),
        0.8: (3, 12, 20, 32, 64, 128),
        # 1.0: (3, 16, 24, 40, 112, 160),
        1.0: (3, 16, 24, 40, 80, 160),
        # 1.11: (3, 16, 28, 44, 124, 176),
        1.11: (3, 16, 28, 44, 88, 176),
        1.2: (3, 20, 28, 48, 96, 192),
        1.3: (3, 20, 32, 52, 104, 208),
        # 1.5: (3, 24, 36, 60, 168, 240),
        1.5: (3, 24, 36, 60, 120, 240),
        2.0: (3, 32, 48, 80, 160, 320),
    }[width]


def _build_repghost_encoder_entry(name, width, ckpt_filename=None):
    settings = {"imagenet": dict(_IMAGENET_NORM)}
    if ckpt_filename is not None:
        settings["imagenet"]["url"] = os.path.join(_CKPT_DIR, ckpt_filename)
    return {
        "encoder": RepGhostNet,
        "pretrained_settings": settings,
        "params": {
            "cfgs": _get_repghost_cfgs(enable_se),
            "out_channels": _seg_out_channels(width),
            "width": width,
        },
    }


_REPGHOST_VARIANTS = {
    "repghostnet_0_5x": (0.5, "repghostnet_0_5x_43M_66.95.pth"),
    "repghostnet_0_58x": (0.58, "repghostnet_0_58x_60M_68.94.pth"),
    "repghostnet_0_65x": (0.65, None),
    "repghostnet_0_8x": (0.8, "repghostnet_0_8x_96M_72.24.pth"),
    "repghostnet_1_0x": (1.0, "repghostnet_1_0x_142M_74.22.pth"),
    "repghostnet_1_11x": (1.11, "repghostnet_1_11x_170M_75.07.pth"),
    "repghostnet_1_2x": (1.2, None),
    "repghostnet_1_3x": (1.3, "repghostnet_1_3x_231M_76.37.pth"),
    "repghostnet_1_5x": (1.5, "repghostnet_1_5x_301M_77.45.pth"),
    "repghostnet_2_0x": (2.0, "repghostnet_2_0x_516M_78.81.pth"),
}

repghostnet_encoders = {
    name: _build_repghost_encoder_entry(name, width, ckpt)
    for name, (width, ckpt) in _REPGHOST_VARIANTS.items()
}
