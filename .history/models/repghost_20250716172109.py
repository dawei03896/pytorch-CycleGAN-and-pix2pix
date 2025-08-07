# @Author  : chengpeng.chen
# @Email   : chencp@live.com
"""
RepGhost: A Hardware-Efficient Ghost Module via Re-parameterization By Chengpeng Chen, Zichao Guo, Haien Zeng, Pengfei Xiong, and Jian Dong.
https://arxiv.org/abs/2211.06088
"""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import onnx
from onnxsim import simplify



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
    

class lrelu_agc:
    """
    The lrelu layer with alpha, gain and clamp
    """

    def __init__(self, alpha=0.2, gain=1, clamp=None):
        self.alpha = alpha
        if gain == 'sqrt_2':
            self.gain = np.sqrt(2)
        else:
            self.gain = gain
        self.clamp = clamp

    def __call__(self, x, gain=1):
        x = F.leaky_relu(x, negative_slope=self.alpha, inplace=True)
        act_gain = self.gain * gain
        act_clamp = self.clamp * gain if self.clamp is not None else None
        if act_gain != 1:
            x = x * act_gain
        if act_clamp is not None:
            x = x.clamp(-act_clamp, act_clamp)
        return x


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
            self.relu = lrelu_agc(alpha=0.2, gain='sqrt_2', clamp=256) # nn.ReLU(inplace=False)
        else:
            self.relu = nn.Sequential()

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
        num_classes=1000,
        width=1.0,
        dropout=0.2,
        shortcut=True,
        reparam=True,
        reparam_bn=True,
        reparam_identity=False,
        deploy=False,
    ):
        super(RepGhostNet, self).__init__()
        # setting of inverted residual blocks
        self.cfgs = cfgs
        self.dropout = dropout
        self.num_classes = num_classes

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

        output_channel = _make_divisible(exp_size * width * 2, 4)
        
        stages.append(
            nn.Sequential(
                ConvBnAct(input_channel, output_channel, 1),
            ),
        )
        input_channel = output_channel

        self.blocks = nn.Sequential(*stages)

        # building last several layers
        # output_channel = 1280
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        # self.conv_head = nn.Conv2d(
        #     input_channel, output_channel, 1, 1, 0, bias=True,
        # )
        # self.act2 = nn.ReLU(inplace=True)
        # self.classifier = nn.Linear(output_channel, num_classes)

        import pdb;pdb.set_trace()

    # def forward(self, x):
    #     x = self.conv_stem(x)
    #     x = self.bn1(x)
    #     x = self.act1(x)
    #     # x = self.blocks(x)
    #     x = self.global_pool(x)
    #     # x = self.conv_head(x)
    #     # x = self.act2(x)
    #     # x = x.view(x.size(0), -1)
    #     # if self.dropout > 0.0:
    #     #     x = F.dropout(x, p=self.dropout, training=self.training)
    #     # x = self.classifier(x)
    #     return x

    def forward(self, x):
        features = []
        
        x = self.conv_stem(x)
        x = self.bn1(x)
        x = self.act1(x)
        # x = self.blocks(x)
        x = self.blocks[0](x)       # 224
        features.append(x)
        x = self.blocks[1](x)       # 112
        x = self.blocks[2](x)       # 112
        features.append(x)
        x = self.blocks[3](x)       # 56
        x = self.blocks[4](x)       # 56
        features.append(x)
        x = self.blocks[5](x)       # 28
        x = self.blocks[6](x)       # 28
        features.append(x)
        x = self.blocks[7](x)       # 14
        x = self.blocks[8](x)       # 14

        import pdb;pdb.set_trace()

        x = self.global_pool(x)
        # x = self.conv_head(x)
        # x = self.act2(x)
        # x = x.view(x.size(0), -1)
        # if self.dropout > 0.0:
        #     x = F.dropout(x, p=self.dropout, training=self.training)
        # x = self.classifier(x)
        return x

    def convert_to_deploy(self):
        repghost_model_convert(self, do_copy=False)


class RepGhostNet2(nn.Module):
    def __init__(
        self,
        cfgs,
        num_classes=1000,
        width=1.0,
        dropout=0.2,
        shortcut=True,
        reparam=True,
        reparam_bn=True,
        reparam_identity=False,
        deploy=False,
        depth=5
    ) -> None:
        super(RepGhostNet2, self).__init__()

        # setting of inverted residual blocks
        self.cfgs = cfgs
        self.dropout = dropout
        self.num_classes = num_classes
        self._depth = depth

        # building first layer
        output_channel = _make_divisible(16 * width, 4)
        # self.conv_stem = nn.Conv2d(3, output_channel, 3, 2, 1, bias=False)
        # self.bn1 = nn.BatchNorm2d(output_channel)
        # self.act1 = nn.ReLU(inplace=True)
        
        # self.stages = []
        self.stage0 = nn.Sequential(
            nn.Conv2d(3, output_channel, 3, 2, 1, bias=False),
            nn.BatchNorm2d(output_channel),
            nn.ReLU(inplace=True)
        )
        input_channel = output_channel
        
        # stage1
        self.stage1, input_channel = self._make_stage(
            self.cfgs[0:1], width, shortcut, reparam, reparam_bn, reparam_identity, deploy, input_channel)
        self.stage0 = self.stage0 + self.stage1

        # stage2
        self.stage1, input_channel = self._make_stage(
            self.cfgs[1:3], width, shortcut, reparam, reparam_bn, reparam_identity, deploy, input_channel)
        
        # stage3
        self.stage2, input_channel = self._make_stage(
            self.cfgs[3:5], width, shortcut, reparam, reparam_bn, reparam_identity, deploy, input_channel)
        
        # stage4
        self.stage3, input_channel = self._make_stage(
            self.cfgs[5:7], width, shortcut, reparam, reparam_bn, reparam_identity, deploy, input_channel)
        
        # stage5
        self.stage4, input_channel = self._make_stage(
            self.cfgs[7:9], width, shortcut, reparam, reparam_bn, reparam_identity, deploy, input_channel)
        
        # exp_size = self.cfgs[8][3][1]
        # output_channel = _make_divisible(exp_size * width * 2, 4)
        self.stage6 = nn.Sequential(
                ConvBnAct(input_channel, input_channel, 1),
        )
        self.stage4 = nn.Sequential(*(list(self.stage4.children()) + list(self.stage6.children())))

        input_channel = output_channel
        
        # building last several layers
        # output_channel = 1280
        # self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        # self.conv_head = nn.Conv2d(
        #     input_channel, output_channel, 1, 1, 0, bias=True,
        # )
        # self.act2 = nn.ReLU(inplace=True)
        # self.classifier = nn.Linear(output_channel, num_classes)

    def _make_stage(
        self, cfgs, width, shortcut, reparam, reparam_bn, reparam_identity, deploy, input_channel
    ) -> nn.Sequential:
        layers = []
        for cfg in cfgs:
            for k, exp_size, c, se_ratio, s in cfg:
                output_channel = _make_divisible(c * width, 4)
                hidden_channel = _make_divisible(exp_size * width, 4)
                layers.append(
                    RepGhostBottleneck(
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
        return nn.Sequential(*layers), input_channel
    
    def get_stages(self):
        return [
            nn.Identity(),
            self.stage0,
            self.stage1,
            self.stage2,
            self.stage3,
            self.stage4,
        ]

    def forward(self, x):
        stages = self.get_stages()
        # features = []
        for i in range(self._depth + 1):
            import pdb;pdb.set_trace()
            x = stages[i](x)
            # features.append(x)
        return x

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
    cfgs = [
        # k, t, c, SE, s
        # stage1
        [[3, 8, 16, 0, 1]],
        # stage2
        [[3, 24, 24, 0, 2]],
        [[3, 36, 24, 0, 1]],
        # stage3
        [[5, 36, 40, 0.25 if enable_se else 0, 2]],
        [[5, 60, 40, 0.25 if enable_se else 0, 1]],
        # stage4
        [[3, 120, 80, 0, 2]],
        [
            [3, 100, 80, 0, 1],
            [3, 120, 80, 0, 1],
            [3, 120, 80, 0, 1],
            [3, 240, 112, 0.25 if enable_se else 0, 1],
            [3, 336, 112, 0.25 if enable_se else 0, 1],
        ],
        # stage5
        [[5, 336, 160, 0.25 if enable_se else 0, 2]],
        [
            [5, 480, 160, 0, 1],
            [5, 480, 160, 0.25 if enable_se else 0, 1],
            [5, 480, 160, 0, 1],
            [5, 480, 160, 0.25 if enable_se else 0, 1],
        ],
    ]

    return RepGhostNet(cfgs, **kwargs)


def repghostnet_modify(enable_se=True, **kwargs):
    """
    Constructs a RepGhostNet model
    """
    cfgs = [
        # k, t, c, SE, s
        # stage1
        [[3, 8, 16, 0, 1]],
        # stage2
        [[3, 24, 24, 0, 2]],
        [[3, 36, 24, 0, 1]],
        # stage3
        [[5, 36, 40, 0.25 if enable_se else 0, 2]],
        [[5, 60, 40, 0.25 if enable_se else 0, 1]],
        # stage4
        [[3, 120, 80, 0, 2]],
        [
            [3, 100, 80, 0, 1],
            [3, 120, 80, 0, 1],
            [3, 120, 80, 0, 1],
            [3, 240, 112, 0.25 if enable_se else 0, 1],
            [3, 336, 112, 0.25 if enable_se else 0, 1],
        ],
        # stage5
        [[5, 336, 160, 0.25 if enable_se else 0, 2]],
        [
            [5, 480, 160, 0, 1],
            [5, 480, 160, 0.25 if enable_se else 0, 1],
            [5, 480, 160, 0, 1],
            [5, 480, 160, 0.25 if enable_se else 0, 1],
        ],
    ]

    return RepGhostNet2(cfgs, **kwargs)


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


def repghostnet_0_5x_modify(**kwargs):
    return repghostnet_modify(width=0.5, **kwargs)

def repghostnet_0_65x_modify(**kwargs):
    return repghostnet_modify(width=0.65, **kwargs)

def repghostnet_0_7x_modify(**kwargs):
    return repghostnet_modify(width=0.7, **kwargs)

def repghostnet_0_75x_modify(**kwargs):
    return repghostnet_modify(width=0.75, **kwargs)

def repghostnet_1_5x_modify(**kwargs):
    return repghostnet_modify(width=1.5, **kwargs)

def repghostnet_2_0x_modify(**kwargs):
    return repghostnet_modify(width=2.0, **kwargs)


if __name__ == "__main__":
    model = repghostnet_1_5x(enable_se=True).eval()
    # model = repghostnet_1_5x_modify(enable_se=True).eval()
    input = torch.randn(1, 3, 224, 224)
    
    import sys
    sys.path.append("../")
    # from tools import cal_flops_params

    # flops, params = cal_flops_params(model, input_size=input.shape)
    # print(f"FLOPs: {flops/1e6:.2f}M")
    # print(f"Parameters: {params/1e6:.2f}M")

    # model.convert_to_deploy()
    # torch.save(model.state_dict(), "repghostnet_norep_0_5x.pth")   

    input_tensor = torch.from_numpy(np.ones((1, 3, 448, 448), dtype=np.float32))
    onnx_path = "repghostnet_1_5x.onnx"
    torch.onnx.export(
        model,
        input_tensor,
        onnx_path,
        opset_version=11,
        verbose=True,
        input_names=["input"],
        output_names=["output"],
    )

    onnx_model = onnx.load(onnx_path)
    model_simp, check = simplify(onnx_model)
    onnx.save(model_simp, onnx_path)
    

    # repghost_model = nn.Sequential(RepGhostBottleneck(in_chs=16, mid_chs=8, out_chs=16, stride=1),
    #                                RepGhostBottleneck(in_chs=16, mid_chs=32, out_chs=32, stride=2))
    # # repghost_model.switch_to_deploy()
    # repghost_model = repghost_model_convert(repghost_model)

    # input_tensor = torch.from_numpy(np.ones((1, 16, 224, 224), dtype=np.float32))
    # onnx_path = "repghost_model.onnx"
    # torch.onnx.export(
    #     repghost_model,
    #     input_tensor,
    #     onnx_path,
    #     opset_version=11,
    #     verbose=True,
    #     input_names=["input"],
    #     output_names=["output"],
    # )

    # onnx_model = onnx.load(onnx_path)
    # model_simp, check = simplify(onnx_model)
    # onnx.save(model_simp, onnx_path)

