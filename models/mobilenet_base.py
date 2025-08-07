import torch
import torch.nn as nn


class ConvBnXS(nn.Module):
    def __init__(self, inp, oup, kernel, stride, padding, bias=False, bn_momentum=0.1,
                 use_activation_fn=True, depth_wise_conv=False, quantize=False):
        super(ConvBnXS, self).__init__()
        self.conv = nn.Conv2d(inp, oup, kernel, stride, padding, bias=bias, groups=inp if depth_wise_conv else 1)
        self.bn = nn.BatchNorm2d(oup, momentum=bn_momentum)
        self.activation_fn = nn.ReLU(inplace=True) if use_activation_fn else None

    def forward(self, x):
        out = self.conv(x)
        out = self.bn(out)
        if self.activation_fn:
            return self.activation_fn(out)
        else:
            return out

class ConvBnLRXS(nn.Module):
    def __init__(self, inp, oup, kernel, stride, padding, bias=False, bn_momentum=0.1,
                 use_activation_fn=True, depth_wise_conv=False, quantize=False):
        super(ConvBnLRXS, self).__init__()
        self.conv = nn.Conv2d(inp, oup, kernel, stride, padding, bias=bias, groups=inp if depth_wise_conv else 1)
        self.bn = nn.BatchNorm2d(oup, momentum=bn_momentum)
        self.activation_fn = nn.LeakyReLU(inplace=True) if use_activation_fn else None

    def forward(self, x):
        out = self.conv(x)
        out = self.bn(out)
        if self.activation_fn:
            return self.activation_fn(out)
        else:
            return out


class ConvBnReluXS(nn.Module):
    def __init__(self, inp, oup, kernel, stride, padding, bias=False, bn_momentum=0.1, depth_wise_conv=False,
                 quantize=False):
        super(ConvBnReluXS, self).__init__()
        self.conv = nn.Conv2d(inp, oup, kernel, stride, padding, bias=bias, groups=inp if depth_wise_conv else 1)
        self.bn = nn.BatchNorm2d(oup, momentum=bn_momentum)
        self.activation_fn = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv(x)
        out = self.bn(out)
        return self.activation_fn(out)


class SeparableConvXS(nn.Module):
    def __init__(self, inp, oup, kernel, stride, padding, bias=False):
        super(SeparableConvXS, self).__init__()

        self.dw_conv_bn = ConvBnXS(inp, inp, kernel, stride, padding, depth_wise_conv=True, bias=bias)
        self.conv_bn_11 = ConvBnXS(inp, oup, 1, 1, 0, bias=bias)

    def forward(self, x):
        return self.conv_bn_11(self.dw_conv_bn(x))


class SeparableResConvXS(nn.Module):
    def __init__(self, inp, oup, kernel, stride=1, padding=1, bias=False):
        super(SeparableResConvXS, self).__init__()

        self.dw_conv_bn = ConvBnXS(inp, inp, kernel, stride, padding, depth_wise_conv=True, bias=bias)
        self.conv_bn_11 = ConvBnXS(inp, oup, 1, 1, 0, bias=bias, use_activation_fn=False)
        self.is_res = inp == oup
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv_bn_11(self.dw_conv_bn(x))
        if self.is_res:
            return self.relu(out + x)
        else:
            return self.relu(out)


class InvertedResidualXS(nn.Module):
    # expansion = 4
    expansion = 1

    def __init__(self, inp, oup, kernel, stride, expand_ratio, padding=1, bias=False):
        super(InvertedResidualXS, self).__init__()
        self.stride = stride
        assert stride in [1, 2]
        self.quantize = False
        self.use_res_connect = self.stride == 1 and inp == oup
        self.conv_bn_1 = ConvBnXS(inp, inp * expand_ratio, 1, 1, 0, bias=bias, quantize=self.quantize)
        self.dw_conv_bn = ConvBnXS(inp * expand_ratio, inp * expand_ratio, kernel, stride, padding,
                                   depth_wise_conv=True, bias=bias, quantize=self.quantize)
        self.conv_bn_2 = ConvBnXS(inp * expand_ratio, oup, 1, 1, 0, bias=bias, quantize=self.quantize,
                                  use_activation_fn=False)

        self.dw_channel = inp * expand_ratio

    def forward(self, x):
        out = self.conv_bn_1(x)
        out = self.dw_conv_bn(out)
        out = self.conv_bn_2(out)

        if self.use_res_connect:
            return x + out
        else:
            return out


class InvertedResidualLRXS(nn.Module):
    # expansion = 4
    expansion = 1

    def __init__(self, inp, oup, kernel, stride, expand_ratio, padding=1, bias=False):
        super(InvertedResidualLRXS, self).__init__()
        self.stride = stride
        assert stride in [1, 2]
        self.quantize = False
        self.use_res_connect = self.stride == 1 and inp == oup
        self.conv_bn_1 = ConvBnLRXS(inp, inp * expand_ratio, 1, 1, 0, bias=bias, quantize=self.quantize)
        self.dw_conv_bn = ConvBnLRXS(inp * expand_ratio, inp * expand_ratio, kernel, stride, padding,
                                   depth_wise_conv=True, bias=bias, quantize=self.quantize)
        self.conv_bn_2 = ConvBnLRXS(inp * expand_ratio, oup, 1, 1, 0, bias=bias, quantize=self.quantize,
                                  use_activation_fn=False)

        self.dw_channel = inp * expand_ratio

    def forward(self, x):
        out = self.conv_bn_1(x)
        out = self.dw_conv_bn(out)
        out = self.conv_bn_2(out)

        if self.use_res_connect:
            return x + out
        else:
            return out
