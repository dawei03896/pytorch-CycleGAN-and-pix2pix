# Copyright (c) Alibaba, Inc. and its affiliates.
import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from .weights_init import weights_init
from .repvgg import *
# from .convnext import *
from .mobileone import mobileone, MobileOneBlock
from .mobilenetv4 import mobilenetv4
from .convnextv2 import convnextv2_nano, convnext_pico
from .repghost import _REPGHOST_VARIANTS, _seg_out_channels, repghostnet

warnings.filterwarnings(action='ignore')


class double_conv(nn.Module):
    '''(conv => BN => ReLU) * 2'''

    def __init__(self, in_ch, out_ch, stride=1):
        super(double_conv, self).__init__()
        # self.conv = nn.Sequential(
        #     nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch),
        #     nn.ReLU(inplace=True), nn.Conv2d(out_ch, out_ch, 3, padding=1),
        #     nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1), 
            nn.BatchNorm2d(out_ch, affine=True),
            # nn.InstanceNorm2d(out_ch, affine=True),
            # nn.ReLU(inplace=True), 
            nn.PReLU(out_ch),
            nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1),
            nn.BatchNorm2d(out_ch, affine=True), 
            # nn.InstanceNorm2d(out_ch, affine=True),
            # nn.ReLU(inplace=True)
            nn.PReLU(out_ch),
        )

    def forward(self, x):
        x = self.conv(x)
        return x


class inconv(nn.Module):

    def __init__(self, in_ch, out_ch):
        super(inconv, self).__init__()
        self.conv = double_conv(in_ch, out_ch)

    def forward(self, x):
        x = self.conv(x)
        return x


class down(nn.Module):

    def __init__(self, in_ch, out_ch):
        super(down, self).__init__()
        # self.mpconv = nn.Sequential(
        #     nn.MaxPool2d(2), double_conv(in_ch, out_ch))
        self.mpconv = double_conv(in_ch, out_ch, stride=2)

    def forward(self, x):
        x = self.mpconv(x)
        return x


class up(nn.Module):

    def __init__(self, in_ch, out_ch, bilinear=True):
        super(up, self).__init__()

        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)

        self.conv = double_conv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(
            x1,
            (diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2))

        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        return x


class outconv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, padding=0):
        super(outconv, self).__init__()
        # self.conv = nn.Conv2d(in_ch, out_ch, 1)
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=1, padding=padding)

    def forward(self, x):
        x = self.conv(x)
        return x


class UIBLite(nn.Module):
    """A lightweight UIB-style block for decoder."""

    def __init__(self, in_ch, out_ch, expand_ratio=2.0, start_dw_kernel=3, middle_dw_kernel=3):
        super(UIBLite, self).__init__()
        self.use_res = in_ch == out_ch
        hidden_ch = max(out_ch, int(in_ch * expand_ratio))

        if start_dw_kernel and start_dw_kernel > 0:
            self.start_dw = nn.Sequential(
                nn.Conv2d(in_ch, in_ch, start_dw_kernel, 1, start_dw_kernel // 2, groups=in_ch, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.ReLU(inplace=True),
            )
        else:
            self.start_dw = nn.Identity()

        self.expand = nn.Sequential(
            nn.Conv2d(in_ch, hidden_ch, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.ReLU(inplace=True),
        )

        if middle_dw_kernel and middle_dw_kernel > 0:
            self.middle_dw = nn.Sequential(
                nn.Conv2d(hidden_ch, hidden_ch, middle_dw_kernel, 1, middle_dw_kernel // 2, groups=hidden_ch, bias=False),
                nn.BatchNorm2d(hidden_ch),
                nn.ReLU(inplace=True),
            )
        else:
            self.middle_dw = nn.Identity()

        self.project = nn.Sequential(
            nn.Conv2d(hidden_ch, out_ch, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        x = self.start_dw(x)
        x = self.expand(x)
        x = self.middle_dw(x)
        x = self.project(x)
        if self.use_res:
            x = x + identity
        return self.act(x)


class up_uib_mnv4_half(nn.Module):
    """Upsample + add-skip + stacked UIB blocks."""

    def __init__(self, in_ch, skip_ch, out_ch, num_uib=1, expand_ratio=2.0, middle_dw_kernel=3):
        super(up_uib_mnv4_half, self).__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.in_proj = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip_proj = nn.Sequential(
            nn.Conv2d(skip_ch, out_ch, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_ch),
        )

        blocks = []
        for i in range(num_uib):
            blocks.append(
                UIBLite(
                    out_ch,
                    out_ch,
                    expand_ratio=expand_ratio,
                    start_dw_kernel=3,
                    middle_dw_kernel=middle_dw_kernel if i == 0 else 0,
                )
            )
        self.refine = nn.Sequential(*blocks)

    def forward(self, x, skip):
        x = self.up(x)
        if x.size(2) != skip.size(2) or x.size(3) != skip.size(3):
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=True)
        x = self.in_proj(x) + self.skip_proj(skip)
        x = self.refine(x)
        return x


class UNet(nn.Module):

    def __init__(self,
                 n_channels,
                 n_classes,
                 deep_supervision=False,
                 init_weights=True):
        super(UNet, self).__init__()
        self.deep_supervision = deep_supervision
        self.inc = inconv(n_channels, 64)
        self.down1 = down(64, 128)
        self.down2 = down(128, 256)
        self.down3 = down(256, 512)
        self.down4 = down(512, 512)
        self.up1 = up(1024, 256)
        self.up2 = up(512, 128)
        self.up3 = up(256, 64)
        self.up4 = up(128, 64)
        self.outc = outconv(64, n_classes)

        self.dsoutc4 = outconv(256, n_classes)
        self.dsoutc3 = outconv(128, n_classes)
        self.dsoutc2 = outconv(64, n_classes)
        self.dsoutc1 = outconv(64, n_classes)

        self.sigmoid = nn.Sigmoid()

        if init_weights:
            self.apply(weights_init(init_type='xavier'))

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x44 = self.up1(x5, x4)
        x33 = self.up2(x44, x3)
        x22 = self.up3(x33, x2)
        x11 = self.up4(x22, x1)
        x0 = self.outc(x11)
        x0 = self.sigmoid(x0)
        if self.deep_supervision:
            x11 = F.interpolate(
                self.dsoutc1(x11), x0.shape[2:], mode='bilinear')
            x22 = F.interpolate(
                self.dsoutc2(x22), x0.shape[2:], mode='bilinear')
            x33 = F.interpolate(
                self.dsoutc3(x33), x0.shape[2:], mode='bilinear')
            x44 = F.interpolate(
                self.dsoutc4(x44), x0.shape[2:], mode='bilinear')
            x11, x22, x33, x44 = self.sigmoid(x11), self.sigmoid(x22), self.sigmoid(x33), self.sigmoid(x44)
            return x0, x11, x22, x33, x44
        else:
            return x0


class UNet_Tea(nn.Module):

    def __init__(self,
                 n_channels,
                 n_classes,
                 deep_supervision=False,
                 init_weights=True):
        super(UNet_Tea, self).__init__()
        self.deep_supervision = deep_supervision
        self.inc = inconv(n_channels, 32)   # inconv(n_channels, 64)
        self.down1 = down(32, 64)           # down(64, 128)
        self.down2 = down(64, 128)          # down(128, 256)
        self.down3 = down(128, 256)         # down(256, 512)
        self.down4 = down(256, 256)         # down(512, 512)
        self.up1 = up(512, 128)                # up(1024, 256)
        self.up2 = up(256, 64)                 # up(512, 128)
        self.up3 = up(128, 32)                 # up(256, 64)
        self.up4 = up(64, 32)                  # up(128, 64)
        self.outc = outconv(32, n_classes)     # outconv(64, n_classes)

        # self.dsoutc4 = outconv(256, n_classes)
        # self.dsoutc3 = outconv(128, n_classes)
        # self.dsoutc2 = outconv(64, n_classes)
        # self.dsoutc1 = outconv(64, n_classes)

        self.sigmoid = nn.Sigmoid()

        if init_weights:
            self.apply(weights_init(init_type='xavier'))

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x44 = self.up1(x5, x4)
        x33 = self.up2(x44, x3)
        x22 = self.up3(x33, x2)
        x11 = self.up4(x22, x1)
        x0 = self.outc(x11)
        x0 = self.sigmoid(x0)
        # if self.deep_supervision:
        #     x11 = F.interpolate(
        #         self.dsoutc1(x11), x0.shape[2:], mode='bilinear')
        #     x22 = F.interpolate(
        #         self.dsoutc2(x22), x0.shape[2:], mode='bilinear')
        #     x33 = F.interpolate(
        #         self.dsoutc3(x33), x0.shape[2:], mode='bilinear')
        #     x44 = F.interpolate(
        #         self.dsoutc4(x44), x0.shape[2:], mode='bilinear')
        #     x11, x22, x33, x44 = self.sigmoid(x11), self.sigmoid(x22), self.sigmoid(x33), self.sigmoid(x44)
        #     return x0, x11, x22, x33, x44
        # else:
        return x0


class IFNet(nn.Module):
    def __init__(self, input_nc, deep_supervision=False):
        super(IFNet, self).__init__()
        self.block_stu = UNet(input_nc, 3, deep_supervision=deep_supervision)

    def warp(self, tenInput, tenFlow):
        tenOut = (1 - 2 * tenFlow) * tenInput * tenInput + 2 * tenFlow * tenInput
        # tenOut = tenOut.clamp(0.0, 1.0)
        tenOut = (tenOut - 0.5) * 2
        return tenOut
    
    def forward(self, real_A, base_A):
        flow_stu, flow_stu_11, flow_stu_22, flow_stu_33, flow_stu_44 = self.block_stu(real_A)
        merged_stu = self.warp(base_A.detach(), flow_stu)
        return merged_stu, flow_stu, flow_stu_11, flow_stu_22, flow_stu_33, flow_stu_44
    

class IFNetTea(nn.Module):
    def __init__(self, input_nc, deep_supervision=False):
        super(IFNetTea, self).__init__()
        self.block_tea = UNet_Tea(input_nc, 3, deep_supervision=deep_supervision)

    def forward(self, real_A, real_B):
        flow_tea = self.block_tea(torch.cat((real_A, real_B), 1))
        return flow_tea
    

class in_repvgg(nn.Module):

    def __init__(self, in_ch, out_ch, stride, padding, deploy=False, use_se=False):
        super(in_repvgg, self).__init__()
        # self.conv = double_conv(in_ch, out_ch)
        self.conv = RepVGGBlock(in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=stride, padding=padding, deploy=deploy, use_se=use_se)

    def forward(self, x):
        x = self.conv(x)
        return x
    

class in_double_repvgg(nn.Module):

    def __init__(self, in_ch, out_ch, deploy=False, use_se=False):
        super(in_double_repvgg, self).__init__()
        # self.conv = double_conv(in_ch, out_ch)
        self.conv1 = RepVGGBlock(in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        self.conv2 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class down_repvgg(nn.Module):

    def __init__(self, in_ch, out_ch, deploy=False, use_se=False):
        super(down_repvgg, self).__init__()
        # self.mpconv = nn.Sequential(
        #     nn.MaxPool2d(2), double_conv(in_ch, out_ch))
        # self.mpconv = double_conv(in_ch, out_ch, stride=2)
        self.mpconv = RepVGGBlock(in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=2, padding=1, deploy=deploy, use_se=use_se)
        # self.mpconv2 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)

    def forward(self, x):
        x = self.mpconv(x)
        # x = self.mpconv2(x)
        return x
    

class down_double_repvgg(nn.Module):

    def __init__(self, in_ch, out_ch, deploy=False, use_se=False):
        super(down_double_repvgg, self).__init__()
        # self.mpconv = nn.Sequential(
        #     nn.MaxPool2d(2), double_conv(in_ch, out_ch))
        # self.mpconv = double_conv(in_ch, out_ch, stride=2)
        self.mpconv1 = RepVGGBlock(in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=2, padding=1, deploy=deploy, use_se=use_se)
        self.mpconv2 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)

    def forward(self, x):
        x = self.mpconv1(x)
        x = self.mpconv2(x)
        return x
    

class down_triplet_repvgg(nn.Module):

    def __init__(self, in_ch, out_ch, deploy=False, use_se=False):
        super(down_triplet_repvgg, self).__init__()
        # self.mpconv = nn.Sequential(
        #     nn.MaxPool2d(2), double_conv(in_ch, out_ch))
        # self.mpconv = double_conv(in_ch, out_ch, stride=2)
        self.mpconv1 = RepVGGBlock(in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=2, padding=1, deploy=deploy, use_se=use_se)
        self.mpconv2 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        self.mpconv3 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)

    def forward(self, x):
        x = self.mpconv1(x)
        x = self.mpconv2(x)
        x = self.mpconv3(x)
        return x


class down_quad_repvgg(nn.Module):

    def __init__(self, in_ch, out_ch, deploy=False, use_se=False):
        super(down_quad_repvgg, self).__init__()
        # self.mpconv = nn.Sequential(
        #     nn.MaxPool2d(2), double_conv(in_ch, out_ch))
        # self.mpconv = double_conv(in_ch, out_ch, stride=2)
        self.mpconv1 = RepVGGBlock(in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=2, padding=1, deploy=deploy, use_se=use_se)
        self.mpconv2 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        self.mpconv3 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        self.mpconv4 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)

    def forward(self, x):
        x = self.mpconv1(x)
        x = self.mpconv2(x)
        x = self.mpconv3(x)
        x = self.mpconv4(x)
        return x
    

class up_repvgg(nn.Module):

    def __init__(self, in_ch, out_ch, merge_mode='concat', bilinear=True, deploy=False, use_se=False, dim_reduce=False, inference_mode=False):
        super(up_repvgg, self).__init__()
        self.merge_mode = merge_mode
        self.dim_reduce = dim_reduce

        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)

        # self.conv = double_conv(in_ch, out_ch)
        if dim_reduce:
            # self.conv_dim_reduce = nn.Conv2d(in_ch, out_ch, 1, 1, 0)
            self.conv_dim_reduce = MobileOneBlock(in_channels=in_ch,
                                                  out_channels=out_ch,
                                                  kernel_size=1,
                                                  stride=1,
                                                  padding=0,
                                                  inference_mode=inference_mode)
            self.conv = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        else:
            self.conv = RepVGGBlock(in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)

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

        if self.dim_reduce:
            x = self.conv_dim_reduce(x)
            x = self.conv(x)
        else:
            x = self.conv(x)
        return x


class up_repvgg_mobileone(nn.Module):

    def __init__(self, 
                 in_ch, 
                 out_ch, 
                 special_out_ch=0,
                 inference_mode=False, 
                 num_conv_branches=4, 
                 merge_mode='concat', 
                 bilinear=True, 
                 deploy=False, 
                 use_se=False, 
                 final=False, 
                 n_classes=1, 
                 groups=1, 
                 notlast=True):
        super(up_repvgg_mobileone, self).__init__()
        self.merge_mode = merge_mode
        self.inference_mode = inference_mode
        self.num_conv_branches = num_conv_branches
        self.notlast = notlast

        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)

        # self.conv = double_conv(in_ch, out_ch)
        mobileone_in_ch = in_ch
        if merge_mode == "concat":
            self.conv_merge = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0), 
                nn.BatchNorm2d(out_ch, affine=True),
                nn.ReLU(inplace=True)
            )

            mobileone_in_ch = out_ch

        # self.conv1 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        self.conv0 = MobileOneBlock(in_channels=mobileone_in_ch,
                                    out_channels=mobileone_in_ch,
                                    kernel_size=3,
                                    stride=1,
                                    padding=1,
                                    groups=mobileone_in_ch,
                                    inference_mode=self.inference_mode,
                                    use_se=use_se,
                                    num_conv_branches=self.num_conv_branches)
        self.conv1 = MobileOneBlock(in_channels=mobileone_in_ch,
                                    out_channels=mobileone_in_ch,
                                    kernel_size=1,
                                    stride=1,
                                    padding=0,
                                    groups=1,
                                    inference_mode=self.inference_mode,
                                    use_se=use_se,
                                    final=final,
                                    num_conv_branches=self.num_conv_branches)
        if self.notlast:
            self.conv2 = MobileOneBlock(in_channels=mobileone_in_ch,
                                        out_channels=mobileone_in_ch,
                                        kernel_size=3,
                                        stride=1,
                                        padding=1,
                                        groups=out_ch,
                                        inference_mode=self.inference_mode,
                                        use_se=use_se,
                                        num_conv_branches=self.num_conv_branches)
            # self.conv4 = MobileOneBlock(in_channels=out_ch,
            #                             out_channels=out_ch,
            #                             kernel_size=3,
            #                             stride=1,
            #                             padding=1,
            #                             groups=out_ch,
            #                             inference_mode=self.inference_mode,
            #                             use_se=use_se,
            #                             num_conv_branches=self.num_conv_branches)
            # self.conv5 = MobileOneBlock(in_channels=out_ch,
            #                             out_channels=out_ch,
            #                             kernel_size=3,
            #                             stride=1,
            #                             padding=1,
            #                             groups=out_ch,
            #                             inference_mode=self.inference_mode,
            #                             use_se=use_se,
            #                             num_conv_branches=self.num_conv_branches)
            if final:
                self.conv3 = MobileOneBlock(in_channels=mobileone_in_ch,
                                            out_channels=n_classes,
                                            kernel_size=1,
                                            stride=1,
                                            padding=0,
                                            groups=1,
                                            inference_mode=self.inference_mode,
                                            use_se=use_se,
                                            final=final,
                                            num_conv_branches=self.num_conv_branches)
            else:
                if special_out_ch > 0:
                    out_ch = special_out_ch
                self.conv3 = MobileOneBlock(in_channels=mobileone_in_ch,
                                            out_channels=out_ch,
                                            kernel_size=1,
                                            stride=1,
                                            padding=0,
                                            groups=1,
                                            inference_mode=self.inference_mode,
                                            use_se=use_se,
                                            final=final,
                                            num_conv_branches=self.num_conv_branches)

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
            x = self.conv_merge(x)

        x = self.conv0(x)
        x = self.conv1(x)
        if self.notlast:
            x = self.conv2(x)
            x = self.conv3(x)
            # x = self.conv4(x)
            # x = self.conv5(x)
            # x = self.conv6(x)
        return x
    

class up_repvgg_mobileone_v2(nn.Module):

    def __init__(self, in_ch, out_ch, inference_mode=False, num_conv_branches=4, merge_mode='concat', bilinear=True, deploy=False, use_se=False, final=False, n_classes=1):
        super(up_repvgg_mobileone_v2, self).__init__()
        self.merge_mode = merge_mode
        self.inference_mode = inference_mode
        self.num_conv_branches = num_conv_branches

        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)

        # self.conv = double_conv(in_ch, out_ch)
        self.conv0 = MobileOneBlock(in_channels=in_ch,
                                    out_channels=out_ch,
                                    kernel_size=3,
                                    stride=1,
                                    padding=1,
                                    groups=out_ch,
                                    inference_mode=self.inference_mode,
                                    use_se=use_se,
                                    num_conv_branches=self.num_conv_branches)
        self.conv1 = MobileOneBlock(in_channels=out_ch,
                                    out_channels=out_ch,
                                    kernel_size=3,
                                    stride=1,
                                    padding=1,
                                    groups=out_ch,
                                    inference_mode=self.inference_mode,
                                    use_se=use_se,
                                    num_conv_branches=self.num_conv_branches)
        self.conv2 = MobileOneBlock(in_channels=out_ch,
                                    out_channels=out_ch,
                                    kernel_size=3,
                                    stride=1,
                                    padding=1,
                                    groups=out_ch,
                                    inference_mode=self.inference_mode,
                                    use_se=use_se,
                                    num_conv_branches=self.num_conv_branches)
        self.conv3 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        if final:
            self.conv4 = MobileOneBlock(in_channels=out_ch,
                                        out_channels=n_classes,
                                        kernel_size=1,
                                        stride=1,
                                        padding=0,
                                        groups=1,
                                        inference_mode=self.inference_mode,
                                        use_se=use_se,
                                        final=final,
                                        num_conv_branches=self.num_conv_branches)
        else:
            self.conv4 = MobileOneBlock(in_channels=out_ch,
                                        out_channels=out_ch,
                                        kernel_size=1,
                                        stride=1,
                                        padding=0,
                                        groups=1,
                                        inference_mode=self.inference_mode,
                                        use_se=use_se,
                                        final=final,
                                        num_conv_branches=self.num_conv_branches)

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
        
        x = self.conv0(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        return x


class up_repvgg_mobileone_v3(nn.Module):

    def __init__(self, in_ch, out_ch, inference_mode=False, num_conv_branches=4, merge_mode='concat', bilinear=True, deploy=False, use_se=False, final=False, n_classes=1):
        super(up_repvgg_mobileone_v3, self).__init__()
        self.merge_mode = merge_mode
        self.inference_mode = inference_mode
        self.num_conv_branches = num_conv_branches

        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)

        # self.conv = double_conv(in_ch, out_ch)
        self.conv0 = MobileOneBlock(in_channels=in_ch,
                                    out_channels=out_ch,
                                    kernel_size=3,
                                    stride=1,
                                    padding=1,
                                    groups=out_ch,
                                    inference_mode=self.inference_mode,
                                    use_se=use_se,
                                    num_conv_branches=self.num_conv_branches)
        self.conv0_1 = MobileOneBlock(in_channels=out_ch,
                                    out_channels=out_ch,
                                    kernel_size=1,
                                    stride=1,
                                    padding=0,
                                    groups=1,
                                    inference_mode=self.inference_mode,
                                    use_se=use_se,
                                    final=final,
                                    num_conv_branches=self.num_conv_branches)
        self.conv1 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        # self.conv2 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        self.conv2 = MobileOneBlock(in_channels=out_ch,
                                    out_channels=out_ch,
                                    kernel_size=3,
                                    stride=1,
                                    padding=1,
                                    groups=out_ch,
                                    inference_mode=self.inference_mode,
                                    use_se=use_se,
                                    num_conv_branches=self.num_conv_branches)
        self.conv2_1 = MobileOneBlock(in_channels=out_ch,
                                    out_channels=out_ch,
                                    kernel_size=1,
                                    stride=1,
                                    padding=0,
                                    groups=1,
                                    inference_mode=self.inference_mode,
                                    use_se=use_se,
                                    final=final,
                                    num_conv_branches=self.num_conv_branches)
        self.conv3 = MobileOneBlock(in_channels=out_ch,
                                    out_channels=out_ch,
                                    kernel_size=3,
                                    stride=1,
                                    padding=1,
                                    groups=out_ch,
                                    inference_mode=self.inference_mode,
                                    use_se=use_se,
                                    num_conv_branches=self.num_conv_branches)
        if final:
            self.conv4 = MobileOneBlock(in_channels=out_ch,
                                        out_channels=n_classes,
                                        kernel_size=1,
                                        stride=1,
                                        padding=0,
                                        groups=1,
                                        inference_mode=self.inference_mode,
                                        use_se=use_se,
                                        final=final,
                                        num_conv_branches=self.num_conv_branches)
        else:
            self.conv4 = MobileOneBlock(in_channels=out_ch,
                                        out_channels=out_ch,
                                        kernel_size=1,
                                        stride=1,
                                        padding=0,
                                        groups=1,
                                        inference_mode=self.inference_mode,
                                        use_se=use_se,
                                        final=final,
                                        num_conv_branches=self.num_conv_branches)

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
        
        x = self.conv0(x)
        x = self.conv0_1(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv2_1(x)
        x = self.conv3(x)
        x = self.conv4(x)
        return x
    

class up_mobileone(nn.Module):
    def __init__(self, in_ch, out_ch, inference_mode=False, num_conv_branches=4, use_se=False):
        super(up_mobileone, self).__init__()

        self.inference_mode = inference_mode
        self.num_conv_branches = num_conv_branches

        self.conv0 = MobileOneBlock(in_channels=in_ch,
                                    out_channels=in_ch,
                                    kernel_size=3,
                                    stride=1,
                                    padding=1,
                                    groups=in_ch,
                                    inference_mode=self.inference_mode,
                                    use_se=use_se,
                                    num_conv_branches=self.num_conv_branches)
        # self.conv1 = MobileOneBlock(in_channels=in_ch,
        #                             out_channels=out_ch,
        #                             kernel_size=1,
        #                             stride=1,
        #                             padding=0,
        #                             groups=1,
        #                             inference_mode=self.inference_mode,
        #                             use_se=use_se,
        #                             final=True,
        #                             num_conv_branches=self.num_conv_branches)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0)
    
    def forward(self, x):
        x = self.conv0(x)
        x = self.conv1(x)
        return x
        


class up_double_repvgg(nn.Module):

    def __init__(self, in_ch, out_ch, merge_mode='concat', bilinear=True, deploy=False, use_se=False):
        super(up_double_repvgg, self).__init__()
        self.merge_mode = merge_mode

        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)

        # self.conv = double_conv(in_ch, out_ch)
        self.conv1 = RepVGGBlock(in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        self.conv2 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)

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
        
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class up_double_repvgg_v2(nn.Module):

    def __init__(self, in_ch, out_ch, merge_mode='concat', bilinear=True, deploy=False, use_se=False):
        super(up_double_repvgg_v2, self).__init__()
        self.merge_mode = merge_mode

        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)

        # self.conv = double_conv(in_ch, out_ch)
        self.conv0 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0), 
            nn.BatchNorm2d(out_ch, affine=True),
            nn.PReLU(out_ch),
        )
        self.conv1 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        self.conv2 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)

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
        
        x = self.conv0(x)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class up_triplet_repvgg(nn.Module):

    def __init__(self, in_ch, out_ch, merge_mode='concat', bilinear=True, deploy=False, use_se=False):
        super(up_triplet_repvgg, self).__init__()
        self.merge_mode = merge_mode

        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)

        # self.conv = double_conv(in_ch, out_ch)
        self.conv1 = RepVGGBlock(in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        self.conv2 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        self.conv3 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)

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
        
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return x


class up_triplet_repvgg_v2(nn.Module):

    def __init__(self, in_ch, out_ch, merge_mode='concat', bilinear=True, deploy=False, use_se=False):
        super(up_triplet_repvgg_v2, self).__init__()
        self.merge_mode = merge_mode

        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)

        self.conv0 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0), 
            nn.BatchNorm2d(out_ch, affine=True),
            nn.PReLU(out_ch),
        )
        self.conv1 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        self.conv2 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        self.conv3 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)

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
        
        x = self.conv0(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return x


class up_quad_repvgg(nn.Module):

    def __init__(self, in_ch, out_ch, merge_mode='concat', bilinear=True, deploy=False, use_se=False):
        super(up_quad_repvgg, self).__init__()
        self.merge_mode = merge_mode

        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)

        # self.conv = double_conv(in_ch, out_ch)
        self.conv1 = RepVGGBlock(in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        self.conv2 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        self.conv3 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        self.conv4 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)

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
        
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        return x


class out_repvgg(nn.Module):

    def __init__(self, in_ch, out_ch, deploy=False, use_se=False):
        super(out_repvgg, self).__init__()
        # self.conv = nn.Conv2d(in_ch, out_ch, 1)
        self.conv = RepVGGBlock(in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)

    def forward(self, x):
        x = self.conv(x)
        return x


# class UNet_RepVGG(nn.Module):

#     def __init__(self,
#                  n_channels,
#                  n_classes,
#                  deep_supervision=False,
#                  deploy=False,
#                  use_se=True,
#                  init_weights=True):
#         super(UNet_RepVGG, self).__init__()
#         self.deep_supervision = deep_supervision
#         self.deploy = deploy
#         self.use_se = use_se
        
#         self.inc = in_repvgg(n_channels, 32, deploy=self.deploy, use_se=self.use_se)        # inconv(n_channels, 64)
#         self.down1 = down_repvgg(32, 64, deploy=self.deploy, use_se=self.use_se)            # down(64, 128)
#         self.down2 = down_repvgg(64, 128, deploy=self.deploy, use_se=self.use_se)           # down(128, 256)
#         self.down3 = down_repvgg(128, 256, deploy=self.deploy, use_se=self.use_se)          # down(256, 512)
#         self.down4 = down_repvgg(256, 256, deploy=self.deploy, use_se=self.use_se)          # down(512, 512)
#         self.up1 = up_repvgg(512, 128, deploy=self.deploy, use_se=self.use_se)              # up(1024, 256)
#         self.up2 = up_repvgg(256, 64, deploy=self.deploy, use_se=self.use_se)               # up(512, 128)
#         self.up3 = up_repvgg(128, 32, deploy=self.deploy, use_se=self.use_se)               # up(256, 64)
#         self.up4 = up_repvgg(64, 32, deploy=self.deploy, use_se=self.use_se)                # up(128, 64)
#         self.outc = out_repvgg(32, n_classes, deploy=self.deploy)       # outconv(64, n_classes)

#         self.dsoutc4 = outconv(128, n_classes)                          # outconv(256, n_classes)
#         self.dsoutc3 = outconv(64, n_classes)                           # outconv(128, n_classes)
#         self.dsoutc2 = outconv(32, n_classes)                           # outconv(64, n_classes)
#         self.dsoutc1 = outconv(32, n_classes)                           # outconv(32, n_classes)

#         self.sigmoid = nn.Sigmoid()

#         if init_weights:
#             self.apply(weights_init(init_type='xavier'))

#     def forward(self, x):
#         x1 = self.inc(x)            # 32            1
#         x2 = self.down1(x1)         # 64            1/2
#         x3 = self.down2(x2)         # 128           1/4
#         x4 = self.down3(x3)         # 256           1/8
#         x5 = self.down4(x4)         # 256           1/16
#         x44 = self.up1(x5, x4)      # 256           1/8
#         x33 = self.up2(x44, x3)     # 128           1/4
#         x22 = self.up3(x33, x2)     # 64            1/2
#         x11 = self.up4(x22, x1)     # 32            1
#         x0 = self.outc(x11)         # n_classes     1
#         x0 = self.sigmoid(x0)
#         if self.deep_supervision:
#             x11 = F.interpolate(
#                 self.dsoutc1(x11), x0.shape[2:], mode='bilinear')
#             x22 = F.interpolate(
#                 self.dsoutc2(x22), x0.shape[2:], mode='bilinear')
#             x33 = F.interpolate(
#                 self.dsoutc3(x33), x0.shape[2:], mode='bilinear')
#             x44 = F.interpolate(
#                 self.dsoutc4(x44), x0.shape[2:], mode='bilinear')
#             x11, x22, x33, x44 = self.sigmoid(x11), self.sigmoid(x22), self.sigmoid(x33), self.sigmoid(x44)
#             return x0, x11, x22, x33, x44
#         else:
#             return x0


# class UNet_RepVGG(nn.Module):

#     def __init__(self,
#                  n_channels,
#                  n_classes,
#                  deep_supervision=False,
#                  deploy=False,
#                  use_se=True,
#                  init_weights=True):
#         super(UNet_RepVGG, self).__init__()
#         self.deep_supervision = deep_supervision
#         self.deploy = deploy
#         self.use_se = use_se
        
#         self.inc = in_repvgg(n_channels, 32, deploy=self.deploy, use_se=self.use_se)        # inconv(n_channels, 64)
#         self.down1 = down_repvgg(32, 64, deploy=self.deploy, use_se=self.use_se)            # down(64, 128)
#         self.down2 = down_repvgg(64, 128, deploy=self.deploy, use_se=self.use_se)           # down(128, 256)
#         self.down3 = down_repvgg(128, 256, deploy=self.deploy, use_se=self.use_se)          # down(256, 512)
#         self.down4 = down_repvgg(256, 256, deploy=self.deploy, use_se=self.use_se)          # down(512, 512)
#         self.up1 = up_repvgg(512, 128, deploy=self.deploy, use_se=self.use_se)              # up(1024, 256)
#         self.up2 = up_repvgg(256, 64, deploy=self.deploy, use_se=self.use_se)               # up(512, 128)
#         self.up3 = up_repvgg(128, 32, deploy=self.deploy, use_se=self.use_se)               # up(256, 64)
#         self.up4 = up_repvgg(64, 32, deploy=self.deploy, use_se=self.use_se)                # up(128, 64)
#         self.outc = out_repvgg(32, n_classes, deploy=self.deploy)       # outconv(64, n_classes)

#         self.dsoutc4 = outconv(128, n_classes)                          # outconv(256, n_classes)
#         self.dsoutc3 = outconv(64, n_classes)                           # outconv(128, n_classes)
#         self.dsoutc2 = outconv(32, n_classes)                           # outconv(64, n_classes)
#         self.dsoutc1 = outconv(32, n_classes)                           # outconv(32, n_classes)

#         self.sigmoid = nn.Sigmoid()

#         if init_weights:
#             self.apply(weights_init(init_type='xavier'))

#     def forward(self, x):
#         x1 = self.inc(x)            # 32            1
#         x2 = self.down1(x1)         # 64            1/2
#         x3 = self.down2(x2)         # 128           1/4
#         x4 = self.down3(x3)         # 256           1/8
#         x5 = self.down4(x4)         # 256           1/16
#         x44 = self.up1(x5, x4)      # 256           1/8
#         x33 = self.up2(x44, x3)     # 128           1/4
#         x22 = self.up3(x33, x2)     # 64            1/2
#         x11 = self.up4(x22, x1)     # 32            1
#         x0 = self.outc(x11)         # n_classes     1
#         x0 = self.sigmoid(x0)
#         if self.deep_supervision:
#             x11 = F.interpolate(
#                 self.dsoutc1(x11), x0.shape[2:], mode='bilinear')
#             x22 = F.interpolate(
#                 self.dsoutc2(x22), x0.shape[2:], mode='bilinear')
#             x33 = F.interpolate(
#                 self.dsoutc3(x33), x0.shape[2:], mode='bilinear')
#             x44 = F.interpolate(
#                 self.dsoutc4(x44), x0.shape[2:], mode='bilinear')
#             x11, x22, x33, x44 = self.sigmoid(x11), self.sigmoid(x22), self.sigmoid(x33), self.sigmoid(x44)
#             return x0, x11, x22, x33, x44
#         else:
#             return x0


class SEBlock(nn.Module):
    """Bottleneck-only channel gate; keeps left/right eye brightness consistent.

    fc2 is zero-initialized and the gate is scaled by 2, so at init
    sigmoid(0)*2 == 1.0 -- an exact identity start, matching the rest of this
    network's zero-init-for-identity convention.
    """
    def __init__(self, ch, r=8):
        super().__init__()
        hid = max(ch // r, 8)
        self.fc1 = nn.Conv2d(ch, hid, 1)
        self.fc2 = nn.Conv2d(hid, ch, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        g = x.mean(dim=[2, 3], keepdim=True)
        g = torch.sigmoid(self.fc2(F.leaky_relu(self.fc1(g), 0.2)))
        return x * (g * 2.0)


class UNet_RepVGG_Video(nn.Module):

    ALPHA = 0.5     # 0.6269655  # class constant: matches the Mul constant baked into the already-exported ONNX graph

    def __init__(self,
                 n_channels,
                 n_classes,
                 deep_supervision=False,
                 inference_mode=False,
                 deploy=False,
                 use_se=False,
                 init_weights=True):
        super(UNet_RepVGG_Video, self).__init__()
        self.deep_supervision = deep_supervision
        self.deploy = deploy
        self.use_se = use_se
        self.n_classes = n_classes

        self.inc = in_repvgg(n_channels, 8, stride=1, padding=1, deploy=self.deploy, use_se=self.use_se)        # inconv(n_channels, 64)
        self.down1 = down_repvgg(8, 16, deploy=self.deploy, use_se=self.use_se)            # down(64, 128)
        self.down2 = down_repvgg(16, 32, deploy=self.deploy, use_se=self.use_se)           # down(128, 256)
        self.down3 = down_double_repvgg(32, 64, deploy=self.deploy, use_se=self.use_se)          # down(256, 512)
        self.down4 = down_triplet_repvgg(64, 64, deploy=self.deploy, use_se=self.use_se)          # down(512, 512)
        self.se = SEBlock(64)
        self.up1 = up_repvgg(128, 32, deploy=self.deploy, use_se=self.use_se, dim_reduce=True, inference_mode=inference_mode)       # concat(64+64)=128 -> 32
        self.up2 = up_repvgg(64, 16, deploy=self.deploy, use_se=self.use_se, dim_reduce=True, inference_mode=inference_mode)        # concat(32+32)=64  -> 16
        self.up3 = up_repvgg(32, 8, deploy=self.deploy, use_se=self.use_se, dim_reduce=True, inference_mode=inference_mode)         # concat(16+16)=32  -> 8
        self.up4 = up_repvgg(16, 8, deploy=self.deploy, use_se=self.use_se, dim_reduce=True, inference_mode=inference_mode)         # concat(8+8)=16    -> 4
        # Single head: G, the neutral-grey tone layer consumed by the Pegtop curve.
        # NOTE: per-channel (3ch). A single-shared-channel version existed earlier
        # because independent per-channel flow was measured producing up to
        # ~90/255 spurious R/G/B divergence at sharp retouch transitions (mole
        # edges), i.e. coloured halos. If coloured fringing appears around
        # blemishes, suspect this first.
        self.outf = outconv(8, 3, 1)

        # Deep-supervision heads: only build when enabled, else their params never
        # receive gradient and DDP raises "parameters that were not used in
        # producing loss". Channels match x44/x33/x22/x11 = up1/up2/up3/up4 outputs.
        if self.deep_supervision:
            self.dsoutc4 = outconv(32, n_classes)   # x44 (up1) /8
            self.dsoutc3 = outconv(16, n_classes)   # x33 (up2) /4
            self.dsoutc2 = outconv(8, n_classes)    # x22 (up3) /2
            self.dsoutc1 = outconv(6, n_classes)    # x11 (up4) /1

        # self.sigmoid = nn.Sigmoid()

        if init_weights:
            self.apply(weights_init(init_type='xavier'))
            # Zero-init the final 1x1 conv head so x0=0 at start ->
            # _map(0) = flow 0.5, i.e. neutral grey / identity retouch.
            nn.init.zeros_(self.outf.conv.weight)
            if self.outf.conv.bias is not None:
                nn.init.zeros_(self.outf.conv.bias)

    def _map(self, flow):
        """flow -> (0,1), z=0 -> 0.5, i.e. neutral grey / no tone change."""
        return 0.5 + torch.atan(self.ALPHA * flow) / math.pi

    def forward(self, x):
        x1 = self.inc(x)            # 32            1
        x2 = self.down1(x1)         # 64            1/2
        x3 = self.down2(x2)         # 128           1/4
        x4 = self.down3(x3)         # 256           1/8
        x5 = self.se(self.down4(x4))   # 256         1/16
        x44 = self.up1(x5, x4)      # 256           1/8
        x33 = self.up2(x44, x3)     # 128           1/4
        x22 = self.up3(x33, x2)     # 64            1/2
        x11 = self.up4(x22, x1)     # 32            1
        flow = self._map(self.outf(x11))   # n_classes     1

        if self.deep_supervision:
            x11 = F.interpolate(
                self.dsoutc1(x11), flow.shape[2:], mode='bilinear')
            x22 = F.interpolate(
                self.dsoutc2(x22), flow.shape[2:], mode='bilinear')
            x33 = F.interpolate(
                self.dsoutc3(x33), flow.shape[2:], mode='bilinear')
            x44 = F.interpolate(
                self.dsoutc4(x44), flow.shape[2:], mode='bilinear')
            x11, x22, x33, x44 = self.sigmoid(x11), self.sigmoid(x22), self.sigmoid(x33), self.sigmoid(x44)
            return flow, x11, x22, x33, x44
        else:
            return flow


class UNet_Wrinkle_Video_Up(nn.Module):

    def __init__(self,
                 n_channels,
                 n_classes,
                 deep_supervision=False,
                 inference_mode=False,
                 deploy=False,
                 use_se=False,
                 init_weights=True):
        super(UNet_Wrinkle_Video_Up, self).__init__()
        self.n_channels = n_channels
        self.deep_supervision = deep_supervision
        self.deploy = deploy
        self.use_se = use_se
        
        self.inc = in_repvgg(n_channels, 8, stride=2, deploy=self.deploy, use_se=self.use_se)        # inconv(n_channels, 64)
        self.down1 = down_repvgg(8, 16, use_se=self.use_se)            # down(64, 128)
        self.down2 = down_repvgg(16, 32, use_se=self.use_se)           # down(128, 256)
        self.down3 = down_double_repvgg(32, 48, use_se=self.use_se)          # down(256, 512)
        self.down4 = down_triplet_repvgg(48, 48, use_se=self.use_se)          # down(512, 512)
        self.up1 = up_repvgg(96, 32, deploy=self.deploy, use_se=self.use_se, dim_reduce=True, inference_mode=inference_mode)       # concat(64+64)=128 -> 32
        self.up2 = up_repvgg(64, 16, deploy=self.deploy, use_se=self.use_se, dim_reduce=True, inference_mode=inference_mode)        # concat(32+32)=64  -> 16
        self.up3 = up_repvgg(32, 8, deploy=self.deploy, use_se=self.use_se, dim_reduce=True, inference_mode=inference_mode)         # concat(16+16)=32  -> 8
        self.up4 = up_repvgg(16, 8, deploy=self.deploy, use_se=self.use_se, dim_reduce=True, inference_mode=inference_mode)         # concat(8+8)=16    -> 4
        self.outc = outconv(8, n_classes, 3)       # outconv(64, n_classes)

        # Deep-supervision heads: only build when enabled, else their params never
        # receive gradient and DDP raises "parameters that were not used in
        # producing loss". Channels match x44/x33/x22/x11 = up1/up2/up3/up4 outputs.
        if self.deep_supervision:
            self.dsoutc4 = outconv(32, n_classes)   # x44 (up1) /8
            self.dsoutc3 = outconv(16, n_classes)   # x33 (up2) /4
            self.dsoutc2 = outconv(8, n_classes)    # x22 (up3) /2
            self.dsoutc1 = outconv(6, n_classes)    # x11 (up4) /1

        # self.sigmoid = nn.Sigmoid()
        self.alpha = nn.Parameter(torch.tensor(0.5))

        if init_weights:
            self.apply(weights_init(init_type='xavier'))
            # Zero-init the final 1x1 conv head so x0=0 at start ->
            # output = 0.5 + atan(alpha*0)/pi = 0.5 (neutral / identity retouch).
            nn.init.zeros_(self.outc.conv.weight)
            if self.outc.conv.bias is not None:
                nn.init.zeros_(self.outc.conv.bias)

    # def _map(self, x0):
    #     u = 0.5 + torch.atan(self.ALPHA * x0) / math.pi
    #     if not self.use_delta:
    #         return u, None
    #     n = self.n_classes
    #     flow = u[:, :n]
    #     delta = (u[:, n:] - 0.5) * (2.0 * self.delta_max)
    #     return flow, delta

    def forward(self, x):
        x1 = self.inc(x)            # 32            1
        x2 = self.down1(x1)         # 64            1/2
        x3 = self.down2(x2)         # 128           1/4
        x4 = self.down3(x3)         # 256           1/8
        x5 = self.down4(x4)         # 256           1/16
        # x5 = self.se(self.down4(x4))
        x44 = self.up1(x5, x4)      # 256           1/8
        x33 = self.up2(x44, x3)     # 128           1/4
        x22 = self.up3(x33, x2)     # 64            1/2
        x11 = self.up4(x22, x1)     # 32            1
        x11 = F.upsample_bilinear(x11, scale_factor=2)
        x0 = self.outc(x11)         # n_classes     1
        # x0 = self.sigmoid(x0)
        # x0 = 0.5 + 0.5 * F.softsign(x0)
        
        flow = 0.5 + torch.atan(self.alpha * x0) / torch.pi
        # flow = flow.expand(-1, self.n_channels, -1, -1)

        if self.deep_supervision:
            x11 = F.interpolate(
                self.dsoutc1(x11), x0.shape[2:], mode='bilinear')
            x22 = F.interpolate(
                self.dsoutc2(x22), x0.shape[2:], mode='bilinear')
            x33 = F.interpolate(
                self.dsoutc3(x33), x0.shape[2:], mode='bilinear')
            x44 = F.interpolate(
                self.dsoutc4(x44), x0.shape[2:], mode='bilinear')
            x11, x22, x33, x44 = self.sigmoid(x11), self.sigmoid(x22), self.sigmoid(x33), self.sigmoid(x44)
            return x0, x11, x22, x33, x44
        else:
            return flow


class UNet_RepVGG(nn.Module):

    def __init__(self,
                 n_channels,
                 n_classes,
                 deep_supervision=False,
                 deploy=False,
                 use_se=False,
                 init_weights=True):
        super(UNet_RepVGG, self).__init__()
        self.deep_supervision = deep_supervision
        self.deploy = deploy
        self.use_se = use_se
        
        self.inc = in_repvgg(n_channels, 32, deploy=self.deploy, use_se=self.use_se)        # inconv(n_channels, 64)
        self.down1 = down_repvgg(32, 64, deploy=self.deploy, use_se=self.use_se)            # down(64, 128)
        self.down2 = down_repvgg(64, 128, deploy=self.deploy, use_se=self.use_se)           # down(128, 256)
        self.down3 = down_repvgg(128, 256, deploy=self.deploy, use_se=self.use_se)          # down(256, 512)
        self.down4 = down_repvgg(256, 256, deploy=self.deploy, use_se=self.use_se)          # down(512, 512)
        self.up1 = up_repvgg(512, 128, deploy=self.deploy, use_se=self.use_se)              # up(1024, 256)
        self.up2 = up_repvgg(256, 64, deploy=self.deploy, use_se=self.use_se)               # up(512, 128)
        self.up3 = up_repvgg(128, 32, deploy=self.deploy, use_se=self.use_se)               # up(256, 64)
        self.up4 = up_repvgg(64, 32, deploy=self.deploy, use_se=self.use_se)                # up(128, 64)
        self.outc = out_repvgg(32, n_classes, deploy=self.deploy)       # outconv(64, n_classes)
        if self.deep_supervision:
            self.dsoutc4 = outconv(128, n_classes)                          # outconv(256, n_classes)
            self.dsoutc3 = outconv(64, n_classes)                           # outconv(128, n_classes)
            self.dsoutc2 = outconv(32, n_classes)                           # outconv(64, n_classes)
            self.dsoutc1 = outconv(32, n_classes)                           # outconv(32, n_classes)

        # self.sigmoid = nn.Sigmoid()

        if init_weights:
            self.apply(weights_init(init_type='xavier'))

    def forward(self, x):
        x1 = self.inc(x)            # 32            1
        x2 = self.down1(x1)         # 64            1/2
        x3 = self.down2(x2)         # 128           1/4
        x4 = self.down3(x3)         # 256           1/8
        x5 = self.down4(x4)         # 256           1/16
        x44 = self.up1(x5, x4)      # 256           1/8
        x33 = self.up2(x44, x3)     # 128           1/4
        x22 = self.up3(x33, x2)     # 64            1/2
        x11 = self.up4(x22, x1)     # 32            1
        x0 = self.outc(x11)         # n_classes     1
        # x0 = self.sigmoid(x0)
        if self.deep_supervision:
            x11 = F.interpolate(
                self.dsoutc1(x11), x0.shape[2:], mode='bilinear')
            x22 = F.interpolate(
                self.dsoutc2(x22), x0.shape[2:], mode='bilinear')
            x33 = F.interpolate(
                self.dsoutc3(x33), x0.shape[2:], mode='bilinear')
            x44 = F.interpolate(
                self.dsoutc4(x44), x0.shape[2:], mode='bilinear')
            x11, x22, x33, x44 = self.sigmoid(x11), self.sigmoid(x22), self.sigmoid(x33), self.sigmoid(x44)
            return x0, x11, x22, x33, x44
        else:
            return x0
        

class UNet_RepVGG_Retouch(nn.Module):

    def __init__(self,
                 n_channels,
                 n_classes,
                 deep_supervision=False,
                 deploy=False,
                 init_weights=True):
        super(UNet_RepVGG_Retouch, self).__init__()
        self.deep_supervision = deep_supervision
        self.deploy = deploy
        
        self.inc = in_repvgg(n_channels, 40, deploy=self.deploy)        # in_double_repvgg(n_channels, 32, deploy=self.deploy)      # inconv(n_channels, 64) 
        self.down1 = down_repvgg(40, 80, deploy=self.deploy)            # down_double_repvgg(32, 64, deploy=self.deploy)            # down(64, 128)
        self.down2 = down_repvgg(80, 160, deploy=self.deploy)           # down_double_repvgg(64, 128, deploy=self.deploy)           # down(128, 256)
        self.down3 = down_repvgg(160, 320, deploy=self.deploy)          # down_double_repvgg(128, 256, deploy=self.deploy)          # down(256, 512)
        self.down4 = down_repvgg(320, 320, deploy=self.deploy)          # down_double_repvgg(256, 256, deploy=self.deploy)          # down(512, 512)
        self.up1 = up_repvgg(640, 160, deploy=self.deploy)              # up(1024, 256)
        self.up2 = up_repvgg(320, 80, deploy=self.deploy)               # up(512, 128)
        self.up3 = up_repvgg(160, 40, deploy=self.deploy)               # up(256, 64)
        self.up4 = up_repvgg(80, 40, deploy=self.deploy)                # up(128, 64)
        self.outc = outconv(40, n_classes)                              # outconv(64, n_classes)
        
        if deep_supervision:
            self.dsoutc4 = outconv(160, n_classes)                          # outconv(256, n_classes)
            self.dsoutc3 = outconv(80, n_classes)                           # outconv(128, n_classes)
            self.dsoutc2 = outconv(40, n_classes)                           # outconv(64, n_classes)
            self.dsoutc1 = outconv(40, n_classes)                           # outconv(32, n_classes)

        self.sigmoid = nn.Sigmoid()

        if init_weights:
            self.apply(weights_init(init_type='xavier'))

    def forward(self, x):
        x1 = self.inc(x)            # 32            1
        x2 = self.down1(x1)         # 64            1/2
        x3 = self.down2(x2)         # 128           1/4
        x4 = self.down3(x3)         # 256           1/8
        x5 = self.down4(x4)         # 256           1/16
        x44 = self.up1(x5, x4)      # 256           1/8
        x33 = self.up2(x44, x3)     # 128           1/4
        x22 = self.up3(x33, x2)     # 64            1/2
        x11 = self.up4(x22, x1)     # 32            1
        x0 = self.outc(x11)         # n_classes     1
        x0 = self.sigmoid(x0)
        if self.deep_supervision:
            x11 = F.interpolate(
                self.dsoutc1(x11), x0.shape[2:], mode='bilinear')
            x22 = F.interpolate(
                self.dsoutc2(x22), x0.shape[2:], mode='bilinear')
            x33 = F.interpolate(
                self.dsoutc3(x33), x0.shape[2:], mode='bilinear')
            x44 = F.interpolate(
                self.dsoutc4(x44), x0.shape[2:], mode='bilinear')
            x11, x22, x33, x44 = self.sigmoid(x11), self.sigmoid(x22), self.sigmoid(x33), self.sigmoid(x44)
            return x0, x11, x22, x33, x44
        else:
            return x0


class UNet_RepVGG_Retouch_Double(nn.Module):

    def __init__(self,
                 n_channels,
                 n_classes,
                 deep_supervision=False,
                 deploy=False,
                 init_weights=True):
        super(UNet_RepVGG_Retouch_Double, self).__init__()
        self.deep_supervision = deep_supervision
        self.deploy = deploy
        
        self.inc = in_double_repvgg(n_channels, 32, deploy=self.deploy)         # inconv(n_channels, 64)            
        self.down1 = down_double_repvgg(32, 64, deploy=self.deploy)            # down(64, 128)
        self.down2 = down_double_repvgg(64, 128, deploy=self.deploy)           # down(128, 256)
        self.down3 = down_triplet_repvgg(128, 256, deploy=self.deploy)           # down(256, 512)
        self.down4 = down_triplet_repvgg(256, 256, deploy=self.deploy)           # down(512, 512)
        self.up1 = up_triplet_repvgg(512, 128, deploy=self.deploy)              # up(1024, 256)
        self.up2 = up_triplet_repvgg(256, 64, deploy=self.deploy)               # up(512, 128)
        self.up3 = up_double_repvgg(128, 32, deploy=self.deploy)                # up(256, 64)
        self.up4 = up_double_repvgg(64, 32, deploy=self.deploy)                # up(128, 64)
        self.outc = outconv(32, n_classes)                                      # outconv(64, n_classes)
        
        if deep_supervision:
            self.dsoutc4 = outconv(256, n_classes)                              # outconv(256, n_classes)
            self.dsoutc3 = outconv(128, n_classes)                              # outconv(128, n_classes)
            self.dsoutc2 = outconv(64, n_classes)                               # outconv(64, n_classes)
            self.dsoutc1 = outconv(64, n_classes)                               # outconv(32, n_classes)

        # self.sigmoid = nn.Sigmoid()

        if init_weights:
            self.apply(weights_init(init_type='xavier'))

    def forward(self, x):
        x1 = self.inc(x)            # 32            1
        x2 = self.down1(x1)         # 64            1/2
        x3 = self.down2(x2)         # 128           1/4
        x4 = self.down3(x3)         # 256           1/8
        x5 = self.down4(x4)         # 256           1/16
        x44 = self.up1(x5, x4)      # 256           1/8
        x33 = self.up2(x44, x3)     # 128           1/4
        x22 = self.up3(x33, x2)     # 64            1/2
        x11 = self.up4(x22, x1)     # 32            1
        x0 = self.outc(x11)         # n_classes     1
        # x0 = self.sigmoid(x0)
        if self.deep_supervision:
            x11 = F.interpolate(
                self.dsoutc1(x11), x0.shape[2:], mode='bilinear')
            x22 = F.interpolate(
                self.dsoutc2(x22), x0.shape[2:], mode='bilinear')
            x33 = F.interpolate(
                self.dsoutc3(x33), x0.shape[2:], mode='bilinear')
            x44 = F.interpolate(
                self.dsoutc4(x44), x0.shape[2:], mode='bilinear')
            x11, x22, x33, x44 = self.sigmoid(x11), self.sigmoid(x22), self.sigmoid(x33), self.sigmoid(x44)
            return x0, x11, x22, x33, x44
        else:
            return x0


class UNet_RepVGG_Retouch_Server(nn.Module):

    def __init__(self,
                 n_channels,
                 n_classes,
                 deep_supervision=False,
                 deploy=False,
                 init_weights=True):
        super(UNet_RepVGG_Retouch_Server, self).__init__()
        self.deep_supervision = deep_supervision
        self.deploy = deploy
        
        self.inc = in_double_repvgg(n_channels, 64, deploy=self.deploy)         # inconv(n_channels, 64) 
        self.down1 = down_double_repvgg(64, 128, deploy=self.deploy)            # down(64, 128)
        self.down2 = down_double_repvgg(128, 256, deploy=self.deploy)           # down(128, 256)
        self.down3 = down_triplet_repvgg(256, 512, deploy=self.deploy)           # down(256, 512)
        self.down4 = down_triplet_repvgg(512, 512, deploy=self.deploy)           # down(512, 512)
        self.up1 = up_triplet_repvgg(1024, 256, deploy=self.deploy)                     # up(1024, 256)
        self.up2 = up_triplet_repvgg(512, 128, deploy=self.deploy)                      # up(512, 128)
        self.up3 = up_double_repvgg(256, 64, deploy=self.deploy)                       # up(256, 64)
        self.up4 = up_double_repvgg(128, 64, deploy=self.deploy)                       # up(128, 64)
        self.outc = outconv(64, n_classes)                                      # outconv(64, n_classes)
        
        if deep_supervision:
            self.dsoutc4 = outconv(256, n_classes)                              # outconv(256, n_classes)
            self.dsoutc3 = outconv(128, n_classes)                              # outconv(128, n_classes)
            self.dsoutc2 = outconv(64, n_classes)                               # outconv(64, n_classes)
            self.dsoutc1 = outconv(64, n_classes)                               # outconv(32, n_classes)

        # self.sigmoid = nn.Sigmoid()

        if init_weights:
            self.apply(weights_init(init_type='xavier'))

    def forward(self, x):
        x1 = self.inc(x)            # 32            1
        x2 = self.down1(x1)         # 64            1/2
        x3 = self.down2(x2)         # 128           1/4
        x4 = self.down3(x3)         # 256           1/8
        x5 = self.down4(x4)         # 256           1/16
        x44 = self.up1(x5, x4)      # 256           1/8
        x33 = self.up2(x44, x3)     # 128           1/4
        x22 = self.up3(x33, x2)     # 64            1/2
        x11 = self.up4(x22, x1)     # 32            1
        x0 = self.outc(x11)         # n_classes     1
        # x0 = self.sigmoid(x0)
        if self.deep_supervision:
            x11 = F.interpolate(
                self.dsoutc1(x11), x0.shape[2:], mode='bilinear')
            x22 = F.interpolate(
                self.dsoutc2(x22), x0.shape[2:], mode='bilinear')
            x33 = F.interpolate(
                self.dsoutc3(x33), x0.shape[2:], mode='bilinear')
            x44 = F.interpolate(
                self.dsoutc4(x44), x0.shape[2:], mode='bilinear')
            x11, x22, x33, x44 = self.sigmoid(x11), self.sigmoid(x22), self.sigmoid(x33), self.sigmoid(x44)
            return x0, x11, x22, x33, x44
        else:
            return x0
        

class UNet_Retouch_MobileOne(nn.Module):

    def __init__(self,
                 n_channels,
                 n_classes,
                 inference_mode=False,
                 deep_supervision=False,
                 deploy=False,
                 variant="s0_75",
                 init_weights=True):
        super(UNet_Retouch_MobileOne, self).__init__()
        self.inference_mode = inference_mode
        self.deep_supervision = deep_supervision
        self.deploy = deploy
        self.variant = variant

        self.down = mobileone(inference_mode=self.inference_mode, variant=self.variant)
        # self.up1 = up_repvgg_mobileone(512, 128, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)                       # 384, 96 # 384, 128
        # self.up2 = up_repvgg_mobileone(256, 64, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)                        # 192, 48 # 192, 64
        # self.up3 = up_repvgg_mobileone(128, 32, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)                         # 96, 24  # 96, 32
        # self.up4 = up_repvgg_mobileone(64, 32, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)                         # 48, 24  # 56, 16   , final=False, n_classes=n_classes
        self.up1 = up_repvgg_mobileone_v2(512, 128, deploy=self.deploy)               # up(1024, 256)
        self.up2 = up_repvgg_mobileone_v2(256, 64, deploy=self.deploy)                # up(512, 128)
        self.up3 = up_repvgg_mobileone_v2(128, 32, deploy=self.deploy)                # up(256, 64)
        self.up4 = up_repvgg_mobileone_v2(64, 32, deploy=self.deploy)  
        self.outc = outconv(32, n_classes)                                      # outconv(64, n_classes)
        
        if deep_supervision:
            self.dsoutc4 = outconv(256, n_classes)                              # outconv(256, n_classes)
            self.dsoutc3 = outconv(128, n_classes)                              # outconv(128, n_classes)
            self.dsoutc2 = outconv(64, n_classes)                               # outconv(64, n_classes)
            self.dsoutc1 = outconv(64, n_classes)                               # outconv(32, n_classes)

        # self.sigmoid = nn.Sigmoid()

        if init_weights:
            self.apply(weights_init(init_type='xavier'))

    def forward(self, x):
        x1, x2, x3, x4, x5 = self.down(x)   # x1: 24 / x2: 32 / x3: 64 / x4: 128 / x5: 256
        x44 = self.up1(x5, x4)              # 384 -> 128           1/8
        x33 = self.up2(x44, x3)             # 192 -> 64            1/4
        x22 = self.up3(x33, x2)             # 96  -> 32            1/2
        x11 = self.up4(x22, x1)             # 56  -> 16            1
        x0 = self.outc(x11)                 # n_classes     1
        # x0 = x11
        # x0 = self.sigmoid(x0)
        if self.deep_supervision:
            x11 = F.interpolate(
                self.dsoutc1(x11), x0.shape[2:], mode='bilinear')
            x22 = F.interpolate(
                self.dsoutc2(x22), x0.shape[2:], mode='bilinear')
            x33 = F.interpolate(
                self.dsoutc3(x33), x0.shape[2:], mode='bilinear')
            x44 = F.interpolate(
                self.dsoutc4(x44), x0.shape[2:], mode='bilinear')
            x11, x22, x33, x44 = self.sigmoid(x11), self.sigmoid(x22), self.sigmoid(x33), self.sigmoid(x44)
            return x0, x11, x22, x33, x44
        else:
            return x0
        

class UNet_SkinRetouch_Mobile(nn.Module):

    def __init__(self,
                 n_channels,
                 n_classes,
                 inference_mode=False,
                 deep_supervision=False,
                 deploy=False,
                 variant="s0_75_skin",
                 init_weights=True):
        super(UNet_SkinRetouch_Mobile, self).__init__()
        self.inference_mode = inference_mode
        self.deep_supervision = deep_supervision
        self.deploy = deploy
        self.variant = variant

        self.down = mobileone(inference_mode=self.inference_mode, variant=self.variant)
        # self.down = create_RepVGG_AM(deploy=self.deploy)
        self.up1 = up_repvgg_mobileone(512, 128, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)                       # 384, 96 # 384, 128
        self.up2 = up_repvgg_mobileone(256, 64, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)                        # 192, 48 # 192, 64
        self.up3 = up_repvgg_mobileone(128, 32, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)                         # 96, 24  # 96, 32
        self.up4 = up_repvgg_mobileone(64, 32, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)                         # 48, 24  # 56, 16   , final=False, n_classes=n_classes
        # self.up1 = up_repvgg_mobileone_v3(512, 128, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)               # up(1024, 256)
        # self.up2 = up_repvgg_mobileone_v3(256, 64, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)                # up(512, 128)
        # self.up3 = up_repvgg_mobileone_v3(128, 32, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)                # up(256, 64)
        # self.up4 = up_repvgg_mobileone_v3(64, 32, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)
        # self.up1 = up_triplet_repvgg(512, 128, deploy=self.deploy)               # up(1024, 256)
        # self.up2 = up_triplet_repvgg(256, 64, deploy=self.deploy)                # up(512, 128)
        # self.up3 = up_double_repvgg(128, 32, deploy=self.deploy)                # up(256, 64)
        # self.up4 = up_double_repvgg(64, 32, deploy=self.deploy)
        self.outc = outconv(32, n_classes)                                      # outconv(64, n_classes)
        
        if deep_supervision:
            self.dsoutc4 = outconv(256, n_classes)                              # outconv(256, n_classes)
            self.dsoutc3 = outconv(128, n_classes)                              # outconv(128, n_classes)
            self.dsoutc2 = outconv(64, n_classes)                               # outconv(64, n_classes)
            self.dsoutc1 = outconv(64, n_classes)                               # outconv(32, n_classes)

        # self.sigmoid = nn.Sigmoid()

        if init_weights:
            self.apply(weights_init(init_type='xavier'))
            nn.init.zeros_(self.up_d1.weight)
            nn.init.zeros_(self.up_d1.bias)

    def forward(self, x):
        x1, x2, x3, x4, x5 = self.down(x)   # x1: 24 / x2: 32 / x3: 64 / x4: 128 / x5: 256
        x44 = self.up1(x5, x4)              # 384 -> 128           1/8
        x33 = self.up2(x44, x3)             # 192 -> 64            1/4
        x22 = self.up3(x33, x2)             # 96  -> 32            1/2
        x11 = self.up4(x22, x1)             # 56  -> 16            1
        x0 = self.outc(x11)                 # n_classes     1
        # x0 = x11
        # x0 = self.sigmoid(x0)
        if self.deep_supervision:
            x11 = F.interpolate(
                self.dsoutc1(x11), x0.shape[2:], mode='bilinear')
            x22 = F.interpolate(
                self.dsoutc2(x22), x0.shape[2:], mode='bilinear')
            x33 = F.interpolate(
                self.dsoutc3(x33), x0.shape[2:], mode='bilinear')
            x44 = F.interpolate(
                self.dsoutc4(x44), x0.shape[2:], mode='bilinear')
            x11, x22, x33, x44 = self.sigmoid(x11), self.sigmoid(x22), self.sigmoid(x33), self.sigmoid(x44)
            return x0, x11, x22, x33, x44
        else:
            return x0


class UNet_SkinRetouch_Mobile_Video(nn.Module):

    def __init__(self,
                 n_channels,
                 n_classes,
                 inference_mode=False,
                 deep_supervision=False,
                 deploy=False,
                 variant="s0_75_skin",
                 init_weights=True):
        super(UNet_SkinRetouch_Mobile_Video, self).__init__()
        self.inference_mode = inference_mode
        self.deep_supervision = deep_supervision
        self.deploy = deploy
        self.variant = variant

        self.down = mobileone(inference_mode=self.inference_mode, variant=self.variant)
        # self.down = create_RepVGG_AM(deploy=self.deploy)
        self.up1 = up_repvgg_mobileone(256, 128, inference_mode=self.inference_mode, merge_mode='sum', deploy=self.deploy, groups=256)                       # 384, 96 # 384, 128
        self.up2 = up_repvgg_mobileone(128, 64, inference_mode=self.inference_mode, merge_mode='sum', deploy=self.deploy, groups=128)                        # 192, 48 # 192, 64
        self.up3 = up_repvgg_mobileone(64, 32, inference_mode=self.inference_mode, merge_mode='sum', deploy=self.deploy, groups=64)                         # 96, 24  # 96, 32
        self.up4 = up_repvgg_mobileone(32, 8, inference_mode=self.inference_mode, merge_mode='sum', deploy=self.deploy, groups=32, notlast=False)                         # 48, 24  # 56, 16   , final=False, n_classes=n_classes
        # self.up1 = up_repvgg_mobileone_v3(512, 128, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)               # up(1024, 256)
        # self.up2 = up_repvgg_mobileone_v3(256, 64, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)                # up(512, 128)
        # self.up3 = up_repvgg_mobileone_v3(128, 32, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)                # up(256, 64)
        # self.up4 = up_repvgg_mobileone_v3(64, 32, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)
        # self.up1 = up_triplet_repvgg(512, 128, deploy=self.deploy)               # up(1024, 256)
        # self.up2 = up_triplet_repvgg(256, 64, deploy=self.deploy)                # up(512, 128)
        # self.up3 = up_double_repvgg(128, 32, deploy=self.deploy)                # up(256, 64)
        # self.up4 = up_double_repvgg(64, 32, deploy=self.deploy)
        self.outc = outconv(8, n_classes)                                      # outconv(64, n_classes)
        
        if deep_supervision:
            self.dsoutc4 = outconv(256, n_classes)                              # outconv(256, n_classes)
            self.dsoutc3 = outconv(128, n_classes)                              # outconv(128, n_classes)
            self.dsoutc2 = outconv(64, n_classes)                               # outconv(64, n_classes)
            self.dsoutc1 = outconv(64, n_classes)                               # outconv(32, n_classes)

        self.sigmoid = nn.Sigmoid()

        if init_weights:
            self.apply(weights_init(init_type='xavier'))
            # nn.init.zeros_(self.up_d1.weight)
            # nn.init.zeros_(self.up_d1.bias)

    def forward(self, x):
        x1, x2, x3, x4, x5 = self.down(x)   # x1: 24 / x2: 32 / x3: 64 / x4: 128 / x5: 256

        x44 = self.up1(x5, x4)              # 384 -> 128           1/8
        x33 = self.up2(x44, x3)             # 192 -> 64            1/4
        x22 = self.up3(x33, x2)             # 96  -> 32            1/2
        x11 = self.up4(x22, x1)             # 56  -> 16            1
        x0 = self.outc(x11)                 # n_classes     1
        # x0 = x11
        x0 = self.sigmoid(x0)
        if self.deep_supervision:
            x11 = F.interpolate(
                self.dsoutc1(x11), x0.shape[2:], mode='bilinear')
            x22 = F.interpolate(
                self.dsoutc2(x22), x0.shape[2:], mode='bilinear')
            x33 = F.interpolate(
                self.dsoutc3(x33), x0.shape[2:], mode='bilinear')
            x44 = F.interpolate(
                self.dsoutc4(x44), x0.shape[2:], mode='bilinear')
            x11, x22, x33, x44 = self.sigmoid(x11), self.sigmoid(x22), self.sigmoid(x33), self.sigmoid(x44)
            return x0, x11, x22, x33, x44
        else:
            return x0


class UNet_SkinRetouch_MV4_Video(nn.Module):
    """Video skin-retouch U-Net: MobileNetV4 encoder + RepVGG/MobileOne decoder.

    Mirrors ``UNet_SkinRetouch_RepGhost``'s decoder, swapping only the encoder:
      encoder : mobilenetv4 (stem_stride=2, depth=4) -> /2, /4, /8, /16
                (the /32 stage is not built; only x2, x4, x8, x16 are used)
      decoder : 1x1 reduce at /16 -> 3x up_repvgg (sum-merge) skip stages /16->/2
                -> up_mobileone upsamples /2->/1 (no skip) -> 1x1 flow head -> sigmoid.

    ``inference_mode`` builds the MobileOne decoder block in deploy form; ``deploy``
    does the same for the RepVGG blocks. Neither affects the timm MobileNetV4
    encoder (it has no train-time reparameterization).
    """

    def __init__(self,
                 n_channels,
                 n_classes,
                 inference_mode=False,
                 deep_supervision=False,
                 deploy=False,
                 variant="conv_small",
                 pretrained=False,
                 pretrained_path=None,
                 init_weights=True):
        super(UNet_SkinRetouch_MV4_Video, self).__init__()
        self.inference_mode = inference_mode
        self.deep_supervision = deep_supervision
        self.deploy = deploy
        self.variant = variant

        # depth=4, stem_stride=2: features -> [input(/1), stem(/2), /4, /8, /16].
        # The deepest /32 stage is intentionally not built; only x2,x4,x8,x16 used.
        self.down = mobilenetv4(
            in_channels=n_channels,
            variant=variant,
            pretrained=pretrained,
            depth=4,
            pretrained_path=pretrained_path,
            stem_stride=2,
        )
        enc_ch = getattr(self.down, "_out_channels", (3, 32, 32, 64, 96, 128))
        _, ch2, ch4, ch8, ch16, _ = enc_ch   # channels at /2, /4, /8, /16

        # Decoder mirrors UNet_SkinRetouch_RepGhost.
        self.dd_d8 = nn.Sequential(
            nn.Conv2d(ch16, ch8, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(ch8, affine=True),
            nn.ReLU(inplace=True),
        )
        # self.up_d8 = up_repvgg(ch8, ch4, merge_mode='sum', deploy=self.deploy)          # /16 -> /8
        # self.up_d8 = up_repvgg_mobileone(ch8 * 2, ch4, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy, groups=ch4) 
        self.up_d8 = up_repvgg(ch8 * 2, ch4, deploy=self.deploy, dim_reduce=True)  
        # self.up_d4 = up_repvgg(ch4, ch2, merge_mode='sum', deploy=self.deploy)          # /8  -> /4
        # self.up_d4 = up_repvgg_mobileone(ch4 * 2, ch2, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy, groups=ch4) 
        self.up_d4 = up_repvgg(ch4 * 2, ch2, deploy=self.deploy, dim_reduce=True) 
        # self.up_d2 = up_repvgg(ch2, ch2 // 2, merge_mode='sum', deploy=self.deploy)     # /4  -> /2
        # self.up_d2 = up_repvgg_mobileone(ch2 * 2, ch2 // 2, special_out_ch=ch2 // 4, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy, groups=ch2//4)
        self.up_d2 = up_repvgg(ch2 * 2, ch2 // 4, deploy=self.deploy, dim_reduce=True) 
        self.up_d1 = up_mobileone(ch2 // 4, n_classes, inference_mode=self.inference_mode)  # /2 -> /1
        # self.outc = nn.Conv2d(ch2//4, n_classes, kernel_size=1, stride=1, padding=0)

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        # self.sigmoid = nn.Tanh()    # nn.Sigmoid()

        # Learnable steepness of the atan output squashing: output = 0.5 + atan(alpha*z)/pi.
        # alpha>1 sharpens the center, alpha<1 softens it; the net learns the best value.
        self.alpha = nn.Parameter(torch.tensor(0.5))

        if deep_supervision:
            self.dsoutc3 = outconv(ch8, n_classes)
            self.dsoutc2 = outconv(ch4, n_classes)
            self.dsoutc1 = outconv(ch2, n_classes)

        if init_weights:
            for module in (self.up_d2, self.up_d4, self.up_d8, self.up_d1):
                module.apply(weights_init(init_type="xavier"))
            # Zero-init the final 1x1 conv head so d1=0 at start ->
            # output = 0.5 + atan(alpha*0)/pi = 0.5 (neutral / identity retouch).
            # up_d1.conv1 is a plain Conv2d (no BN/ReLU/skip), so zeroing it truly
            # zeroes the output; conv0 keeps its xavier init so learning can start.
            nn.init.zeros_(self.up_d1.conv1.weight)
            if self.up_d1.conv1.bias is not None:
                nn.init.zeros_(self.up_d1.conv1.bias)

    def forward(self, x):
        x0, x2, x4, x8, x16 = self.down(x)   # /1, /2, /4, /8, /16

        dd_d8 = self.dd_d8(x16)              # /16, ch16 -> ch8
        d8 = self.up_d8(dd_d8, x8)           # /16 -> /8
        d4 = self.up_d4(d8, x4)              # /8  -> /4
        d2 = self.up_d2(d4, x2)              # /4  -> /2
        d1 = self.up_d1(self.up(d2))         # /2  -> /1
        # d1 = self.up(d2)
        outc = d1
        # output = self.sigmoid(outc)
        # output = 0.5 + 0.5 * F.softsign(outc)
        output = 0.5 + torch.atan(self.alpha * outc) / torch.pi

        if not self.deep_supervision:
            return output

        target_size = output.shape[2:]
        aux1 = F.interpolate(self.dsoutc1(d2), target_size, mode="bilinear", align_corners=False)
        aux2 = F.interpolate(self.dsoutc2(d4), target_size, mode="bilinear", align_corners=False)
        aux3 = F.interpolate(self.dsoutc3(d8), target_size, mode="bilinear", align_corners=False)
        return output, torch.sigmoid(aux1), torch.sigmoid(aux2), torch.sigmoid(aux3)


class UNet_SkinRetouch_RepGhost(nn.Module):
    """Skin-retouch U-Net with a selectable RepGhostNet encoder."""

    def __init__(self,
                 n_channels,
                 n_classes,
                 deep_supervision=False,
                 inference_mode=False,
                 deploy=False,
                 variant="repghostnet_0_5x",
                 enable_se=False,
                 reparam=True,
                 reparam_bn=True,
                 reparam_identity=False,
                 pretrained=False,
                 pretrained_path=None,
                 init_weights=True):
        super(UNet_SkinRetouch_RepGhost, self).__init__()
        if variant not in _REPGHOST_VARIANTS:
            supported = ", ".join(_REPGHOST_VARIANTS)
            raise ValueError(f"Unsupported RepGhost variant {variant!r}. Available: {supported}")

        self.deep_supervision = deep_supervision
        self.inference_mode = inference_mode
        self.deploy = deploy
        self.variant = variant
        self.pretrained = pretrained
        width, _ = _REPGHOST_VARIANTS[variant]
        encoder_channels = _seg_out_channels(width)

        self.down = repghostnet(
            enable_se=enable_se,
            out_channels=encoder_channels,
            width=width,
            deploy=deploy,
            depth=5,
            return_x32=False,
            reparam=reparam,
            reparam_bn=reparam_bn,
            reparam_identity=reparam_identity,
        )
        if n_channels != 3:
            stem_channels = self.down.conv_stem.out_channels
            self.down.conv_stem = nn.Conv2d(
                n_channels, stem_channels, 3, 2, 1, bias=False
            )
            self.down._in_channels = n_channels

        _, ch2, ch4, ch8, ch16, _ = encoder_channels
        # print("ch2: {}, ch4: {}, ch8: {}, ch16: {}".format(ch2, ch4, ch8, ch16))
        
        # self.up_d8 = up_uib_mnv4_half(ch16, ch8, ch8, num_uib=2, expand_ratio=3.0, middle_dw_kernel=3)   # /16 -> /8
        # self.up_d4 = up_uib_mnv4_half(ch8, ch4, ch4, num_uib=2, expand_ratio=2.0, middle_dw_kernel=3)    # /8  -> /4
        # self.up_d2 = up_uib_mnv4_half(ch4, ch2, ch2, num_uib=1, expand_ratio=2.0, middle_dw_kernel=3)    # /4  -> /2
        # self.up_d1 = nn.Conv2d(ch2, n_classes, kernel_size=1, stride=1, padding=0)                       # /2  -> /1

        '''
        self.dd_d8 = nn.Sequential(nn.Conv2d(ch16, ch8, kernel_size=1, stride=1, padding=0),
                                   nn.BatchNorm2d(ch8, affine=True),
                                   nn.ReLU(inplace=True))
        self.up_d8 = up_repvgg(ch8, ch4, merge_mode='sum')
        # self.dd_d4 = nn.Conv2d(ch8, ch4, kernel_size=1, stride=1, padding=0)
        self.up_d4 = up_repvgg(ch4, ch2, merge_mode='sum')
        # self.dd_d2 = nn.Conv2d(ch4, ch2, kernel_size=1, stride=1, padding=0)
        self.up_d2 = up_repvgg(ch2, ch2//2, merge_mode='sum')
        self.up_d1 = up_mobileone(ch2//2, ch2//2)
        self.outc  = nn.Conv2d(ch2//2, n_classes, kernel_size=1, stride=1, padding=0)
        '''

        self.dd_d8 = nn.Sequential(
                    nn.Conv2d(ch16, ch8, kernel_size=1, stride=1, padding=0),
                    nn.BatchNorm2d(ch8, affine=True),
                    nn.ReLU(inplace=True),
        )
        # self.up_d8 = up_repvgg(ch8, ch4, merge_mode='sum', deploy=self.deploy)          # /16 -> /8
        self.up_d8 = up_repvgg_mobileone(ch8 * 2, ch4, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy, groups=ch4) 
        # self.up_d4 = up_repvgg(ch4, ch2, merge_mode='sum', deploy=self.deploy)          # /8  -> /4
        self.up_d4 = up_repvgg_mobileone(ch4 * 2, ch2, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy, groups=ch4) 
        # self.up_d2 = up_repvgg(ch2, ch2 // 2, merge_mode='sum', deploy=self.deploy)     # /4  -> /2
        self.up_d2 = up_repvgg_mobileone(ch2 * 2, ch2 // 2, special_out_ch=ch2 // 2, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy, groups=ch2//4) 
        self.up_d1 = up_mobileone(ch2 // 2, n_classes, inference_mode=self.inference_mode)  # /2 -> /1
        # self.outc = nn.Conv2d(ch2//4, n_classes, kernel_size=1, stride=1, padding=0)

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        # print("self.up_d2: {}".format(self.up_d2))
        # print("self.up_d1: {}".format(self.up_d1))

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.sigmoid = nn.Sigmoid()

        if deep_supervision:
            # self.dsoutc4 = outconv(ch16, n_classes)
            self.dsoutc3 = outconv(ch8, n_classes)
            self.dsoutc2 = outconv(ch4, n_classes)
            self.dsoutc1 = outconv(ch2, n_classes)

        if init_weights:
            for module in (self.up_d1, self.up_d2, self.up_d4, self.up_d8):
                module.apply(weights_init(init_type="xavier"))

            for m in self.up_d1.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.zeros_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        if pretrained:
            if not pretrained_path:
                warnings.warn(
                    "RepGhost pretrained=True but no pretrained_path was supplied; "
                    "using randomly initialized weights."
                )
            else:
                self._load_pretrained_weights(pretrained_path)

    def _load_pretrained_weights(self, pretrained_path):
        """Load either a full UNet/IFNet checkpoint or encoder-only weights."""
        checkpoint = torch.load(pretrained_path, map_location="cpu")
        if not isinstance(checkpoint, dict):
            raise TypeError(f"Checkpoint must be a state dict: {pretrained_path}")

        for wrapper_key in ("state_dict", "model_state_dict", "model"):
            if wrapper_key in checkpoint and isinstance(checkpoint[wrapper_key], dict):
                checkpoint = checkpoint[wrapper_key]
                break

        state_dict = {}
        for key, value in checkpoint.items():
            if not isinstance(key, str):
                continue
            while key.startswith(("module.", "_orig_mod.")):
                key = key.split(".", 1)[1]
            if key.startswith("netG."):
                key = key[len("netG."):]
            if key.startswith("block_stu."):
                key = key[len("block_stu."):]
            state_dict[key] = value

        unet_prefixes = (
            "down.", "dd_d8.", "up_d8.", "up_d4.", "up_d2.",
            "up_d1.", "outc.", "dsoutc1.", "dsoutc2.", "dsoutc3.",
        )
        if any(key.startswith(unet_prefixes) for key in state_dict):
            self.load_state_dict(state_dict, strict=True)
            print(f"Loaded full UNet_SkinRetouch_RepGhost weights from {pretrained_path}")
        else:
            self.down.load_state_dict(state_dict)
            print(f"Loaded RepGhost encoder weights from {pretrained_path}")

    def forward(self, x):
        x0, x2, x4, x8, x16 = self.down(x)
        
        # print("x16 shape: {}".format(x16.shape))
        # dd_d8 = self.dd_d8(x16)
        # d8 = self.up_d8(dd_d8, x8)
        # d4 = self.up_d4(d8, x4)
        # d2 = self.up_d2(d4, x2)
        # d1 = self.up_d1(self.up(d2))
        # outc = self.outc(d1)
        # output = self.sigmoid(outc)
        # output = outc + 0.5

        dd_d8 = self.dd_d8(x16)              # /16, ch16 -> ch8
        d8 = self.up_d8(dd_d8, x8)           # /16 -> /8
        d4 = self.up_d4(d8, x4)              # /8  -> /4
        d2 = self.up_d2(d4, x2)              # /4  -> /2
        d1 = self.up_d1(self.up(d2))         # /2  -> /1
        # d1 = self.up(d2)
        outc = d1
        output = self.sigmoid(outc)

        if not self.deep_supervision:
            return output

        target_size = output.shape[2:]
        aux1 = F.interpolate(self.dsoutc1(d2), target_size, mode="bilinear", align_corners=False)
        aux2 = F.interpolate(self.dsoutc2(d4), target_size, mode="bilinear", align_corners=False)
        aux3 = F.interpolate(self.dsoutc3(d8), target_size, mode="bilinear", align_corners=False)
        # aux4 = F.interpolate(self.dsoutc4(d16), target_size, mode="bilinear", align_corners=False)
        return output, torch.sigmoid(aux1), torch.sigmoid(aux2), torch.sigmoid(aux3)


class UNet_SkinRetouch_RepGhost_RepVGG(nn.Module):
    """Skin-retouch U-Net with a selectable RepGhostNet encoder."""

    def __init__(self,
                 n_channels,
                 n_classes,
                 deep_supervision=False,
                 deploy=False,
                 variant="repghostnet_0_5x",
                 enable_se=False,
                 reparam=True,
                 reparam_bn=True,
                 reparam_identity=False,
                 pretrained=False,
                 pretrained_path=None,
                 init_weights=True):
        super(UNet_SkinRetouch_RepGhost_RepVGG, self).__init__()
        if variant not in _REPGHOST_VARIANTS:
            supported = ", ".join(_REPGHOST_VARIANTS)
            raise ValueError(f"Unsupported RepGhost variant {variant!r}. Available: {supported}")

        self.deep_supervision = deep_supervision
        self.deploy = deploy
        self.variant = variant
        self.pretrained = pretrained
        width, _ = _REPGHOST_VARIANTS[variant]
        encoder_channels = _seg_out_channels(width)

        self.down = repghostnet(
            enable_se=enable_se,
            out_channels=encoder_channels,
            width=width,
            deploy=deploy,
            depth=5,
            return_x32=False,
            reparam=reparam,
            reparam_bn=reparam_bn,
            reparam_identity=reparam_identity,
        )
        if pretrained:
            if not pretrained_path:
                warnings.warn(
                    "RepGhost pretrained=True but no pretrained_path was supplied; "
                    "using randomly initialized encoder weights."
                )
            else:
                checkpoint = torch.load(pretrained_path, map_location="cpu")
                self.down.load_state_dict(checkpoint)
        if n_channels != 3:
            stem_channels = self.down.conv_stem.out_channels
            self.down.conv_stem = nn.Conv2d(
                n_channels, stem_channels, 3, 2, 1, bias=False
            )
            self.down._in_channels = n_channels

        _, ch2, ch4, ch8, ch16, _ = encoder_channels
        self.up_d8 = up_uib_mnv4_half(ch16, ch8, ch8, num_uib=2, expand_ratio=3.0, middle_dw_kernel=3)   # /16 -> /8
        self.up_d4 = up_uib_mnv4_half(ch8, ch4, ch4, num_uib=2, expand_ratio=2.0, middle_dw_kernel=3)    # /8  -> /4
        self.up_d2 = up_uib_mnv4_half(ch4, ch2, ch2, num_uib=1, expand_ratio=2.0, middle_dw_kernel=3)    # /4  -> /2
        self.up_d1 = nn.Conv2d(ch2, n_classes, kernel_size=1, stride=1, padding=0)                       # /2  -> /1

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        if deep_supervision:
            # self.dsoutc4 = outconv(ch16, n_classes)
            self.dsoutc3 = outconv(ch8, n_classes)
            self.dsoutc2 = outconv(ch4, n_classes)
            self.dsoutc1 = outconv(ch2, n_classes)

        if init_weights:
            for module in (self.up_d1, self.up_d2, self.up_d4, self.up_d8):
                module.apply(weights_init(init_type="xavier"))
            nn.init.zeros_(self.up_d1.weight)
            nn.init.zeros_(self.up_d1.bias)

    def forward(self, x):
        x0, x2, x4, x8, x16 = self.down(x)

        d8 = self.up_d8(x16, x8)
        d4 = self.up_d4(d8, x4)
        d2 = self.up_d2(d4, x2)
        d1 = self.up_d1(self.up(d2))
        output = 0.5 + d1

        if not self.deep_supervision:
            return output

        target_size = output.shape[2:]
        aux1 = F.interpolate(self.dsoutc1(d2), target_size, mode="bilinear", align_corners=False)
        aux2 = F.interpolate(self.dsoutc2(d4), target_size, mode="bilinear", align_corners=False)
        aux3 = F.interpolate(self.dsoutc3(d8), target_size, mode="bilinear", align_corners=False)
        # aux4 = F.interpolate(self.dsoutc4(d16), target_size, mode="bilinear", align_corners=False)
        return output, torch.sigmoid(aux1), torch.sigmoid(aux2), torch.sigmoid(aux3)


class UNet_SkinRetouch_Mobile_Mid(nn.Module):

    def __init__(self,
                 n_channels,
                 n_classes,
                 inference_mode=False,
                 deep_supervision=False,
                 deploy=False,
                 variant="s0_75_skin_mid",
                 init_weights=True):
        super(UNet_SkinRetouch_Mobile_Mid, self).__init__()
        self.inference_mode = inference_mode
        self.deep_supervision = deep_supervision
        self.deploy = deploy
        self.variant = variant

        self.down = mobileone(inference_mode=self.inference_mode, variant=self.variant)
        # self.down = create_RepVGG_AM(deploy=self.deploy)
        # self.up1 = up_repvgg_mobileone_v3(512, 128, deploy=self.deploy)               # up(1024, 256)
        # self.up2 = up_repvgg_mobileone_v3(256, 64, deploy=self.deploy)                # up(512, 128)
        # self.up3 = up_repvgg_mobileone_v3(128, 32, deploy=self.deploy)                # up(256, 64)
        # self.up4 = up_repvgg_mobileone_v3(64, 32, deploy=self.deploy)
        self.up1 = up_triplet_repvgg_v2(512, 128, deploy=self.deploy)               # up(1024, 256)
        self.up2 = up_triplet_repvgg_v2(256, 64, deploy=self.deploy)                # up(512, 128)
        self.up3 = up_double_repvgg_v2(128, 32, deploy=self.deploy)                # up(256, 64)
        self.up4 = up_double_repvgg_v2(64, 32, deploy=self.deploy)
        self.outc = outconv(32, n_classes)                                      # outconv(64, n_classes)
        
        if deep_supervision:
            self.dsoutc4 = outconv(256, n_classes)                              # outconv(256, n_classes)
            self.dsoutc3 = outconv(128, n_classes)                              # outconv(128, n_classes)
            self.dsoutc2 = outconv(64, n_classes)                               # outconv(64, n_classes)
            self.dsoutc1 = outconv(64, n_classes)                               # outconv(32, n_classes)

        # self.sigmoid = nn.Sigmoid()

        if init_weights:
            self.apply(weights_init(init_type='xavier'))
            nn.init.zeros_(self.outc.conv.weight)
            nn.init.zeros_(self.outc.conv.bias)

    def forward(self, x):
        x1, x2, x3, x4, x5 = self.down(x)   # x1: 24 / x2: 32 / x3: 64 / x4: 128 / x5: 256
        x44 = self.up1(x5, x4)              # 384 -> 128           1/8
        x33 = self.up2(x44, x3)             # 192 -> 64            1/4
        x22 = self.up3(x33, x2)             # 96  -> 32            1/2
        x11 = self.up4(x22, x1)             # 56  -> 16            1
        x0 = self.outc(x11)                 # n_classes     1
        # x0 = x11
        # x0 = self.sigmoid(x0)
        x0 = 0.5 + x0

        if self.deep_supervision:
            x11 = F.interpolate(
                self.dsoutc1(x11), x0.shape[2:], mode='bilinear')
            x22 = F.interpolate(
                self.dsoutc2(x22), x0.shape[2:], mode='bilinear')
            x33 = F.interpolate(
                self.dsoutc3(x33), x0.shape[2:], mode='bilinear')
            x44 = F.interpolate(
                self.dsoutc4(x44), x0.shape[2:], mode='bilinear')
            x11, x22, x33, x44 = self.sigmoid(x11), self.sigmoid(x22), self.sigmoid(x33), self.sigmoid(x44)
            return x0, x11, x22, x33, x44
        else:
            return x0


class UNet_Retouch_VGGNet(nn.Module):

    def __init__(self,
                 n_channels,
                 n_classes,
                 deep_supervision=False,
                 deploy=False,
                 init_weights=True):
        super(UNet_Retouch_VGGNet, self).__init__()
        self.deep_supervision = deep_supervision
        self.deploy = deploy

        # self.down = mobileone(inference_mode=self.inference_mode, variant=self.variant)
        self.down = create_RepVGG_A(deploy=self.deploy)
        self.up1 = up_double_repvgg(512, 128, deploy=self.deploy)               # up(1024, 256)
        self.up2 = up_double_repvgg(256, 64, deploy=self.deploy)                # up(512, 128)
        self.up3 = up_double_repvgg(128, 32, deploy=self.deploy)                # up(256, 64)
        self.up4 = up_double_repvgg(64, 32, deploy=self.deploy)                 # up(128, 64)
        self.outc = outconv(32, n_classes)                                      # outconv(64, n_classes)

        if deep_supervision:
            self.dsoutc4 = outconv(256, n_classes)                              # outconv(256, n_classes)
            self.dsoutc3 = outconv(128, n_classes)                              # outconv(128, n_classes)
            self.dsoutc2 = outconv(64, n_classes)                               # outconv(64, n_classes)
            self.dsoutc1 = outconv(64, n_classes)                               # outconv(32, n_classes)

        self.sigmoid = nn.Sigmoid()

        if init_weights:
            self.apply(weights_init(init_type='xavier'))

    def forward(self, x):
        x1, x2, x3, x4, x5 = self.down(x)   # x1: 24 / x2: 32 / x3: 64 / x4: 128 / x5: 256
        x44 = self.up1(x5, x4)              # 384 -> 128           1/8
        x33 = self.up2(x44, x3)             # 192 -> 64            1/4
        x22 = self.up3(x33, x2)             # 96  -> 32            1/2
        x11 = self.up4(x22, x1)             # 56  -> 16            1
        x0 = self.outc(x11)                 # n_classes     1
        # x0 = x11
        x0 = self.sigmoid(x0)
        if self.deep_supervision:
            x11 = F.interpolate(
                self.dsoutc1(x11), x0.shape[2:], mode='bilinear')
            x22 = F.interpolate(
                self.dsoutc2(x22), x0.shape[2:], mode='bilinear')
            x33 = F.interpolate(
                self.dsoutc3(x33), x0.shape[2:], mode='bilinear')
            x44 = F.interpolate(
                self.dsoutc4(x44), x0.shape[2:], mode='bilinear')
            x11, x22, x33, x44 = self.sigmoid(x11), self.sigmoid(x22), self.sigmoid(x33), self.sigmoid(x44)
            return x0, x11, x22, x33, x44
        else:
            return x0
        
        
# class UNet_Retouch_ConvNeXtV2(nn.Module):

#     def __init__(self,
#                  n_channels,
#                  n_classes,
#                  deep_supervision=False,
#                  deploy=False,
#                  init_weights=True):
#         super(UNet_Retouch_ConvNeXtV2, self).__init__()
#         self.deep_supervision = deep_supervision
#         self.deploy = deploy

#         # self.down = mobileone(inference_mode=self.inference_mode, variant=self.variant)
#         # self.down = create_RepVGG_A(deploy=self.deploy)
#         self.down = convnext_pico()
#         self.up1 = up_double_repvgg(512, 128, deploy=self.deploy)               # up(1024, 256)
#         self.up2 = up_double_repvgg(256, 64, deploy=self.deploy)                # up(512, 128)
#         self.up3 = up_double_repvgg(128, 32, deploy=self.deploy)                # up(256, 64)
#         self.up4 = up_double_repvgg(64, 32, deploy=self.deploy)                 # up(128, 64)
#         self.outc = outconv(32, n_classes)                                      # outconv(64, n_classes)

#         if deep_supervision:
#             self.dsoutc4 = outconv(256, n_classes)                              # outconv(256, n_classes)
#             self.dsoutc3 = outconv(128, n_classes)                              # outconv(128, n_classes)
#             self.dsoutc2 = outconv(64, n_classes)                               # outconv(64, n_classes)
#             self.dsoutc1 = outconv(64, n_classes)                               # outconv(32, n_classes)

#         # self.sigmoid = nn.Sigmoid()

#         if init_weights:
#             self.apply(weights_init(init_type='xavier'))

#     def forward(self, x):
#         x1, x2, x3, x4, x5 = self.down(x)   # x1: 24 / x2: 32 / x3: 64 / x4: 128 / x5: 256
#         x44 = self.up1(x5, x4)              # 384 -> 128           1/8
#         x33 = self.up2(x44, x3)             # 192 -> 64            1/4
#         x22 = self.up3(x33, x2)             # 96  -> 32            1/2
#         x11 = self.up4(x22, x1)             # 56  -> 16            1
#         x0 = self.outc(x11)                 # n_classes     1
#         # x0 = x11
#         # x0 = self.sigmoid(x0)
#         if self.deep_supervision:
#             x11 = F.interpolate(
#                 self.dsoutc1(x11), x0.shape[2:], mode='bilinear')
#             x22 = F.interpolate(
#                 self.dsoutc2(x22), x0.shape[2:], mode='bilinear')
#             x33 = F.interpolate(
#                 self.dsoutc3(x33), x0.shape[2:], mode='bilinear')
#             x44 = F.interpolate(
#                 self.dsoutc4(x44), x0.shape[2:], mode='bilinear')
#             x11, x22, x33, x44 = self.sigmoid(x11), self.sigmoid(x22), self.sigmoid(x33), self.sigmoid(x44)
#             return x0, x11, x22, x33, x44
#         else:
#             return x0


class IFNet_RepVGG(nn.Module):
    def __init__(self, input_nc, deep_supervision=False):
        super(IFNet_RepVGG, self).__init__()
        self.deep_supervision = deep_supervision
        self.block_stu = UNet_RepVGG(input_nc, 3, deep_supervision=deep_supervision)

    def warp(self, tenInput, tenFlow):
        tenOut = (1 - 2 * tenFlow) * tenInput * tenInput + 2 * tenFlow * tenInput
        # tenOut = tenOut.clamp(0.0, 1.0)
        tenOut = (tenOut - 0.5) * 2
        return tenOut
    
    def forward(self, real_A, base_A):
        if self.deep_supervision:
            flow_stu, flow_stu_11, flow_stu_22, flow_stu_33, flow_stu_44 = self.block_stu(real_A)
            merged_stu = self.warp(base_A.detach(), flow_stu)
            return merged_stu, flow_stu, flow_stu_11, flow_stu_22, flow_stu_33, flow_stu_44
        else:
            flow_stu = self.block_stu(real_A)
            merged_stu = self.warp(base_A.detach(), flow_stu)
            return merged_stu, flow_stu
    

class IFNet_RepVGG_Retouch(nn.Module):
    def __init__(self, input_nc, deep_supervision=False):
        super(IFNet_RepVGG_Retouch, self).__init__()
        self.deep_supervision = deep_supervision
        # self.block_stu = UNet_RepVGG_Retouch(input_nc, 3, deep_supervision=deep_supervision)
        # self.block_stu = UNet_RepVGG_Retouch_Double(input_nc, 3, deep_supervision=deep_supervision)
        # self.block_stu = UNet_RepVGG_Retouch_Server(input_nc, 3, deep_supervision=deep_supervision)
        self.block_stu = UNet_Retouch_VGGNet(input_nc, 3, deep_supervision=deep_supervision)

    def warp(self, tenInput, tenFlow):
        tenOut = (1 - 2 * tenFlow) * tenInput * tenInput + 2 * tenFlow * tenInput
        # tenOut = tenOut.clamp(0.0, 1.0)
        tenOut = (tenOut - 0.5) * 2
        return tenOut
    
    def forward(self, real_A, base_A):
        if self.deep_supervision:
            flow_stu, flow_stu_11, flow_stu_22, flow_stu_33, flow_stu_44 = self.block_stu(real_A)
            # flow_stu = flow_stu.clamp(0.5, 1.0)
            flow_stu_11, flow_stu_22, flow_stu_33, flow_stu_44 = flow_stu_11.clamp(0.5, 1.0), flow_stu_22.clamp(0.5, 1.0), flow_stu_33.clamp(0.5, 1.0), flow_stu_44.clamp(0.5, 1.0)
            merged_stu = self.warp(base_A.detach(), flow_stu)
            merged_stu_11 = self.warp(base_A.detach(), flow_stu_11)
            merged_stu_22 = self.warp(base_A.detach(), flow_stu_22)
            merged_stu_33 = self.warp(base_A.detach(), flow_stu_33)
            merged_stu_44 = self.warp(base_A.detach(), flow_stu_44)
            return merged_stu, flow_stu, merged_stu_11, merged_stu_22, merged_stu_33, merged_stu_44
        else:
            flow_stu = self.block_stu(real_A)
            # flow_stu = flow_stu.clamp(0.5, 1.0)
            merged_stu = self.warp(base_A.detach(), flow_stu)
            return merged_stu, flow_stu
        

class IFNet_MobileOne_Retouch(nn.Module):
    def __init__(self, input_nc, deep_supervision=False):
        super(IFNet_MobileOne_Retouch, self).__init__()
        self.deep_supervision = deep_supervision
        # self.block_stu = UNet_RepVGG_Retouch(input_nc, 3, deep_supervision=deep_supervision)
        self.block_stu = UNet_Retouch_MobileOne(input_nc, 3, deep_supervision=deep_supervision)

    def warp(self, tenInput, tenFlow):
        tenOut = (1 - 2 * tenFlow) * tenInput * tenInput + 2 * tenFlow * tenInput
        tenOut = (tenOut - 0.5) * 2
        return tenOut
    
    def forward(self, real_A, base_A):
        if self.deep_supervision:
            flow_stu, flow_stu_11, flow_stu_22, flow_stu_33, flow_stu_44 = self.block_stu(real_A)
            flow_stu_11, flow_stu_22, flow_stu_33, flow_stu_44 = flow_stu_11.clamp(0.5, 1.0), flow_stu_22.clamp(0.5, 1.0), flow_stu_33.clamp(0.5, 1.0), flow_stu_44.clamp(0.5, 1.0)
            merged_stu = self.warp(base_A.detach(), flow_stu)
            merged_stu_11 = self.warp(base_A.detach(), flow_stu_11)
            merged_stu_22 = self.warp(base_A.detach(), flow_stu_22)
            merged_stu_33 = self.warp(base_A.detach(), flow_stu_33)
            merged_stu_44 = self.warp(base_A.detach(), flow_stu_44)
            return merged_stu, flow_stu, merged_stu_11, merged_stu_22, merged_stu_33, merged_stu_44
        else:
            flow_stu = self.block_stu(real_A)
            merged_stu = self.warp(base_A.detach(), flow_stu)
            return merged_stu, flow_stu


class IFNet_Mobile_SkinRetouch(nn.Module):
    def __init__(self, input_nc, deep_supervision=False):
        super(IFNet_Mobile_SkinRetouch, self).__init__()
        self.deep_supervision = deep_supervision
        # self.block_stu = UNet_RepVGG_Retouch(input_nc, 3, deep_supervision=deep_supervision)
        self.block_stu = UNet_SkinRetouch_Mobile(input_nc, 3, deep_supervision=deep_supervision)

    def warp(self, tenInput, tenFlow):
        tenOut = (1 - 2 * tenFlow) * tenInput * tenInput + 2 * tenFlow * tenInput
        tenOut = tenOut.clamp(0.0, 1.0)
        tenOut = (tenOut - 0.5) * 2
        return tenOut
    
    def forward(self, real_A, base_A):
        if self.deep_supervision:
            flow_stu, flow_stu_11, flow_stu_22, flow_stu_33, flow_stu_44 = self.block_stu(real_A)
            flow_stu_11, flow_stu_22, flow_stu_33, flow_stu_44 = flow_stu_11.clamp(0.5, 1.0), flow_stu_22.clamp(0.5, 1.0), flow_stu_33.clamp(0.5, 1.0), flow_stu_44.clamp(0.5, 1.0)
            merged_stu = self.warp(base_A.detach(), flow_stu)
            merged_stu_11 = self.warp(base_A.detach(), flow_stu_11)
            merged_stu_22 = self.warp(base_A.detach(), flow_stu_22)
            merged_stu_33 = self.warp(base_A.detach(), flow_stu_33)
            merged_stu_44 = self.warp(base_A.detach(), flow_stu_44)
            return merged_stu, flow_stu, merged_stu_11, merged_stu_22, merged_stu_33, merged_stu_44
        else:
            flow_stu = self.block_stu(real_A)
            merged_stu = self.warp(base_A.detach(), flow_stu)
            return merged_stu, flow_stu


class IFNet_Mobile_SkinRetouch_Mid(nn.Module):
    def __init__(self, input_nc, deep_supervision=False):
        super(IFNet_Mobile_SkinRetouch_Mid, self).__init__()
        self.deep_supervision = deep_supervision
        # self.block_stu = UNet_RepVGG_Retouch(input_nc, 3, deep_supervision=deep_supervision)
        self.block_stu = UNet_SkinRetouch_Mobile_Mid(input_nc, 3, deep_supervision=deep_supervision)

    def warp(self, tenInput, tenFlow, grad_gate_floor=0.05):
        # tenOut = tenInput^2 + 2*tenFlow*gate(tenInput), gate(x) = x*(1-x).
        # d(tenOut)/d(tenFlow) = 2*gate(x) vanishes as x -> 0 or 1, so near-black/
        # near-white pixels (e.g. dark blemishes) give the flow head ~0 training
        # signal from the reconstruction losses, letting it drift to noise there.
        # Floor the gate ONLY for the tenFlow-gradient path (forward value is left
        # bit-identical, so pinned black/white behavior and existing FlowGT math
        # are unaffected) so the flow head keeps learning at those pixels too.
        gate = tenInput * (1.0 - tenInput)
        floored_gate = gate.clamp(min=grad_gate_floor).detach()
        flow_term = tenFlow * gate + (tenFlow - tenFlow.detach()) * (floored_gate - gate.detach())
        tenOut = tenInput * tenInput + 2 * flow_term
        # tenOut = tenOut.clamp(0.0, 1.0)
        tenOut = (tenOut - 0.5) * 2
        return tenOut
    
    def forward(self, real_A, base_A):
        if self.deep_supervision:
            flow_stu, flow_stu_11, flow_stu_22, flow_stu_33, flow_stu_44 = self.block_stu(real_A)
            flow_stu_11, flow_stu_22, flow_stu_33, flow_stu_44 = flow_stu_11.clamp(0.5, 1.0), flow_stu_22.clamp(0.5, 1.0), flow_stu_33.clamp(0.5, 1.0), flow_stu_44.clamp(0.5, 1.0)
            merged_stu = self.warp(base_A.detach(), flow_stu)
            merged_stu_11 = self.warp(base_A.detach(), flow_stu_11)
            merged_stu_22 = self.warp(base_A.detach(), flow_stu_22)
            merged_stu_33 = self.warp(base_A.detach(), flow_stu_33)
            merged_stu_44 = self.warp(base_A.detach(), flow_stu_44)
            return merged_stu, flow_stu, merged_stu_11, merged_stu_22, merged_stu_33, merged_stu_44
        else:
            flow_stu = self.block_stu(real_A)
            merged_stu = self.warp(base_A.detach(), flow_stu)
            return merged_stu, flow_stu
        

class Mnv4Bottleneck(nn.Module):
    """Bottleneck refinement at the deepest encoder scale (3 stacked blocks, diagram-style)."""

    def __init__(self, ch, num_blocks=3, expand_ratio=2.0):
        super(Mnv4Bottleneck, self).__init__()
        blocks = []
        for i in range(num_blocks):
            blocks.append(UIBLite(
                ch, ch,
                expand_ratio=expand_ratio,
                start_dw_kernel=3,
                middle_dw_kernel=3 if i == 0 else 0,
            ))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        return self.blocks(x)


class UNet_SkinRetouch_MobilenetV4(nn.Module):
    """
    MobileNetV4 encoder + U-Net-style decoder (skip merge via **add**, not concat).

    Mirrors the classic U-Net layout from the reference diagram:
      encoder : /1 -> /2 -> /4 -> /8 -> /16  (MobileNetV4 stem_stride=1, depth=5)
      bottleneck : 3 refinement blocks at /16
      decoder : 4 upsample stages, each upsample x2 + add skip + 2 UIB blocks
      head    : light refine + 1x1 flow output at full input resolution

    Skip connections use element-wise add (via ``up_uib_mnv4_half`` 1x1 projections).
    """

    def __init__(self,
                 n_channels,
                 n_classes,
                 deep_supervision=False,
                 variant="conv_small",
                 pretrained=False,
                 pretrained_path=None,
                 init_weights=True):
        super(UNet_SkinRetouch_MobilenetV4, self).__init__()
        self.deep_supervision = deep_supervision
        self.variant = variant

        # depth=5: input + stem(/1) + 4 block stages -> /1,/2,/4,/8,/16
        self.down = mobilenetv4(
            in_channels=n_channels,
            variant=variant,
            pretrained=pretrained,
            depth=5,
            pretrained_path=pretrained_path,
            stem_stride=1,
        )
        enc_ch = getattr(self.down, "_out_channels", (3, 32, 32, 64, 96, 128))
        ch1, ch2, ch4, ch8, ch16 = enc_ch[1], enc_ch[2], enc_ch[3], enc_ch[4], enc_ch[5]

        # Bottleneck: 3 conv-style UIB blocks at /16 (deepest scale)
        self.bottleneck = Mnv4Bottleneck(ch16, num_blocks=3, expand_ratio=2.0)

        # Decoder: 4 upsample + add-skip stages, 2 UIB blocks each (diagram: 2 conv per stage)
        self.up_d8 = up_uib_mnv4_half(ch16, ch8, ch8, num_uib=2, expand_ratio=3.0, middle_dw_kernel=3)   # /16 -> /8
        self.up_d4 = up_uib_mnv4_half(ch8, ch4, ch4, num_uib=2, expand_ratio=2.0, middle_dw_kernel=3)    # /8  -> /4
        self.up_d2 = up_uib_mnv4_half(ch4, ch2, ch2, num_uib=2, expand_ratio=2.0, middle_dw_kernel=3)    # /4  -> /2
        self.up_d1 = up_uib_mnv4_half(ch2, ch1, ch1, num_uib=2, expand_ratio=2.0, middle_dw_kernel=0)    # /2  -> /1

        # Final refine at full resolution (diagram: extra conv before output head)
        self.out_refine = UIBLite(ch1, ch1, expand_ratio=2.0, start_dw_kernel=3, middle_dw_kernel=0)
        self.outc = outconv(ch1, n_classes)

        if init_weights:
            decoder_modules = (
                self.bottleneck, self.up_d8, self.up_d4, self.up_d2, self.up_d1,
                self.out_refine, self.outc,
            )
            if pretrained or pretrained_path is not None:
                for m in decoder_modules:
                    m.apply(weights_init(init_type='xavier'))
            else:
                self.apply(weights_init(init_type='xavier'))
            nn.init.zeros_(self.outc.conv.weight)
            nn.init.zeros_(self.outc.conv.bias)

    def forward(self, x):
        feats = self.down(x)
        # feats (stem_stride=1, depth=5): [input, stem(/1), /2, /4, /8, /16]
        x1, x2, x4, x8, x16 = feats[1], feats[2], feats[3], feats[4], feats[5]

        b = self.bottleneck(x16)
        d8 = self.up_d8(b, x8)
        d4 = self.up_d4(d8, x4)
        d2 = self.up_d2(d4, x2)
        d1 = self.up_d1(d2, x1)

        d1 = self.out_refine(d1)
        x0 = self.outc(d1)
        if x0.shape[2:] != x.shape[2:]:
            x0 = F.interpolate(x0, size=x.shape[2:], mode='bilinear', align_corners=False)
        x0 = 0.5 + x0
        return x0


class IFNet_Mobile_SkinRetouch_MobilenetV4(nn.Module):
    def __init__(self, input_nc, deep_supervision=False, variant="conv_small",
                 pretrained=False, pretrained_path=None):
        super(IFNet_Mobile_SkinRetouch_MobilenetV4, self).__init__()
        self.deep_supervision = deep_supervision
        self.block_stu = UNet_SkinRetouch_MobilenetV4(
            input_nc, 3, deep_supervision=False, variant=variant,
            pretrained=pretrained, pretrained_path=pretrained_path
        )

    def warp(self, tenInput, tenFlow):
        tenOut = (1 - 2 * tenFlow) * tenInput * tenInput + 2 * tenFlow * tenInput
        tenOut = (tenOut - 0.5) * 2
        return tenOut

    def forward(self, real_A, base_A):
        flow_stu = self.block_stu(real_A)
        # flow is full-res; keep a safety resize if base_A ever differs.
        if base_A.shape[2:] != flow_stu.shape[2:]:
            base_A = F.interpolate(base_A, size=flow_stu.shape[2:], mode='bilinear', align_corners=False)
        merged_stu = self.warp(base_A.detach(), flow_stu)
        return merged_stu, flow_stu


class IFNet_Mobile_SkinRetouch_RepGhostNet(nn.Module):
    def __init__(self, input_nc, deep_supervision=False, variant="conv_small", inference_mode=False,
                 pretrained=False, pretrained_path=None):
        super(IFNet_Mobile_SkinRetouch_RepGhostNet, self).__init__()
        self.deep_supervision = deep_supervision
        self.inference_mode = inference_mode
        # self.block_stu = UNet_SkinRetouch_RepGhost(
        #     input_nc, 3, deep_supervision=False, variant=variant, inference_mode=self.inference_mode,
        # ) #  pretrained=pretrained, pretrained_path=pretrained_path
        # self.block_stu = UNet_SkinRetouch_Mobile_Video(
        #     input_nc, 3, deep_supervision=False, variant=variant,
        # )
        # self.block_stu = UNet_SkinRetouch_MV4_Video(
        #     input_nc, 3, deep_supervision=False, variant=variant,
        # )
        self.block_stu = UNet_RepVGG_Video(
            input_nc, 3, deep_supervision=False, 
        ) # use_delta=True, delta_max=0.25,
        # self.block_stu = UNet_Wrinkle_Video_Up(
        #     input_nc, 3, deep_supervision=False, 
        # )

    def warp(self, tenInput, tenFlow):
        """Pegtop soft light on the [0,1] input, returned in the [-1,1] domain."""
        tenOut = (1 - 2 * tenFlow) * tenInput * tenInput + 2 * tenFlow * tenInput
        tenOut = (tenOut - 0.5) * 2
        return tenOut

    def forward(self, real_A, base_A):
        flow_stu = self.block_stu(real_A)
        # flow is full-res; keep a safety resize if base_A ever differs.
        if base_A.shape[2:] != flow_stu.shape[2:]:
            base_A = F.interpolate(base_A, size=flow_stu.shape[2:], mode='bilinear', align_corners=False)
        # Pegtop alone is a convex blend of x^2 and 2x-x^2, both in [0,1] for
        # x in [0,1], so the result is bounded without an explicit clamp.
        merged_stu = self.warp(base_A.detach(), flow_stu)
        return merged_stu, flow_stu


class IFNet_MobileOne_Inpainting(nn.Module):
    def __init__(self, input_nc, deep_supervision=False):
        super(IFNet_MobileOne_Inpainting, self).__init__()
        self.deep_supervision = deep_supervision
        # self.block_stu = UNet_RepVGG_Retouch(input_nc, 3, deep_supervision=deep_supervision)
        self.block_stu = UNet_Retouch_MobileOne(input_nc, 3, deep_supervision=deep_supervision)

    def warp(self, tenInput, tenFlow):
        tenOut = (1 - 2 * tenFlow) * tenInput * tenInput + 2 * tenFlow * tenInput
        tenOut = (tenOut - 0.5) * 2
        return tenOut
    
    def forward(self, real_A, base_A):
        if self.deep_supervision:
            flow_stu, flow_stu_11, flow_stu_22, flow_stu_33, flow_stu_44 = self.block_stu(real_A)
            flow_stu_11, flow_stu_22, flow_stu_33, flow_stu_44 = flow_stu_11.clamp(0.5, 1.0), flow_stu_22.clamp(0.5, 1.0), flow_stu_33.clamp(0.5, 1.0), flow_stu_44.clamp(0.5, 1.0)
            merged_stu = self.warp(base_A.detach(), flow_stu)
            merged_stu_11 = self.warp(base_A.detach(), flow_stu_11)
            merged_stu_22 = self.warp(base_A.detach(), flow_stu_22)
            merged_stu_33 = self.warp(base_A.detach(), flow_stu_33)
            merged_stu_44 = self.warp(base_A.detach(), flow_stu_44)
            return merged_stu, flow_stu, merged_stu_11, merged_stu_22, merged_stu_33, merged_stu_44
        else:
            flow_stu = self.block_stu(real_A)
            merged_stu = self.warp(base_A.detach(), flow_stu)
            return merged_stu, flow_stu


class IFNet_RepVGG_Retouch_ONNX(nn.Module):
    def __init__(self, input_nc, n_classes=3, deep_supervision=False, deploy=False):
        super(IFNet_RepVGG_Retouch_ONNX, self).__init__()
        self.block_stu = UNet_RepVGG_Retouch_Server(input_nc, n_classes, deep_supervision=deep_supervision, deploy=deploy)

    # def warp(self, tenInput, tenFlow):
    #     tenOut = (1 - 2 * tenFlow) * tenInput * tenInput + 2 * tenFlow * tenInput
    #     # tenOut = tenOut.clamp(0.0, 1.0)
    #     tenOut = (tenOut - 0.5) * 2
    #     return tenOut
    
    def forward(self, real_A):
        flow_stu = self.block_stu(real_A)
        return flow_stu


'''
class UNet_RepVGG_Convert(nn.Module):

    def __init__(self,
                 n_channels,
                 n_classes,
                 deep_supervision=False,
                 deploy=False,
                 use_se=True,
                 init_weights=True):
        super(UNet_RepVGG_Convert, self).__init__()
        self.deep_supervision = deep_supervision
        self.deploy = deploy
        self.use_se = use_se
        
        self.inc = in_repvgg(n_channels, 24, deploy=self.deploy, use_se=self.use_se)        # inconv(n_channels, 64)
        self.down1 = down_repvgg(24, 48, deploy=self.deploy, use_se=self.use_se)            # down(64, 128)
        self.down2 = down_repvgg(48, 96, deploy=self.deploy, use_se=self.use_se)           # down(128, 256)
        self.down3 = down_repvgg(96, 192, deploy=self.deploy, use_se=self.use_se)          # down(256, 512)
        self.down4 = down_repvgg(192, 192, deploy=self.deploy, use_se=self.use_se)          # down(512, 512)
        self.up1 = up_repvgg(384, 96, deploy=self.deploy, use_se=self.use_se)              # up(1024, 256)
        self.up2 = up_repvgg(192, 48, deploy=self.deploy, use_se=self.use_se)               # up(512, 128)
        self.up3 = up_repvgg(96, 24, deploy=self.deploy, use_se=self.use_se)               # up(256, 64)
        self.up4 = up_repvgg(48, 24, deploy=self.deploy, use_se=self.use_se)                # up(128, 64)
        self.outc = out_repvgg(24, n_classes, deploy=self.deploy)       # outconv(64, n_classes)

        # self.dsoutc4 = outconv(96, n_classes)                          # outconv(256, n_classes)
        # self.dsoutc3 = outconv(48, n_classes)                           # outconv(128, n_classes)
        # self.dsoutc2 = outconv(24, n_classes)                           # outconv(64, n_classes)
        # self.dsoutc1 = outconv(24, n_classes)                           # outconv(32, n_classes)

        self.sigmoid = nn.Sigmoid()

        if init_weights:
            self.apply(weights_init(init_type='xavier'))

    def forward(self, x):
        x1 = self.inc(x)            # 32            1
        x2 = self.down1(x1)         # 64            1/2
        x3 = self.down2(x2)         # 128           1/4
        x4 = self.down3(x3)         # 256           1/8
        x5 = self.down4(x4)         # 256           1/16
        x44 = self.up1(x5, x4)      # 256           1/8
        x33 = self.up2(x44, x3)     # 128           1/4
        x22 = self.up3(x33, x2)     # 64            1/2
        x11 = self.up4(x22, x1)     # 32            1
        x0 = self.outc(x11)         # n_classes     1
        x0 = self.sigmoid(x0)
        # if self.deep_supervision:
        #     x11 = F.interpolate(
        #         self.dsoutc1(x11), x0.shape[2:], mode='bilinear')
        #     x22 = F.interpolate(
        #         self.dsoutc2(x22), x0.shape[2:], mode='bilinear')
        #     x33 = F.interpolate(
        #         self.dsoutc3(x33), x0.shape[2:], mode='bilinear')
        #     x44 = F.interpolate(
        #         self.dsoutc4(x44), x0.shape[2:], mode='bilinear')
        #     x11, x22, x33, x44 = self.sigmoid(x11), self.sigmoid(x22), self.sigmoid(x33), self.sigmoid(x44)
        #     return x0, x11, x22, x33, x44
        # else:
        #     return x0
        return x0
'''


