# Copyright (c) Alibaba, Inc. and its affiliates.
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from .weights_init import weights_init
from .repvgg import *
# from .convnext import *
from .mobileone import mobileone, MobileOneBlock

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

    def __init__(self, in_ch, out_ch):
        super(outconv, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        x = self.conv(x)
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

    def __init__(self, in_ch, out_ch, deploy=False, use_se=False):
        super(in_repvgg, self).__init__()
        # self.conv = double_conv(in_ch, out_ch)
        self.conv = RepVGGBlock(in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)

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

    def __init__(self, in_ch, out_ch, merge_mode='concat', bilinear=True, deploy=False, use_se=False):
        super(up_repvgg, self).__init__()
        self.merge_mode = merge_mode

        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)

        # self.conv = double_conv(in_ch, out_ch)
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
        
        x = self.conv(x)
        return x


class up_repvgg_mobileone(nn.Module):

    def __init__(self, in_ch, out_ch, inference_mode=False, num_conv_branches=4, merge_mode='concat', bilinear=True, deploy=False, use_se=False, final=False, n_classes=1):
        super(up_repvgg_mobileone, self).__init__()
        self.merge_mode = merge_mode
        self.inference_mode = inference_mode
        self.num_conv_branches = num_conv_branches

        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)

        # self.conv = double_conv(in_ch, out_ch)
        self.conv0 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0), 
            nn.BatchNorm2d(out_ch, affine=True),
            nn.ReLU(inplace=True)
        )
        self.conv1 = RepVGGBlock(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1, deploy=deploy, use_se=use_se)
        self.conv2 = MobileOneBlock(in_channels=out_ch,
                                    out_channels=out_ch,
                                    kernel_size=3,
                                    stride=1,
                                    padding=1,
                                    groups=out_ch,
                                    inference_mode=self.inference_mode,
                                    use_se=use_se,
                                    num_conv_branches=self.num_conv_branches)
        if final:
            self.conv3 = MobileOneBlock(in_channels=out_ch,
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
            self.conv3 = MobileOneBlock(in_channels=out_ch,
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


# class UNet_RepVGG(nn.Module):

#     def __init__(self,
#                  n_channels,
#                  n_classes,
#                  deep_supervision=False,
#                  deploy=False,
#                  use_se=False,
#                  init_weights=True):
#         super(UNet_RepVGG, self).__init__()
#         self.deep_supervision = deep_supervision
#         self.deploy = deploy
#         self.use_se = use_se
        
#         self.inc = in_repvgg(n_channels, 24, deploy=self.deploy, use_se=self.use_se)        # inconv(n_channels, 64)
#         self.down1 = down_repvgg(24, 48, deploy=self.deploy, use_se=self.use_se)            # down(64, 128)
#         self.down2 = down_repvgg(48, 96, deploy=self.deploy, use_se=self.use_se)           # down(128, 256)
#         self.down3 = down_repvgg(96, 192, deploy=self.deploy, use_se=self.use_se)          # down(256, 512)
#         self.down4 = down_repvgg(192, 192, deploy=self.deploy, use_se=self.use_se)          # down(512, 512)
#         self.up1 = up_repvgg(384, 96, deploy=self.deploy, use_se=self.use_se)              # up(1024, 256)
#         self.up2 = up_repvgg(192, 48, deploy=self.deploy, use_se=self.use_se)               # up(512, 128)
#         self.up3 = up_repvgg(96, 24, deploy=self.deploy, use_se=self.use_se)               # up(256, 64)
#         self.up4 = up_repvgg(48, 24, deploy=self.deploy, use_se=self.use_se)                # up(128, 64)
#         self.outc = out_repvgg(24, n_classes, deploy=self.deploy)       # outconv(64, n_classes)

#         self.dsoutc4 = outconv(96, n_classes)                          # outconv(256, n_classes)
#         self.dsoutc3 = outconv(48, n_classes)                           # outconv(128, n_classes)
#         self.dsoutc2 = outconv(24, n_classes)                           # outconv(64, n_classes)
#         self.dsoutc1 = outconv(24, n_classes)                           # outconv(32, n_classes)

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

        self.dsoutc4 = outconv(128, n_classes)                          # outconv(256, n_classes)
        self.dsoutc3 = outconv(64, n_classes)                           # outconv(128, n_classes)
        self.dsoutc2 = outconv(32, n_classes)                           # outconv(64, n_classes)
        self.dsoutc1 = outconv(32, n_classes)                           # outconv(32, n_classes)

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
        self.up1 = up_repvgg_mobileone(512, 128, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)                       # 384, 96 # 384, 128
        self.up2 = up_repvgg_mobileone(256, 64, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)                        # 192, 48 # 192, 64
        self.up3 = up_repvgg_mobileone(128, 32, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)                         # 96, 24  # 96, 32
        self.up4 = up_repvgg_mobileone(64, 32, inference_mode=self.inference_mode, merge_mode='concat', deploy=self.deploy)                         # 48, 24  # 56, 16   , final=False, n_classes=n_classes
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
        

class IFNet_RepVGG(nn.Module):
    def __init__(self, input_nc, deep_supervision=False):
        super(IFNet_RepVGG, self).__init__()
        self.block_stu = UNet_RepVGG(input_nc, 3, deep_supervision=deep_supervision)

    def warp(self, tenInput, tenFlow):
        tenOut = (1 - 2 * tenFlow) * tenInput * tenInput + 2 * tenFlow * tenInput
        # tenOut = tenOut.clamp(0.0, 1.0)
        tenOut = (tenOut - 0.5) * 2
        return tenOut
    
    def forward(self, real_A, base_A):
        flow_stu, flow_stu_11, flow_stu_22, flow_stu_33, flow_stu_44 = self.block_stu(real_A)
        merged_stu = self.warp(base_A.detach(), flow_stu)
        return merged_stu, flow_stu, flow_stu_11, flow_stu_22, flow_stu_33, flow_stu_44
    

class IFNet_RepVGG_Retouch(nn.Module):
    def __init__(self, input_nc, deep_supervision=False):
        super(IFNet_RepVGG_Retouch, self).__init__()
        self.deep_supervision = deep_supervision
        # self.block_stu = UNet_RepVGG_Retouch(input_nc, 3, deep_supervision=deep_supervision)
        self.block_stu = UNet_RepVGG_Retouch_Server(input_nc, 3, deep_supervision=deep_supervision)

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


