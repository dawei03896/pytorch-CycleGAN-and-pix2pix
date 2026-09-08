from sympy import true
import torch
from .base_model import BaseModel
from . import networks
from .laplacian import LapLoss
import numpy as np
import itertools
import torch.nn.functional as F



def convert(param):
    return {
    k.replace("module.", ""): v
        for k, v in param.items()
        if "module." in k
    }


def reconvert(param):
    return {
        "module." + k: v for k, v in param.items()
    } 


class Pix2PixModel(BaseModel):
    """ This class implements the pix2pix model, for learning a mapping from input images to output images given paired data.

    The model training requires '--dataset_mode aligned' dataset.
    By default, it uses a '--netG unet256' U-Net generator,
    a '--netD basic' discriminator (PatchGAN),
    and a '--gan_mode' vanilla GAN loss (the cross-entropy objective used in the orignal GAN paper).

    pix2pix paper: https://arxiv.org/pdf/1611.07004.pdf
    """
    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        """Add new dataset-specific options, and rewrite default values for existing options.

        Parameters:
            parser          -- original option parser
            is_train (bool) -- whether training phase or test phase. You can use this flag to add training-specific or test-specific options.

        Returns:
            the modified parser.

        For pix2pix, we do not use image buffer
        The training objective is: GAN Loss + lambda_L1 * ||G(A)-B||_1
        By default, we use vanilla GAN loss, UNet with batchnorm, and aligned datasets.
        """
        # changing the default values to match the pix2pix paper (https://phillipi.github.io/pix2pix/)
        parser.set_defaults(norm='batch', netG='unet_256', dataset_mode='aligned')
        if is_train:
            parser.set_defaults(pool_size=0, gan_mode='vanilla')
            parser.add_argument('--lambda_GAN', type=float, default=1.0, help='weight for GAN loss')
            parser.add_argument('--lambda_L1', type=float, default=100.0, help='weight for L1 loss')
            parser.add_argument('--lambda_MSE', type=float, default=1.0, help='weight for MSE loss')
            parser.add_argument('--lambda_VGG', type=float, default=0.1, help='weight for VGG loss')
            parser.add_argument('--lambda_TV', type=float, default=0.1, help='weight for TV loss')
            parser.add_argument('--lambda_GRAY', type=float, default=1000, help='weight for VGG loss')
            parser.add_argument('--lambda_LAP', type=float, default=10, help='weight for VGG loss')
            parser.add_argument('--lambda_Color', type=float, default=1, help='weight for VGG loss')
            parser.add_argument('--lambda_Style', type=float, default=500, help='weight for VGG loss')
            parser.add_argument('--lambda_Lpips', type=float, default=10, help='weight for VGG loss')
            parser.add_argument('--lambda_STD', type=float, default=1, help='weight for VGG loss')
            parser.add_argument('--lambda_ChCon', type=float, default=50.0, help='weight for channel consistency loss on ngray')
            parser.add_argument('--lambda_flow_neutral', type=float, default=5.0,
                                help='weight for unchanged-region flow neutral loss')
            parser.add_argument('--flow_neutral_valid_eps', type=float, default=0.05,
                                help='deprecated; unchanged-region flow neutral loss now also covers black/white/saturated regions')
            parser.add_argument('--flow_neutral_unchanged_tau', type=float, default=0.03,
                                help='treat pixels whose all RGB channels are within tau between base_A/base_B as unchanged')
            parser.add_argument('--chcon_mode', type=str, default='pairwise', help='channel consistency mode: std | pairwise | huber')
            parser.add_argument('--chcon_margin', type=float, default=0.01, help='margin for huber mode channel consistency')
            parser.add_argument('--chcon_dark_weight', type=float, default=0.0, help='dark-region weighting exponent (0=disabled)')
            parser.add_argument('--chcon_retouch_thresh', type=float, default=0.1,
                                help='flow deviation from 0.5 above which a pixel counts as a retouch region for channel consistency loss')
            parser.add_argument('--lambda_recon_hard', type=float, default=0.0,
                                help='weight for hard-example weighted reconstruction loss on fake_B (0=disabled; disabled by default as it over-fits sparse acne spots and causes blotchy skin)')
            parser.add_argument('--recon_hard_gamma', type=float, default=1.0,
                                help='focal-style exponent on per-pixel error for hard reconstruction weighting')
            parser.add_argument('--lambda_flow_tv', type=float, default=0.2,
                                help='weight for L2 gradient smoothness on flow (0=disabled); L2 avoids TV-L1 staircasing/blotchiness')
            parser.add_argument('--adapt_change_tau', type=float, default=0.06,
                                help='|base_A-base_B| (max over RGB, [0,1] domain) above which a pixel is treated as a hard/large-change repair region; drives adaptive ChCon/TV/FlowNeutral weighting')
            parser.add_argument('--adapt_change_k', type=float, default=0.03,
                                help='softness (sigmoid temperature) of the |A-B| change gate; smaller=sharper transition between flat and high-change regions')
            parser.add_argument('--chcon_chroma_tau', type=float, default=0.12,
                                help='real_A chroma (max-min over RGB, [0,1] domain) below which ChCon is fully active; above it ChCon is relaxed so saturated (e.g. dark brown) skin is not desaturated by forcing equal channels')
            parser.add_argument('--chcon_chroma_k', type=float, default=0.05,
                                help='softness (sigmoid temperature) of the low-chroma gate for ChCon')
            parser.add_argument('--lambda_flow_gt', type=float, default=10.0,
                                help='weight for flow-space GT supervision: analytically back-solve the GT-consistent flow from the warp formula and supervise the predicted flow directly. Un-attenuates the per-channel gradient that output MSE damps via the warp lever 2*base*(1-base); coexists with MSE (0=disabled)')
            parser.add_argument('--flow_gt_lever_floor', type=float, default=0.05,
                                help='lower bound on the warp lever 2*base*(1-base) used as the per-pixel weight for flow-space GT loss; lifts low-value channels (strong gradient) while still down-weighting near-saturated pixels where flow_gt is unreliable')
            parser.add_argument('--flow_gt_clamp_lo', type=float, default=-1.0,
                                help='lower clamp on the analytic flow_gt target to reject blow-ups from the ill-conditioned division near saturation')
            parser.add_argument('--flow_gt_clamp_hi', type=float, default=2.0,
                                help='upper clamp on the analytic flow_gt target; 2.0 keeps genuine strong-retouch targets (measured up to ~1.6) while clipping divide-by-near-zero garbage')
            parser.add_argument('--flow_gt_huber_beta', type=float, default=0.1,
                                help='Huber transition point for flow-space GT loss; errors below beta use squared (smooth) form, above use L1 (robust to outlier targets)')
            parser.add_argument('--flow_gt_topk_ratio', type=float, default=0.01,
                                help='fraction of worst (lever-weighted) flow-GT error pixels to additionally penalize as hard examples; targets sparse abnormal-flow overshoot that the global mean dilutes')
            parser.add_argument('--flow_gt_topk_weight', type=float, default=2.0,
                                help='weight of the top-k hard-example term added to the flow-GT loss (0=disabled, falls back to plain weighted-mean)')

        return parser

    def __init__(self, opt):
        """Initialize the pix2pix class.

        Parameters:
            opt (Option class)-- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseModel.__init__(self, opt)
        self.loss_names = ['G_GAN', 'G_MSE', 'G_VGG', 'D_real', 'D_fake', 'G_Style', 'G_FlowNeutral', 'G_ChCon', 'G_FlowTV', 'G_FlowGT']    # , 'G_GRAY' 'G_ReconHard', 
        self.visual_names = ['real_A', 'fake_B', 'real_B', 'fake_B_Flow', 'hard_w', 'flow_GT', 'flow_gt_topk_mask']
        if self.isTrain:
            self.model_names = ['G', 'D']
        else:
            self.model_names = ['G']
        print('input_nc: {}'.format(opt.input_nc))
        self.netG = networks.define_G(opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.norm,
                                      not opt.no_dropout, opt.init_type, opt.init_gain)
        # netG_load = torch.load('/mnt/data/liudawei/project/pytorch-CycleGAN-and-pix2pix/checkpoints/retouchs_pix2pix_acne_freckle_mobileone_20260602/40_net_G.pth', map_location='cpu')      # /home/zhangdawei/project/pytorch-CycleGAN-and-pix2pix/checkpoints/retouchs_pix2pix_acne_freckle_repvgg_server_2026_v2/24_net_G.pth
        # self.netG.load_state_dict(netG_load, strict=True)

        if self.isTrain:
            self.netD = networks.define_D(opt.input_nc + opt.output_nc, opt.ndf, opt.netD,
                                          opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain)
            # netD_load = torch.load('/mnt/data/liudawei/project/pytorch-CycleGAN-and-pix2pix/checkpoints/retouchs_pix2pix_acne_freckle_mobileone_20260602/40_net_D.pth', map_location='cpu')      # /home/zhangdawei/project/pytorch-CycleGAN-and-pix2pix/checkpoints/retouchs_pix2pix_acne_freckle_repvgg_server_2026_v2/24_net_D.pth
            # self.netD.load_state_dict(netD_load, strict=True)

        if self.isTrain:
            self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device)
            self.criterionL1 = torch.nn.L1Loss()
            self.criterionMSE = torch.nn.MSELoss()
            self.criterionVGG = networks.VGGLoss()
            self.criterionColor = networks.ColorLoss()
            # self.criterionGRAY = networks.GRAYLoss('/mnt/liudawei/project/NeutralGreyRetouching/ckpt/wrinkle_retouching/server/torch/repvgg_istock_ffhq_full_server30_ep179_net_G_convert.pth', gray_model_input=(480, 384), device=self.device)
            self.criterionChCon = networks.ChannelConsistencyLoss(
                mode=opt.chcon_mode, margin=opt.chcon_margin, dark_weight=opt.chcon_dark_weight)
            self.optimizer_G = torch.optim.Adam(self.netG.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizer_D = torch.optim.Adam(self.netD.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)

        self.opt = opt

        power_base = 1.5
        weight_sum = np.power(power_base, 4) + np.power(power_base, 3) + np.power(power_base, 2) + np.power(power_base, 1)
        self.weight_11 = np.power(power_base, 4) / float(weight_sum)
        self.weight_22 = np.power(power_base, 3) / float(weight_sum)
        self.weight_33 = np.power(power_base, 2) / float(weight_sum)
        self.weight_44 = np.power(power_base, 1) / float(weight_sum)


    def set_input(self, input):
        """Unpack input data from the dataloader and perform necessary pre-processing steps.

        Parameters:
            input (dict): include the data itself and its metadata information.

        The option 'direction' can be used to swap images in domain A and domain B.
        """
        AtoB = self.opt.direction == 'AtoB'
        self.real_A = input['A' if AtoB else 'B'].to(self.device)
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        self.base_A = input['A_b' if AtoB else 'B_b'].to(self.device)
        self.base_B = input['B_b' if AtoB else 'A_b'].to(self.device)
        if 'M' in input:
            self.real_M = input['M'].to(self.device)
            self.real_M = self.real_M[:, 0:1, :, :]
        self.image_paths = input['A_paths' if AtoB else 'B_paths']

    def forward(self):
        """Run forward pass; called by both functions <optimize_parameters> and <test>."""
        # self.fake_B = self.netG(self.real_A)  # G(A)
        # self.fake_B_Flow = self.netG(self.real_A)  # G(A)
        # self.fake_B = (1 - 2 * self.fake_B_Flow) * self.base_A * self.base_A + 2 * self.fake_B_Flow * self.base_A
        # self.fake_B = self.fake_B.clamp(0.0, 1.0)
        # self.fake_B = (self.fake_B - 0.5) * 2
        # self.real_M_S = self.real_M[:, 0:1, :, :]
        # self.real_A_C = torch.cat([self.real_A, self.real_M_S], 1)
        # self.fake_B, self.fake_B_Flow, self.fake_B_Flow_11, self.fake_B_Flow_22, self.fake_B_Flow_33, self.fake_B_Flow_44 = self.netG(self.real_A_C, self.base_A)  # G(A)
        # self.fake_B, self.fake_B_Flow = self.netG(self.real_A, self.base_A)  # G(A)

        self.netG_out = self.netG(self.real_A, self.base_A)  # G(A)
        # self.netG_out = self.netG(self.real_A_C, self.base_A)  # G(A)
        # print('len(self.netG_out): {}'.format(len(self.netG_out)))
        if len(self.netG_out) == 2:
            self.fake_B, self.fake_B_Flow = self.netG_out
            self.deep_supervision = False
        else:
            self.fake_B, self.fake_B_Flow, self.fake_B_11, self.fake_B_22, self.fake_B_33, self.fake_B_44 = self.netG_out
            self.deep_supervision = True
        # self.fake_B_Flow = (self.fake_B_Flow - 0.5) * 2

    def backward_D(self):
        """Calculate GAN loss for the discriminator"""
        # Fake; stop backprop to the generator by detaching fake_B
        fake_AB = torch.cat((self.real_A, self.fake_B), 1)  # we use conditional GANs; we need to feed both input and output to the discriminator

        pred_fake = self.netD(fake_AB.detach())
        self.loss_D_fake = self.criterionGAN(pred_fake, False)
        # self.loss_D_fake = (self.criterionGAN(pred_fake[0][0], False) + self.criterionGAN(pred_fake[1][0], False) + self.criterionGAN(pred_fake[2][0], False)) #/ 3.0

        # Real
        real_AB = torch.cat((self.real_A, self.real_B), 1)
        pred_real = self.netD(real_AB)
        self.loss_D_real = self.criterionGAN(pred_real, True)
        # self.loss_D_real = (self.criterionGAN(pred_real[0][0], True) + self.criterionGAN(pred_real[1][0], True) + self.criterionGAN(pred_real[2][0], True)) #/ 3.0
        # combine loss and calculate gradients
        self.loss_D = (self.loss_D_fake + self.loss_D_real) * 0.5
        # if self.use_ddp:
        #     self.accelerator.backward(self.loss_D)
        # else:
        self.loss_D.backward()

    def backward_G(self):
        """Calculate GAN and L1 loss for the generator"""
        # First, G(A) should fake the discriminator
        fake_AB = torch.cat((self.real_A, self.fake_B), 1)
        pred_fake = self.netD(fake_AB)
        self.loss_G_GAN = self.criterionGAN(pred_fake, True) * self.opt.lambda_GAN
        # self.loss_G_GAN = (self.criterionGAN(pred_fake[0][0], True) + self.criterionGAN(pred_fake[1][0], True) + self.criterionGAN(pred_fake[2][0], True)) * self.opt.lambda_GAN
        if self.deep_supervision:
            fake_AB_11 = torch.cat((self.real_A, self.fake_B_11), 1)
            pred_fake_11 = self.netD(fake_AB_11)
            self.loss_G_GAN_11 = self.criterionGAN(pred_fake_11, True) * self.opt.lambda_GAN
            fake_AB_22 = torch.cat((self.real_A, self.fake_B_22), 1)
            pred_fake_22 = self.netD(fake_AB_22)
            self.loss_G_GAN_22 = self.criterionGAN(pred_fake_22, True) * self.opt.lambda_GAN
            fake_AB_33 = torch.cat((self.real_A, self.fake_B_33), 1)
            pred_fake_33 = self.netD(fake_AB_33)
            self.loss_G_GAN_33 = self.criterionGAN(pred_fake_33, True) * self.opt.lambda_GAN
            fake_AB_44 = torch.cat((self.real_A, self.fake_B_44), 1)
            pred_fake_44 = self.netD(fake_AB_44)
            self.loss_G_GAN_44 = self.criterionGAN(pred_fake_44, True) * self.opt.lambda_GAN
            self.loss_G_GAN = self.loss_G_GAN + self.loss_G_GAN_11 * self.weight_11 + self.loss_G_GAN_22 * self.weight_22 + self.loss_G_GAN_33 * self.weight_33 + self.loss_G_GAN_44 * self.weight_44
        # Second, G(A) = B
        # self.loss_G_L1 = self.criterionL1(self.fake_B, self.real_B) * self.opt.lambda_L1
        # mse loss
        self.loss_G_MSE = self.criterionMSE(self.fake_B, self.real_B) * self.opt.lambda_MSE
        if self.deep_supervision:
            self.loss_G_MSE_11 = self.criterionMSE(self.fake_B_11, self.real_B) * self.opt.lambda_MSE
            self.loss_G_MSE_22 = self.criterionMSE(self.fake_B_22, self.real_B) * self.opt.lambda_MSE
            self.loss_G_MSE_33 = self.criterionMSE(self.fake_B_33, self.real_B) * self.opt.lambda_MSE
            self.loss_G_MSE_44 = self.criterionMSE(self.fake_B_44, self.real_B) * self.opt.lambda_MSE
            self.loss_G_MSE = self.loss_G_MSE + self.loss_G_MSE_11 * self.weight_11 + self.loss_G_MSE_22 * self.weight_22 + self.loss_G_MSE_33 * self.weight_33 + self.loss_G_MSE_44 * self.weight_44
        # vgg loss
        self.loss_G_VGG, self.loss_G_Style = self.criterionVGG(self.fake_B, self.real_B) 
        self.loss_G_VGG = self.loss_G_VGG * self.opt.lambda_VGG
        # self.loss_G_Style = self.criterionVGG(self.fake_B, self.real_B) 
        self.loss_G_Style = self.loss_G_Style * self.opt.lambda_Style
        if self.deep_supervision:
            self.loss_G_VGG_11 = self.criterionVGG(self.fake_B_11, self.real_B) * self.opt.lambda_VGG
            self.loss_G_VGG_22 = self.criterionVGG(self.fake_B_22, self.real_B) * self.opt.lambda_VGG
            self.loss_G_VGG_33 = self.criterionVGG(self.fake_B_33, self.real_B) * self.opt.lambda_VGG
            self.loss_G_VGG_44 = self.criterionVGG(self.fake_B_44, self.real_B) * self.opt.lambda_VGG
            self.loss_G_VGG = self.loss_G_VGG + self.loss_G_VGG_11 * self.weight_11 + self.loss_G_VGG_22 * self.weight_22 + self.loss_G_VGG_33 * self.weight_33 + self.loss_G_VGG_44 * self.weight_44
        # edge loss
        # self.loss_G_Edge, self.X_Edge, self.Y_Edge = self.criterionEdge(self.fake_B, self.real_B)
        # tv loss
        # self.loss_G_TV = self.criterionTV(self.fake_B) * self.opt.lambda_TV
        # if self.deep_supervision:
        #     self.loss_G_TV_11 = self.criterionTV(self.fake_B_11) * self.opt.lambda_TV
        #     self.loss_G_TV_22 = self.criterionTV(self.fake_B_22) * self.opt.lambda_TV
        #     self.loss_G_TV_33 = self.criterionTV(self.fake_B_33) * self.opt.lambda_TV
        #     self.loss_G_TV_44 = self.criterionTV(self.fake_B_44) * self.opt.lambda_TV
        #     self.loss_G_TV = self.loss_G_TV + self.loss_G_TV_11 * self.weight_11 + self.loss_G_TV_22 * self.weight_22 + self.loss_G_TV_33 * self.weight_33 + self.loss_G_TV_44 * self.weight_44
        # gray loss
        # self.loss_G_GRAY = self.criterionGRAY(self.real_A, self.fake_B_Flow)    # , self.tea_B_Flow
        # self.loss_G_GRAY = self.loss_G_GRAY * self.opt.lambda_GRAY
        # self.loss_G_GRAY = self.criterionGRAY(self.base_B, self.base_A, self.fake_B_Flow) * self.opt.lambda_GRAY
        # if self.deep_supervision:

        
        # self.loss_G_LPIPS = self.criterionLPIPS(self.fake_B, self.real_B) * self.opt.lambda_Lpips
        # self.loss_G_LAP = self.criterionLAP(self.fake_B, self.real_B) * self.opt.lambda_LAP
        # self.loss_G_Color = self.criterionColor(self.fake_B, self.real_B) * self.opt.lambda_Color

        # self.loss_G_STD = torch.mean(torch.std(self.fake_B_Flow, dim=1, keepdim=True)) * self.opt.lambda_STD

        # ---- 自适应区域门控：由 |base_A - base_B| 改动幅度驱动 ----
        # 测算表明「红斑/过冲」并非颜色问题，而是 A、B 差异大的区域必然需要
        # 极端、通道分化、甚至 >1 的 flow（warp 杠杆 2*base*(1-base) 在饱和处趋零）。
        # 因此用改动幅度图做软门控：
        #   hard_w → 1：大改动区（真要祛斑）。放松 ChCon 允许通道分化；用 FlowTV 防稀疏过冲。
        #   soft_w → 1：平坦/未改动区。强 ChCon + FlowNeutral，严禁无谓偏色、保持中性 0.5。
        change = torch.abs(self.base_B - self.base_A).amax(dim=1, keepdim=True).detach()  # [N,1,H,W] in [0,1]
        hard_w = torch.sigmoid((change - self.opt.adapt_change_tau) / self.opt.adapt_change_k)
        soft_w = 1.0 - hard_w
        # 可视化门控图：[0,1] -> [-1,1]，tensor2im 会平铺成 3 通道。大改动/斑点区→白，平坦区→黑。
        self.hard_w = (hard_w * 2.0 - 1.0).detach()

        # channel consistency loss：仅在「平坦/小改动区」(soft_w) 且「低彩度区」(chroma_w) 加权。
        # - soft_w：大改动区放松，让模型自由用通道分化的 flow 去真实祛斑。
        # - chroma_w：高饱和皮肤（如深棕肤色）放松，避免强制三通道相等把肤色洗灰/发粉；
        #   只在本就接近中性灰的区域压通道一致（ChCon 的本意：防中性灰输出的色偏）。
        # real_A 在 [-1,1] 域，先转 [0,1] 再算彩度 max-min。
        real_A01 = (self.real_A + 1.0) / 2.0
        chroma = (real_A01.amax(dim=1, keepdim=True) - real_A01.amin(dim=1, keepdim=True)).detach()  # [N,1,H,W]
        chroma_w = torch.sigmoid((self.opt.chcon_chroma_tau - chroma) / self.opt.chcon_chroma_k)
        chcon_w = soft_w * chroma_w
        chcon_map = self.criterionChCon(self.fake_B_Flow, self.real_A, reduce=False)  # [N,1,H,W]
        self.loss_G_ChCon = (
            torch.sum(chcon_map * chcon_w) / (torch.sum(chcon_w) + 1e-6)
        ) * self.opt.lambda_ChCon

        # 方案 1：难样本加权重建 loss（默认关闭，lambda=0）。保留接口。
        recon_err = torch.abs(self.fake_B - self.real_B)
        recon_w = (recon_err.detach() ** self.opt.recon_hard_gamma)
        self.loss_G_ReconHard = (recon_err * recon_w).mean() * self.opt.lambda_recon_hard

        # 方案 3：flow 空间平滑（L2 梯度版），按 hard_w 集中在「大改动区」。
        # 这是大改动区放松 ChCon 后的防过冲机制：强制祛斑 flow 平滑过渡，
        # 抹掉稀疏的青绿过冲点，又不在平坦区做多余约束。
        # 须在 fake_B_Flow 仍为 [0,1] 域时计算。
        flow_dx = self.fake_B_Flow[:, :, :, 1:] - self.fake_B_Flow[:, :, :, :-1]
        flow_dy = self.fake_B_Flow[:, :, 1:, :] - self.fake_B_Flow[:, :, :-1, :]
        wx = hard_w[:, :, :, 1:]
        wy = hard_w[:, :, 1:, :]
        self.loss_G_FlowTV = (
            torch.sum((flow_dx ** 2) * wx) / (torch.sum(wx) * 3.0 + 1e-6)
            + torch.sum((flow_dy ** 2) * wy) / (torch.sum(wy) * 3.0 + 1e-6)
        ) * self.opt.lambda_flow_tv

        # unchanged-region flow neutral loss：在「平坦/未改动区」(soft_w) 把 flow 拉回 0.5，
        # 含黑边/纯白/纯色等饱和平坦区。软门控版，与上面同一张改动幅度图保持一致。
        sw3 = soft_w.expand_as(self.fake_B_Flow)
        self.loss_G_FlowNeutral = (
            torch.sum(torch.abs(self.fake_B_Flow - 0.5) * sw3) / (torch.sum(sw3) + 1e-6)
        ) * self.opt.lambda_flow_neutral

        # flow 空间 GT 监督 (G_FlowGT)：由 warp 公式 out = base^2 + 2*flow*base*(1-base)
        # 反解出"与 GT 一致的 flow 目标" flow_gt = (base_B - base_A^2) / (2*base_A*(1-base_A))，
        # 直接监督预测 flow。输出 MSE 等价于"被杠杆 w=2*base*(1-base) 加权的 flow 误差"，
        # 会在低值通道(w 小)衰减梯度——正是色度过冲高发处；本 loss 去掉该衰减、补强低通道。
        # 与输出 MSE 并存：两者在 flow_gt 良定义处一致。须在 fake_B_Flow 仍为 [0,1] 域时计算。
        lever = 2.0 * self.base_A * (1.0 - self.base_A)  # [N,3,H,W]
        # 分子也加 0.5*eps：保证 base_A==base_B(未改动)时 flow_gt 恒为 0.5（对所有亮度，
        # 含纯黑/纯白等饱和区）。否则饱和未改动区 flow_gt 会塌向 0，与 FlowNeutral 相互抵消。
        fgt_eps = 1e-3
        flow_gt = (self.base_B - self.base_A ** 2 + 0.5 * fgt_eps) / (lever + fgt_eps)
        # clamp 防止"分母趋零(近饱和)/对齐噪声"把目标放大成极端值
        flow_gt = flow_gt.clamp(self.opt.flow_gt_clamp_lo, self.opt.flow_gt_clamp_hi).detach()
        # 可视化：与 fake_B_Flow 用同一约定 (x-0.5)*2，经 tensor2im 后 = flow*255，逐像素可比
        self.flow_GT = (flow_gt - 0.5) * 2.0
        # 权重用有下限的杠杆：抬起低值通道(强梯度)，同时近饱和区(lever≈0、flow_gt 不可靠)自动降权
        fgt_w = lever.clamp(min=self.opt.flow_gt_lever_floor).detach()
        # Huber：小误差用平方(平滑)，大误差用 L1(抗离群目标)
        fgt_diff = self.fake_B_Flow - flow_gt
        fgt_beta = self.opt.flow_gt_huber_beta
        fgt_absd = fgt_diff.abs()
        fgt_huber = torch.where(
            fgt_absd < fgt_beta,
            0.5 * fgt_diff * fgt_diff / fgt_beta,
            fgt_absd - 0.5 * fgt_beta,
        )
        fgt_per_pixel = fgt_huber * fgt_w
        loss_fgt_mean = torch.sum(fgt_per_pixel) / (torch.sum(fgt_w) + 1e-6)
        # top-k 难例项：只在「杠杆加权误差」最大的 p% 像素上再平均，专治稀疏异常 flow 过冲。
        # 全图均值会把这些稀疏点稀释；杠杆权重已压掉近饱和不可靠目标，故 top-k 选出的几乎都是
        # 「可靠目标 + 真实大误差」的真过冲点。topk_weight=0 时一键关闭，退回纯加权均值。
        if self.opt.flow_gt_topk_weight > 0 and self.opt.flow_gt_topk_ratio > 0:
            fgt_flat = fgt_per_pixel.flatten()
            k = max(1, int(fgt_flat.numel() * self.opt.flow_gt_topk_ratio))
            topk_vals, _ = torch.topk(fgt_flat, k)
            loss_fgt_topk = topk_vals.mean()
            # 可视化 mask：加权误差 >= 第 k 大值的像素(任一通道命中)标白，其余黑，[0,1]->[-1,1]
            fgt_thresh = topk_vals.min().detach()
            topk_mask = (fgt_per_pixel.detach() >= fgt_thresh).float().amax(dim=1, keepdim=True)
            self.flow_gt_topk_mask = topk_mask * 2.0 - 1.0
        else:
            loss_fgt_topk = fgt_per_pixel.new_zeros(())
            self.flow_gt_topk_mask = torch.full_like(self.base_A[:, :1], -1.0)
        self.loss_G_FlowGT = (
            loss_fgt_mean + self.opt.flow_gt_topk_weight * loss_fgt_topk
        ) * self.opt.lambda_flow_gt

        self.fake_B_Flow = (self.fake_B_Flow - 0.5) * 2
        # self.fake_B_Flow_11 = (self.fake_B_Flow_11 - 0.5) * 2
        # self.fake_B_Flow_22 = (self.fake_B_Flow_22 - 0.5) * 2
        # self.fake_B_Flow_33 = (self.fake_B_Flow_33 - 0.5) * 2
        # self.fake_B_Flow_44 = (self.fake_B_Flow_44 - 0.5) * 2
        # self.tea_B_Flow = (self.tea_B_Flow - 0.5) * 2
        # combine loss and calculate gradients
        # self.loss_G = self.loss_G_GAN + self.loss_G_L1
        self.loss_G = self.loss_G_GAN + self.loss_G_MSE + self.loss_G_VGG + self.loss_G_Style + self.loss_G_FlowNeutral + self.loss_G_ChCon + self.loss_G_FlowTV + self.loss_G_FlowGT    # + self.loss_G_STD  self.loss_G_VGG  + self.loss_G_TV    #
        # if self.use_ddp:
        #     self.accelerator.backward(self.loss_G)
        # else:
        self.loss_G.backward()

    def optimize_parameters(self, iter):
        self.forward()                   # compute fake images: G(A)
        if iter % 2 == 0:
            # update D
            self.set_requires_grad(self.netD, True)  # enable backprop for D
            self.optimizer_D.zero_grad()     # set D's gradients to zero
            self.backward_D()                # calculate gradients for D
            self.optimizer_D.step()          # update D's weights
        # update G
        self.set_requires_grad(self.netD, False)  # D requires no gradients when optimizing G
        self.optimizer_G.zero_grad()        # set G's gradients to zero
        self.backward_G()                   # calculate graidents for G
        self.optimizer_G.step()             # update G's weights
