"""Pix2Pix model for the mobile *video* skin-retouch generator.

Differences vs. ``pix2pix_model.py`` (the image model, left untouched):

* Generator is :class:`unet_deploy.IFNet_Mobile_SkinRetouch_MobilenetV4`
  (MobileNetV4 encoder with stem stride=1 + light UIB decoder).  Flow / output
  resolution matches the **input** resolution; the dataset
  (``data/eyebags_dataset_video.py``) provides ``B`` / ``A_b`` / ``B_b`` / ``M``
  at the same size, so all flow-space losses line up spatially with the
  predicted flow.

* The generator is built directly (not through ``networks.define_G``) so the
  MobileNetV4 encoder's ImageNet weights and the zero-initialized output head
  are **not** clobbered by the framework's generic weight re-init.

* Adds a **temporal-consistency loss**: the dataset returns a second, slightly
  moved + independently degraded frame ``A2`` plus the affine ``temporal_theta``
  mapping frame2 -> frame1.  We warp the frame-1 output into frame-2 space and
  push it towards the frame-2 output, which teaches the image-trained model to
  stay stable across consecutive video frames.  Both frames go through the
  generator in a single batched forward so this stays DDP-safe.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import numpy as np

from .base_model import BaseModel
from . import networks
from .unet_deploy import IFNet_Mobile_SkinRetouch_MobilenetV4, IFNet_Mobile_SkinRetouch_RepGhostNet


class Pix2PixVideoModel(BaseModel):
    """Paired image-to-image model specialized for temporally-stable video retouch."""

    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        parser.set_defaults(norm='syncbatch', netG='unet_deploy', dataset_mode='aligned_video')
        if is_train:
            parser.set_defaults(pool_size=0, gan_mode='lsgan')
            # ---- generator (RepGhostNet) ----
            parser.add_argument('--variant', type=str, default='repghostnet_2_0x',
                                help='RepGhostNet encoder variant (for example: repghostnet_0_5x or repghostnet_1_3x)')
            parser.add_argument('--pretrained', action='store_true',
                                help='initialize from --pretrained_path (full UNet/IFNet generator or RepGhost encoder)')
            parser.add_argument('--pretrained_path', type=str, default='',
                                help='local checkpoint path; supports full UNet/IFNet generator weights or RepGhost encoder-only weights')
            # ---- standard reconstruction / GAN weights ----
            parser.add_argument('--lambda_GAN', type=float, default=1.0, help='weight for GAN loss')
            parser.add_argument('--lambda_L1', type=float, default=100.0, help='weight for L1 loss')
            parser.add_argument('--lambda_MSE', type=float, default=100.0, help='weight for MSE loss')
            parser.add_argument('--lambda_VGG', type=float, default=1.0, help='weight for VGG loss')
            parser.add_argument('--vgg_frames', type=int, default=0,
                                help='how many frames per pseudo-video sample are scored by the VGG '
                                     'and Style losses. 0 (the default) = all --video_num_frames of '
                                     'them. VGG19 activations scale with batch_size*frames and are the '
                                     'dominant GPU cost: measured peak at 320x256 is 8.03 GB for 32 '
                                     'images, 23.97 GB for 96 and OOM for 192. Set this to 1-2 only if '
                                     'that product no longer fits: perceptual realism is a per-frame '
                                     'property and the frames differ only by a small affine warp, so '
                                     'scoring one frame is a cheap approximation, at the cost of the '
                                     'implicit inter-frame consistency the other frames would provide')
            parser.add_argument('--lambda_TV', type=float, default=0.1, help='weight for TV loss')
            parser.add_argument('--lambda_GRAY', type=float, default=50.0, help='weight for gray loss')
            parser.add_argument('--lambda_Style', type=float, default=500, help='weight for style loss')
            parser.add_argument('--lambda_ChCon', type=float, default=10.0, help='weight for channel consistency loss')
            # ---- temporal consistency ----
            parser.add_argument('--lambda_temporal', type=float, default=10.0,
                                help='weight for temporal-consistency loss between the two pseudo frames (0=disabled)')
            parser.add_argument('--lambda_deterministic_flow', type=float, default=5.0,
                                help='weight for known-flow temporal consistency on pseudo-video outputs (0=disabled)')
            parser.add_argument('--temporal_target', type=str, default='flow', choices=['flow', 'image'],
                                help="space for the temporal-consistency loss: 'flow' (exposure-invariant retouch field, "
                                     "correct when frame2 has AE/AWB drift) or 'image' (raw output). Default flow.")
            parser.add_argument('--temporal_detach', action='store_true',
                                help='detach the warped frame-1 target so only frame-2 is pulled towards it')
            parser.add_argument('--temporal_charbonnier_eps', type=float, default=1e-3,
                                help='epsilon for robust Charbonnier temporal loss')
            # ---- flow neutral (unchanged region) ----
            parser.add_argument('--lambda_flow_neutral', type=float, default=1.5,
                                help='weight for unchanged-region flow neutral loss')
            parser.add_argument('--flow_neutral_valid_eps', type=float, default=0.05,
                                help='deprecated; kept for CLI compatibility')
            # FlowNeutral needs its own, much sharper gate than the adapt_change_* pair
            # that hard_w/soft_w use for FlowTV and ChCon. With tau=0.025 / k=0.03 the
            # transition is so wide that 84.4% of the pixels the GT actually retouched
            # still carry soft_w > 0.3, so this loss was fighting the reconstruction
            # exactly on the mid-strength edits acne removal is made of (change
            # 0.02-0.08 -> soft_w 0.26-0.46). These values instead give soft_w 0.99 at
            # change=0 and 0.05 by change=0.03: stronger protection where nothing
            # should move, and out of the way once a real edit is underway.
            parser.add_argument('--flow_neutral_unchanged_tau', type=float, default=0.0185,
                                help='|base_A-base_B| midpoint of the FlowNeutral gate')
            parser.add_argument('--flow_neutral_k', type=float, default=0.0039,
                                help='softness of the FlowNeutral gate; much smaller than '
                                     '--adapt_change_k so the transition is sharp')
            # ---- channel consistency gating ----
            parser.add_argument('--chcon_mode', type=str, default='huber', help='std | pairwise | huber')
            parser.add_argument('--chcon_margin', type=float, default=0.02, help='margin for huber mode')
            parser.add_argument('--chcon_dark_weight', type=float, default=0.0, help='dark-region weighting exponent (0=off)')
            parser.add_argument('--chcon_retouch_thresh', type=float, default=0.1,
                                help='flow deviation from 0.5 above which a pixel counts as retouch')
            # ---- adaptive change gate ----
            parser.add_argument('--adapt_change_tau', type=float, default=0.025,
                                help='|base_A-base_B| above which a pixel is a hard/large-change region')
            parser.add_argument('--adapt_change_k', type=float, default=0.03,
                                help='softness of the |A-B| change gate')
            parser.add_argument('--chcon_chroma_tau', type=float, default=0.12,
                                help='real_A chroma below which ChCon is fully active')
            parser.add_argument('--chcon_chroma_k', type=float, default=0.05,
                                help='softness of the low-chroma gate for ChCon')
            # ---- flow TV ----
            parser.add_argument('--lambda_flow_tv', type=float, default=5,
                                help='weight for L2 gradient smoothness on flow (0=disabled)')
            parser.add_argument('--lambda_flow_curvature', type=float, default=1.0,
                                help='relative weight (scaled by lambda_flow_tv) for the 2nd-order (Laplacian) '
                                     'curvature term; unlike 1st-order TV, this catches smooth multi-pixel '
                                     'bump/dip halos without penalizing genuine smooth monotonic gradients (0=disabled)')
            parser.add_argument('--lambda_recon_hard', type=float, default=0.0,
                                help='weight for hard-example weighted reconstruction (0=disabled)')
            parser.add_argument('--recon_hard_gamma', type=float, default=1.0,
                                help='focal-style exponent for hard reconstruction weighting')
            # ---- space-weighted reconstruction (small-blemish supervision) ----
            # Plain MSE averages over every pixel, so a 3-5px blemish carries only
            # ~0.15% of the weight and nothing pushes hard on it. Measured share of
            # total weight landing on real acne pixels: unweighted 0.155%,
            # focal err^1 1.81%, focal err^2 11.6%, this GT mask 18.5% (120x).
            # The mask comes from |base_A-base_B|, i.e. the retoucher's own edit map,
            # so it targets "where the GT changed things" rather than "where the model
            # currently errs" -- the latter also fires on hair edges and background.
            parser.add_argument('--lambda_recon_mask', type=float, default=1.0,
                                help='weight for |base_A-base_B|-masked L1 reconstruction, which '
                                     'concentrates supervision on the pixels the GT actually '
                                     'retouched (0=disabled)')
            parser.add_argument('--recon_mask_tau', type=float, default=0.02,
                                help='|base_A-base_B| at or below which the recon mask is 0')
            parser.add_argument('--recon_mask_scale', type=float, default=0.05,
                                help='ramp width above --recon_mask_tau over which the mask reaches 1')
            # ---- flow-space GT supervision ----
            parser.add_argument('--lambda_flow_gt', type=float, default=10.0,
                                help='weight for flow-space GT supervision (0=disabled)')
            parser.add_argument('--flow_gt_lever_floor', type=float, default=0.05,
                                help='lower bound on the warp lever used as per-pixel weight')
            parser.add_argument('--flow_gt_clamp_lo', type=float, default=-1.0,
                                help='lower clamp on the analytic flow_gt target')
            parser.add_argument('--flow_gt_clamp_hi', type=float, default=2.0,
                                help='upper clamp on the analytic flow_gt target')
            parser.add_argument('--flow_gt_huber_beta', type=float, default=0.1,
                                help='Huber transition point for flow-space GT loss')
            parser.add_argument('--flow_gt_topk_ratio', type=float, default=0.01,
                                help='fraction of worst flow-GT error pixels to additionally penalize')
            parser.add_argument('--flow_gt_topk_weight', type=float, default=2.0,
                                help='weight of the top-k hard-example term (0=disabled)')
            # ---- discriminator norm (kept separate from the generator's --norm) ----
            parser.add_argument('--norm_D', type=str, default='instance',
                                choices=['instance', 'batch', 'syncbatch', 'none', 'spectral'],
                                help="normalization for the PatchGAN, separate from the generator's --norm. "
                                     "Measured on this repo (ndf=24, n_layers_D=3) -- acne-vs-noise ratio / "
                                     "share of a patch logit's gradient mass inside its 70x70 window / "
                                     "batch-statistics leakage: batch 1.51 / 100%% / 419%%, "
                                     "instance 1.53 / 88.2%% / 0%%, none 1.52 / 100%% / 0%%, "
                                     "spectral 1.83 / 100%% / 0%% (after warm-up). "
                                     "batch and syncbatch leak because backward_D runs the fake and real "
                                     "batches through separate forwards, so each gets its own statistics "
                                     "and the discriminator can read batch identity instead of content. "
                                     "spectral reparameterizes the conv weights rather than inserting a "
                                     "norm layer; it scored best on the acne signal but showed the largest "
                                     "output-scale drift over 400 adversarial steps (2.17x vs 0.95x for "
                                     "instance), so watch D_real/D_fake if you switch to it")
        return parser

    def __init__(self, opt):
        BaseModel.__init__(self, opt)
        # forward() always runs the has_temporal branch and backward_G/backward_D
        # always exercise netG and netD fully, so no parameter is ever left
        # unused under DDP; avoids the extra autograd traversal (and its
        # "did not find any unused parameters" warning) that find_unused_parameters=True incurs.
        self.ddp_find_unused_parameters = False
        self.loss_names = ['G_GAN', 'G_MSE', 'G_VGG', 'G_Style', 'D_real', 'D_fake', 'G_Flow', 'G_FlowTV', 'G_FlowNeutral', 'G_ReconMask']      # 'G_Temporal', 'G_ChCon', 'G_FlowGT',
        self.visual_names = ['real_A', 'fake_B', 'real_B', 'fake_B_Flow']       # 'hard_w', 'flow_GT', 'fake_B2', 'temporal_warp'
        if self.isTrain:
            self.model_names = ['G', 'D']
        else:
            self.model_names = ['G']

        print('input_nc: {}'.format(opt.input_nc))
        self.netG = self._build_netG(opt)

        if self.isTrain:
            # opt.norm_D is kept separate from the generator's opt.norm (which is
            # syncbatch, and which define_D would map to BatchNorm for D).
            # Measured, by back-propagating one patch logit and integrating the
            # input-gradient mass inside that patch's nominal 70x70 window
            # (10% of the image area):
            #     batch/syncbatch, train : 82.1%
            #     instance,        train : 82.1%   <- identical, no improvement
            #     none                   : 100.0%
            # Any norm that pools over (H, W) couples the 660 patch logits the same
            # way, so instance is not a fix; only dropping norm restores strictly
            # local patches. The leak is also milder than a nonzero-support test
            # suggests -- 18% of the mass, not "the whole image".
            self.netD = networks.define_D(opt.input_nc + opt.output_nc, opt.ndf, opt.netD,
                                          opt.n_layers_D, opt.norm_D, opt.init_type, opt.init_gain)

            self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device)
            self.criterionL1 = torch.nn.L1Loss()
            self.criterionMSE = torch.nn.MSELoss()
            self.criterionVGG = networks.VGGLoss()
            self.criterionChCon = networks.ChannelConsistencyLoss(
                mode=opt.chcon_mode, margin=opt.chcon_margin, dark_weight=opt.chcon_dark_weight)
            self.criterionFlow = networks.DeterministicFlowLoss(
                alpha=opt.lambda_deterministic_flow)
            self.optimizer_G = torch.optim.Adam(self.netG.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizer_D = torch.optim.Adam(self.netD.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)

        self.opt = opt

    # ------------------------------------------------------------------ #
    def _build_netG(self, opt):
        """Build the MobileNetV4 IFNet WITHOUT re-initializing its weights.

        ``networks.define_G`` / ``init_net`` would call ``init_weights`` and wipe
        the ImageNet-pretrained encoder and the zero-initialized flow head, so we
        instantiate the network directly and only handle SyncBN + device here.
        """
        # variant = getattr(opt, 'mnv4_variant', 'conv_small')
        # pretrained = getattr(opt, 'mnv4_pretrained', False)
        # pretrained_path = getattr(opt, 'mnv4_pretrained_path', '') or None
        # net = IFNet_Mobile_SkinRetouch_MobilenetV4(
        #     opt.input_nc, deep_supervision=False, variant=variant,
        #     pretrained=pretrained, pretrained_path=pretrained_path)

        variant = getattr(opt, 'variant', 'repghostnet_2_0x')
        pretrained = getattr(opt, 'pretrained', True)
        pretrained_path = getattr(opt, 'pretrained_path', '') or None
        net = IFNet_Mobile_SkinRetouch_RepGhostNet(
            opt.input_nc, deep_supervision=False, variant=variant,
            pretrained=pretrained, pretrained_path=pretrained_path)
        if dist.is_initialized() and opt.norm in ('batch', 'syncbatch'):
            net = nn.SyncBatchNorm.convert_sync_batchnorm(net)
        net.to(self.device)
        return net

    # ------------------------------------------------------------------ #
    def set_input(self, input):
        AtoB = self.opt.direction == 'AtoB'
        self.real_A = input['A' if AtoB else 'B'].to(self.device)           # full-res input (frame 1)
        self.real_B = input['B' if AtoB else 'A'].to(self.device)           # GT (same res as flow)
        self.base_A = input['A_b' if AtoB else 'B_b'].to(self.device)       # base (frame 1)
        self.base_B = input['B_b' if AtoB else 'A_b'].to(self.device)       # base (GT)
        self.base_M = input['M_b'].to(self.device)
        self.base_F = input['F_b'].to(self.device)

        # temporal second frame (optional)
        self.has_temporal = True       # all(key in input for key in ('A2', 'A2_b', 'B2', 'B2_b', 'temporal_theta'))
        # if self.has_temporal:
        #     self.real_A2 = input['A2'].to(self.device)      # full-res input (frame 2)
        #     self.base_A2 = input['A2_b'].to(self.device)    # base (frame 2)
        #     self.real_B2 = input['B2'].to(self.device)      # clean GT (frame 2)
        #     self.base_B2 = input['B2_b'].to(self.device)    # clean base GT (frame 2)
        #     self.temporal_theta = input['temporal_theta'].to(self.device).float()  # [N,2,3]

        if 'M' in input:
            self.real_M = input['M'].to(self.device)
            self.real_M = self.real_M[:, 0:1, :, :]
        self.image_paths = input['A_paths' if AtoB else 'B_paths']

        # expected_size = self.real_A.shape[2:]
        # full_res_tensors = {
        #     'real_B': self.real_B,
        #     'base_A': self.base_A,
        #     'base_B': self.base_B,
        # }
        # if self.has_temporal:
        #     full_res_tensors.update(real_A2=self.real_A2, base_A2=self.base_A2,
        #                             real_B2=self.real_B2, base_B2=self.base_B2)
        # if hasattr(self, 'real_M'):
        #     full_res_tensors['M'] = self.real_M
        # for name, tensor in full_res_tensors.items():
        #     if tensor.shape[2:] != expected_size:
        #         raise ValueError(
        #             f'{name} has spatial size {tensor.shape[2:]}, expected {expected_size}; '
        #             'the video dataset must emit full-resolution supervision tensors.'
        #         )

    def forward(self):
        """Run G on frame 1 (and frame 2 if temporal is enabled) in one batched call."""
        if self.has_temporal:
            # real_A_cat = torch.cat([self.real_A, self.real_A2], dim=0)
            # base_A_cat = torch.cat([self.base_A, self.base_A2], dim=0)
            # fake_cat, flow_cat = self.netG(real_A_cat, base_A_cat)
            # n = self.real_A.shape[0]
            # self.fake_B, self.fake_B2 = fake_cat[:n], fake_cat[n:]
            # self.fake_B_Flow, self.fake_B2_Flow = flow_cat[:n], flow_cat[n:]
            self.B, self.T, self.C, self.H, self.W = self.real_A.shape
            self.real_A = self.real_A.reshape(self.B*self.T, self.C, self.H, self.W)
            self.base_A = self.base_A.reshape(self.B*self.T, self.C, self.H, self.W)
            self.real_B = self.real_B.reshape(self.B*self.T, self.C, self.H, self.W)
            self.base_B = self.base_B.reshape(self.B*self.T, self.C, self.H, self.W)
            self.fake_B, self.fake_B_Flow = self.netG(self.real_A, self.base_A)
        else:
            self.fake_B, self.fake_B_Flow = self.netG(self.real_A, self.base_A)
            self.fake_B2 = self.fake_B
            self.fake_B2_Flow = self.fake_B_Flow

        if self.fake_B.shape[2:] != self.real_A.shape[2:]:
            raise RuntimeError(
                f'Generator output size {self.fake_B.shape[2:]} does not match '
                f'input size {self.real_A.shape[2:]}. Full-resolution flow is required.'
            )
        self.real_A_d = self.real_A

    # ------------------------------------------------------------------ #
    def backward_D(self):
        fake_AB = torch.cat((self.real_A_d, self.fake_B), 1)
        pred_fake = self.netD(fake_AB.detach())
        self.loss_D_fake = self.criterionGAN(pred_fake, False)

        real_AB = torch.cat((self.real_A_d, self.real_B), 1)
        pred_real = self.netD(real_AB)
        self.loss_D_real = self.criterionGAN(pred_real, True)

        self.loss_D = (self.loss_D_fake + self.loss_D_real) * 0.5
        self.loss_D.backward()

    def _warp_to_frame2(self, img_f1, theta):
        """Warp a frame-1-space image into frame-2 space using affine_grid (align_corners=True)."""
        n, c, h, w = img_f1.shape
        grid = F.affine_grid(theta, [n, c, h, w], align_corners=True)
        warped = F.grid_sample(img_f1, grid, mode='bilinear',
                               padding_mode='zeros', align_corners=True)
        ones = torch.ones(n, 1, h, w, device=img_f1.device, dtype=img_f1.dtype)
        mask = F.grid_sample(ones, grid, mode='bilinear',
                             padding_mode='zeros', align_corners=True)
        mask = (mask > 0.999).float()
        return warped, mask

    def backward_G(self):
        # --- GAN ---
        fake_AB = torch.cat((self.real_A_d, self.fake_B), 1)
        pred_fake = self.netD(fake_AB)
        self.loss_G_GAN = self.criterionGAN(pred_fake, True) * self.opt.lambda_GAN

        # --- reconstruction (both jittered alignments share equal weight) ---
        # if self.has_temporal:
        #     fake_recon = torch.cat([self.fake_B, self.fake_B2], dim=0)
        #     real_recon = torch.cat([self.real_B, self.real_B2], dim=0)
        # else:
        #     fake_recon, real_recon = self.fake_B, self.real_B
        fake_recon, real_recon = self.fake_B, self.real_B
        self.loss_G_MSE = self.criterionMSE(fake_recon, real_recon) * self.opt.lambda_MSE

        # By default (--vgg_frames 0) every one of the B*T frames is scored here.
        # VGG/Style dominate GPU memory: VGG19's activations scale with B*T, and
        # every sample is a T-frame pseudo-video. Measured peak for VGGLoss
        # forward+backward at 320x256 -- N=32: 8.03 GB, N=64: 16.00 GB, N=96:
        # 23.97 GB, N=192: OOM on a 47 GB card. If B*T stops fitting, --vgg_frames
        # caps how many frames per sample reach VGG; the cheapest escape is 1,
        # since the frames of one pseudo-video differ only by a small affine warp.
        '''
        vgg_fake, vgg_real = fake_recon, real_recon
        vf = int(getattr(self.opt, 'vgg_frames', 0))
        if vf > 0 and hasattr(self, 'T') and vf < self.T:
            shp = (self.B, self.T, self.C, self.H, self.W)
            vgg_fake = fake_recon.reshape(*shp)[:, :vf].reshape(-1, self.C, self.H, self.W)
            vgg_real = real_recon.reshape(*shp)[:, :vf].reshape(-1, self.C, self.H, self.W)
        self.loss_G_VGG, self.loss_G_Style = self.criterionVGG(vgg_fake, vgg_real)
        self.loss_G_VGG = self.loss_G_VGG * self.opt.lambda_VGG
        self.loss_G_Style = self.loss_G_Style * self.opt.lambda_Style
        '''
        fake_recon, real_recon = self.fake_B, self.real_B
        self.loss_G_MSE = self.criterionMSE(fake_recon, real_recon) * self.opt.lambda_MSE
        self.loss_G_VGG, self.loss_G_Style = self.criterionVGG(fake_recon, real_recon)
        self.loss_G_VGG = self.loss_G_VGG * self.opt.lambda_VGG
        self.loss_G_Style = self.loss_G_Style * self.opt.lambda_Style

        fake_B_seq = self.fake_B.reshape(self.B, self.T, self.C, self.H, self.W)
        self.loss_G_Flow = self.criterionFlow(fake_B_seq, self.base_F, self.base_M)
        
        '''
        # --- temporal consistency ---
        # frame2 carries a real AE/AWB brightness/color drift, so enforcing equal
        # OUTPUT images would be wrong (brightness must pass through the warp).
        # Default: enforce consistency on the exposure-invariant FLOW field, i.e.
        # the "retouch decision" should be stable across the two frames.
        # NOTE: self.fake_B_Flow is still in the raw [0,1]-ish domain here (it is
        # converted to [-1,1] only at the end of backward_G).
        if self.has_temporal:
            # image-domain warp is always computed for visualization / geometry check
            warp_img, tmask = self._warp_to_frame2(self.fake_B, self.temporal_theta)
            self.temporal_warp = warp_img.detach()
            if self.opt.temporal_target == 'flow':
                warp_src, _ = self._warp_to_frame2(self.fake_B_Flow, self.temporal_theta)
                tgt = self.fake_B2_Flow
            else:
                warp_src, tgt = warp_img, self.fake_B2
            target = warp_src.detach() if self.opt.temporal_detach else warp_src
            eps = self.opt.temporal_charbonnier_eps
            tdiff = (torch.sqrt((target - tgt) ** 2 + eps ** 2) - eps) * tmask
            self.loss_G_Temporal = (
                tdiff.sum() / (tmask.sum() * warp_src.shape[1] + 1e-6)
            ) * self.opt.lambda_temporal
        else:
            self.temporal_warp = self.fake_B
            self.loss_G_Temporal = self.fake_B.new_zeros(())
        '''

        # ---- 自适应区域门控：由 |base_A - base_B| 改动幅度驱动 ----
        change = torch.abs(self.base_B - self.base_A).amax(dim=1, keepdim=True).detach()
        hard_w = torch.sigmoid((change - self.opt.adapt_change_tau) / self.opt.adapt_change_k)
        soft_w = 1.0 - hard_w
        self.hard_w = (hard_w * 2.0 - 1.0).detach()

        # ---- space-weighted reconstruction ----
        # Normalised by the mask's own mass (sum/sum, the same pattern ChCon /
        # FlowTV / FlowNeutral use here), so this reads as "mean error inside the
        # retouched region" and does not get diluted as the blemish area shrinks.
        recon_mask = ((change - self.opt.recon_mask_tau)
                      / self.opt.recon_mask_scale).clamp(0.0, 1.0).detach()
        rm3 = recon_mask.expand_as(self.fake_B)
        self.loss_G_ReconMask = (
            torch.sum((self.fake_B - self.real_B).abs() * rm3) / (torch.sum(rm3) + 1e-6)
        ) * self.opt.lambda_recon_mask

        '''
        # channel consistency：仅在「平坦/小改动区」且「低彩度区」加权
        real_A01 = (self.real_A_d + 1.0) / 2.0
        chroma = (real_A01.amax(dim=1, keepdim=True) - real_A01.amin(dim=1, keepdim=True)).detach()
        chroma_w = torch.sigmoid((self.opt.chcon_chroma_tau - chroma) / self.opt.chcon_chroma_k)
        chcon_w = soft_w * chroma_w
        chcon_map = self.criterionChCon(self.fake_B_Flow, self.real_A_d, reduce=False)
        self.loss_G_ChCon = (
            torch.sum(chcon_map * chcon_w) / (torch.sum(chcon_w) + 1e-6)
        ) * self.opt.lambda_ChCon
        '''

        # flow TV（L2 梯度），集中在大改动区
        flow_dx = self.fake_B_Flow[:, :, :, 1:] - self.fake_B_Flow[:, :, :, :-1]
        flow_dy = self.fake_B_Flow[:, :, 1:, :] - self.fake_B_Flow[:, :, :-1, :]
        wx = hard_w[:, :, :, 1:]
        wy = hard_w[:, :, 1:, :]
        loss_flow_grad = (
            torch.sum((flow_dx ** 2) * wx) / (torch.sum(wx) * 3.0 + 1e-6)
            + torch.sum((flow_dy ** 2) * wy) / (torch.sum(wy) * 3.0 + 1e-6)
        )

        # flow curvature (2nd-order / Laplacian): 1st-order TV above penalizes a fixed
        # total change LESS the more pixels it's spread over (a sharp 1-pixel jump costs
        # 5x more than the same change ramped smoothly over 10 pixels), so it barely
        # touches a smooth multi-pixel bump/dip "halo" ring around a retouch edge. The
        # 2nd difference instead measures curvature: it's ~0 for a genuine smooth
        # monotonic gradient (natural lighting falloff, not penalized) but large for a
        # bump-then-dip shape regardless of how many pixels it's spread across.
        flow_lap_x = self.fake_B_Flow[:, :, :, 2:] - 2 * self.fake_B_Flow[:, :, :, 1:-1] + self.fake_B_Flow[:, :, :, :-2]
        flow_lap_y = self.fake_B_Flow[:, :, 2:, :] - 2 * self.fake_B_Flow[:, :, 1:-1, :] + self.fake_B_Flow[:, :, :-2, :]
        wx2 = hard_w[:, :, :, 1:-1]
        wy2 = hard_w[:, :, 1:-1, :]
        loss_flow_curvature = (
            torch.sum((flow_lap_x ** 2) * wx2) / (torch.sum(wx2) * 3.0 + 1e-6)
            + torch.sum((flow_lap_y ** 2) * wy2) / (torch.sum(wy2) * 3.0 + 1e-6)
        )

        self.loss_G_FlowTV = (
            loss_flow_grad + self.opt.lambda_flow_curvature * loss_flow_curvature
        ) * self.opt.lambda_flow_tv

        # unchanged-region flow neutral：平坦区把 flow 拉回 0.5
        #
        # Keeps flow from drifting where the GT left the image alone, which is what
        # produces a halo: flow cannot lift a mole centre far enough, so it alters
        # the surround to soften the seam instead.
        #
        # This uses its OWN gate, not the soft_w shared with FlowTV/ChCon. The
        # adapt_change_* pair (tau=0.025, k=0.03) has a transition so wide that
        # soft_w is still 0.26-0.46 across change=0.02-0.08 -- the exact range that
        # ordinary acne removal lives in -- so 84.4% of genuinely-retouched pixels
        # were being pulled back toward neutral, measurably slowing flow down.
        # The sharper gate below reads 0.99 at change=0 and 0.05 by change=0.03.
        # NOTE: fake_B_Flow is still in the [0,1] domain here; the (x-0.5)*2
        # remap for visualisation happens further down, so 0.5 is the correct
        # neutral point to pull toward.
        fn_w = 1.0 - torch.sigmoid(
            (change - self.opt.flow_neutral_unchanged_tau) / self.opt.flow_neutral_k)
        sw3 = fn_w.expand_as(self.fake_B_Flow)
        self.loss_G_FlowNeutral = (
            torch.sum(torch.abs(self.fake_B_Flow - 0.5) * sw3) / (torch.sum(sw3) + 1e-6)
        ) * self.opt.lambda_flow_neutral

        # flow-space GT supervision on both landmark-jittered frames.
        # if self.has_temporal:
        #     flow_pred = torch.cat([self.fake_B_Flow, self.fake_B2_Flow], dim=0)
        #     flow_base_a = torch.cat([self.base_A, self.base_A2], dim=0)
        #     flow_base_b = torch.cat([self.base_B, self.base_B2], dim=0)
        # else:
        #     flow_pred = self.fake_B_Flow
        #     flow_base_a, flow_base_b = self.base_A, self.base_B
        '''
        flow_pred = self.fake_B_Flow
        flow_base_a, flow_base_b = self.base_A, self.base_B
        lever = 2.0 * flow_base_a * (1.0 - flow_base_a)
        fgt_eps = 1e-3
        flow_gt = (flow_base_b - flow_base_a ** 2 + 0.5 * fgt_eps) / (lever + fgt_eps)
        flow_gt = flow_gt.clamp(self.opt.flow_gt_clamp_lo, self.opt.flow_gt_clamp_hi).detach()
        self.flow_GT = (flow_gt[:self.real_A.shape[0]] - 0.5) * 2.0
        fgt_w = lever.clamp(min=self.opt.flow_gt_lever_floor).detach()
        fgt_diff = flow_pred - flow_gt
        fgt_beta = self.opt.flow_gt_huber_beta
        fgt_absd = fgt_diff.abs()
        fgt_huber = torch.where(
            fgt_absd < fgt_beta,
            0.5 * fgt_diff * fgt_diff / fgt_beta,
            fgt_absd - 0.5 * fgt_beta,
        )
        fgt_per_pixel = fgt_huber * fgt_w
        loss_fgt_mean = torch.sum(fgt_per_pixel) / (torch.sum(fgt_w) + 1e-6)
        if self.opt.flow_gt_topk_weight > 0 and self.opt.flow_gt_topk_ratio > 0:
            fgt_flat = fgt_per_pixel.flatten()
            k = max(1, int(fgt_flat.numel() * self.opt.flow_gt_topk_ratio))
            topk_vals, _ = torch.topk(fgt_flat, k)
            loss_fgt_topk = topk_vals.mean()
        else:
            loss_fgt_topk = fgt_per_pixel.new_zeros(())
        self.loss_G_FlowGT = (
            loss_fgt_mean + self.opt.flow_gt_topk_weight * loss_fgt_topk
        ) * self.opt.lambda_flow_gt
        '''
        
        # convert flow to [-1,1] for visualization (after all flow-space losses)
        self.fake_B_Flow = (self.fake_B_Flow - 0.5) * 2

        # Penalise delta where the GT made no change, i.e. reuse soft_w rather than
        # gating on flow's own gradient strength 4x(1-x). Measured on real pairs,
        # 4x(1-x) is pointed the WRONG WAY: it weighs 0.833 on the blemish pixels
        # delta exists to fix and only 0.369 on the eyelashes/nostrils it must not
        # touch (0.4x separation). soft_w gives 0.002 vs 0.688 -- a 313x separation
        # in the correct direction -- because "did the GT change this pixel" is the
        # quantity that actually distinguishes must-fill from must-not-touch. This
        # also matters now that delta blends toward local skin: there are ~190x more
        # legitimate dark pixels than blemish pixels, and a leak there would brighten
        # real structure by ~0.24 luma.
        # self.loss_G = (self.loss_G_GAN + self.loss_G_MSE + self.loss_G_VGG + self.loss_G_Style + self.loss_G_Flow  + self.loss_G_FlowNeutral + self.loss_G_ChCon + self.loss_G_FlowTV + self.loss_G_FlowGT)     # + self.loss_G_Temporal + self.loss_G_FlowNeutral + self.loss_G_ChCon + self.loss_G_FlowGT
        self.loss_G = (self.loss_G_GAN + self.loss_G_MSE + self.loss_G_VGG + self.loss_G_Style + self.loss_G_Flow + self.loss_G_FlowTV + self.loss_G_FlowNeutral + self.loss_G_ReconMask)
        self.loss_G.backward()

    def optimize_parameters(self, iter):
        self.forward()
        if iter % 2 == 0:
            self.set_requires_grad(self.netD, True)
            self.optimizer_D.zero_grad()
            self.backward_D()
            self.optimizer_D.step()
        self.set_requires_grad(self.netD, False)
        self.optimizer_G.zero_grad()
        self.backward_G()
        self.optimizer_G.step()
