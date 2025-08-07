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
            parser.add_argument('--lambda_GRAY', type=float, default=10, help='weight for VGG loss')
            parser.add_argument('--lambda_Style', type=float, default=500, help='weight for VGG loss')
            parser.add_argument('--lambda_Lpips', type=float, default=10, help='weight for VGG loss')
            parser.add_argument('--lambda_STD', type=float, default=20, help='weight for VGG loss')

        return parser

    def __init__(self, opt, local_rank=-1, accelerator=None):
        """Initialize the pix2pix class.

        Parameters:
            opt (Option class)-- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseModel.__init__(self, opt)
        # specify the training losses you want to print out. The training/test scripts will call <BaseModel.get_current_losses>
        # self.loss_names = ['G_GAN', 'G_L1', 'D_real', 'D_fake']
        self.loss_names = ['G_GAN', 'G_MSE', 'G_VGG', 'D_real', 'D_fake', 'G_Style']       # 'G_Edge', 'G_GRAY', 'G_VGG',  'G_STD' 'G_TV', 
        # specify the images you want to save/display. The training/test scripts will call <BaseModel.get_current_visuals>
        # self.visual_names = ['real_A', 'fake_B', 'real_B', 'real_M', 'fake_B_Flow', 'fake_B_Flow_11', 'fake_B_Flow_22', 'fake_B_Flow_33', 'fake_B_Flow_44', 'tea_B_Flow']     # , 'X_Edge', 'Y_Edge'
        self.visual_names = ['real_A', 'fake_B', 'real_B', 'fake_B_Flow']     # , 'X_Edge', 'Y_Edge'
        # specify the models you want to save to the disk. The training/test scripts will call <BaseModel.save_networks> and <BaseModel.load_networks>
        if self.isTrain:
            self.model_names = ['G', 'D']
        else:  # during test time, only load G
            self.model_names = ['G']
        # define networks (both generator and discriminator)
        print('input_nc: {}'.format(opt.input_nc))
        self.netG = networks.define_G(opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.norm,
                                      not opt.no_dropout, opt.init_type, opt.init_gain, self.gpu_ids, opt=opt)
        # for name,parameters in self.netG.named_parameters():
        #     print(name,':',parameters.size())
        # import pdb;pdb.set_trace()

        # netG_load = torch.load('/home/zhangdawei/project/pytorch-CycleGAN-and-pix2pix/checkpoints/retouchs_pix2pix_eyebgs_wrinkles_retouch_png_6_upgrade_nomask_baidu/latest_net_G.pth', map_location='cpu')
        # self.netG.load_state_dict(reconvert(netG_load), strict=True)
        # for name,parameters in netG_load.items():
        #     print(name,':',parameters.size())
        # import pdb;pdb.set_trace()
        # self.netG.load_state_dict(torch.load('/mnt/liudawei/project/NeutralGreyRetouching/train_log/train_log_darkcircle_repvgg/flownet_epoch99.pkl', map_location='cpu'), strict=False)
        # self.netG.load_state_dict(torch.load('/mnt/liudawei/project/NeutralGreyRetouching/train_log/train_log_darkcircle_repvgg/flownet_epoch99.pkl', map_location='cpu'), strict=True)
        
        if self.isTrain:  # define a discriminator; conditional GANs need to take both input and output images; Therefore, #channels for D is input_nc + output_nc
            self.netD = networks.define_D(opt.input_nc + opt.output_nc, opt.ndf, opt.netD,
                                          opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain, self.gpu_ids, opt=opt)
        # netD_load = torch.load('/home/zhangdawei/project/pytorch-CycleGAN-and-pix2pix/checkpoints/retouchs_pix2pix_eyebgs_wrinkles_retouch_png_6_upgrade_nomask_baidu/latest_net_D.pth', map_location='cpu')
        # self.netD.load_state_dict(reconvert(netD_load), strict=True)

        if self.isTrain:
            # define loss functions
            self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device)
            # self.criterionEdge = networks.EdgeLoss().to(self.device)
            self.criterionL1 = torch.nn.L1Loss()
            self.criterionMSE = torch.nn.MSELoss()
            self.criterionVGG = networks.VGGLoss()
            self.criterionLAP = LapLoss()
            self.criterionGRAY = networks.GRAYLoss('/home/zhangdawei/project/pytorch-CycleGAN-and-pix2pix/checkpoints/retouchs_pix2pix_eyebgs_wrinkles_retouch_png_6_upgrade_nomask_baidu_bgr/latest_net_G.pth')
            # self.criterionGRAY = networks.GRAYLoss('/mnt/liudawei/project/NeutralGreyRetouching/train_log_wrinkle/flownet_epoch99.pkl')
            # self.criterionTV = networks.TVLoss()
            # self.criterionLPIPS = networks.LPIPSLoss()
            # self.criterionGrad = networks.GradientLoss(self.device)
            # initialize optimizers; schedulers will be automatically created by function <BaseModel.setup>.
            self.optimizer_G = torch.optim.Adam(self.netG.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizer_D = torch.optim.Adam(self.netD.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)

        self.opt = opt
        self.accelerator = accelerator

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
        if self.opt.use_ddp:
            self.real_A = input['A' if AtoB else 'B']
            self.real_B = input['B' if AtoB else 'A']
            self.base_A = input['A_b' if AtoB else 'B_b']
        else:
            self.real_A = input['A' if AtoB else 'B'].to(self.device)
            self.real_B = input['B' if AtoB else 'A'].to(self.device)
            self.base_A = input['A_b' if AtoB else 'B_b'].to(self.device)
            # with mask
            self.real_M = input['M' if AtoB else 'M'].to(self.device)
            self.real_M = self.real_M[:, 0:1, :, :]
            # self.real_A = torch.cat([self.real_A, self.real_M], 1)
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
        # self.loss_G_GRAY, self.tea_B_Flow = self.criterionGRAY(self.real_A, self.real_B, self.fake_B_Flow, self.fake_B_Flow_11, self.fake_B_Flow_22, self.fake_B_Flow_33, self.fake_B_Flow_44)
        # self.loss_G_GRAY = 0
        # self.loss_G_GRAY = self.loss_G_GRAY * self.opt.lambda_GRAY
        # 
        # self.loss_G_LPIPS = self.criterionLPIPS(self.fake_B, self.real_B) * self.opt.lambda_Lpips

        # self.loss_G_STD = torch.mean(torch.std(self.fake_B_Flow, dim=1, keepdim=True)) * self.opt.lambda_STD

        self.fake_B_Flow = (self.fake_B_Flow - 0.5) * 2
        # self.fake_B_Flow_11 = (self.fake_B_Flow_11 - 0.5) * 2
        # self.fake_B_Flow_22 = (self.fake_B_Flow_22 - 0.5) * 2
        # self.fake_B_Flow_33 = (self.fake_B_Flow_33 - 0.5) * 2
        # self.fake_B_Flow_44 = (self.fake_B_Flow_44 - 0.5) * 2
        # self.tea_B_Flow = (self.tea_B_Flow - 0.5) * 2
        # combine loss and calculate gradients
        # self.loss_G = self.loss_G_GAN + self.loss_G_L1
        self.loss_G = self.loss_G_GAN + self.loss_G_MSE + self.loss_G_VGG + self.loss_G_Style # + self.loss_G_STD   self.loss_G_VGG  + self.loss_G_TV
        # if self.use_ddp:
        #     self.accelerator.backward(self.loss_G)
        # else:
        self.loss_G.backward()

    def optimize_parameters(self, iter):
        self.forward()                   # compute fake images: G(A)
        if iter % 10 == 0:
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
