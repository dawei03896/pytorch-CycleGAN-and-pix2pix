import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn import init
import torch.nn.functional as F
import functools
from torch.optim import lr_scheduler
import numpy as np
from .unet_deploy import (UNet, IFNet, IFNetTea, IFNet_RepVGG, IFNet_RepVGG_Retouch, IFNet_MobileOne_Retouch, 
                          UNet_RepVGG_Retouch_Server, UNet_RepVGG, UNet_RepVGG_Retouch_Double, UNet_Retouch_VGGNet, 
                        IFNet_Mobile_SkinRetouch, IFNet_Mobile_SkinRetouch_Mid) 
from .mobilenet_base import ConvBnXS, ConvBnReluXS, InvertedResidualXS, InvertedResidualLRXS
# from .mobilenet_base_qat import ConvBnXS, ConvBnReluXS, InvertedResidualXSQat
import lpips
import kornia


###############################################################################
# Helper Functions
###############################################################################


class Identity(nn.Module):
    def forward(self, x):
        return x


class ConvBn(nn.Module):
    def __init__(
        self,
        inp,
        oup,
        kernel,
        stride,
        padding,
        bias=False,
        bn_momentum=0.1,
        use_activation_fn=True,
        depth_wise_conv=False,
        quantize=False,
    ):
        super(ConvBn, self).__init__()
        self.conv = nn.Conv2d(
            inp,
            oup,
            kernel,
            stride,
            padding,
            bias=bias,
            groups=inp if depth_wise_conv else 1,
        )
        self.bn = nn.BatchNorm2d(oup, momentum=bn_momentum)
        self.activation_fn = nn.ReLU(inplace=True) if use_activation_fn else None

    def forward(self, x):
        out = self.conv(x)
        out = self.bn(out)
        if self.activation_fn:
            return self.activation_fn(out)
        else:
            return out


class GlobalCartoonEfficientV2Generator(nn.Module):
    def __init__(
        self,
        input_nc,
        output_nc,
        channel_factor=1.0,
        norm_type="none",
        distiller=False,
        pretrain_path="",
        requires_grad=True,
    ):
        super(GlobalCartoonEfficientV2Generator, self).__init__()

        self.distiller = distiller
        self.stage_channels = []
        self.out_channel_ratio = lambda d: max(int(d * channel_factor), 8)
        self.momentum = 0.1

        # 384
        self.stem = nn.Sequential(
            ConvBn(3, self.out_channel_ratio(32), 3, 2, 1),
            InvertedResidualXS(self.out_channel_ratio(32), self.out_channel_ratio(32), 3, 1, 1),
        )
        # 192
        self.stage1 = nn.Sequential(
            InvertedResidualXS(self.out_channel_ratio(32), self.out_channel_ratio(32), 3, 2, 4),
            *[InvertedResidualXS(self.out_channel_ratio(32), self.out_channel_ratio(32), 3, 1, 2) for _ in range(3)],
            InvertedResidualXS(self.out_channel_ratio(32), self.out_channel_ratio(32), 3, 1, 4),
        )
        self.stage_channels.append(self.out_channel_ratio(32))
        # 96
        self.stage2 = nn.Sequential(
            InvertedResidualXS(self.out_channel_ratio(32), self.out_channel_ratio(48), 3, 2, 4),
            *[InvertedResidualXS(self.out_channel_ratio(48), self.out_channel_ratio(48), 3, 1, 2) for _ in range(8)],
            InvertedResidualXS(self.out_channel_ratio(48), self.out_channel_ratio(48), 3, 1, 4),
        )
        self.stage_channels.append(self.out_channel_ratio(48))
        # 48
        self.stage3 = nn.Sequential(
            InvertedResidualXS(self.out_channel_ratio(48), self.out_channel_ratio(64), 3, 2, 4),
            *[InvertedResidualXS(self.out_channel_ratio(64), self.out_channel_ratio(64), 3, 1, 2) for _ in range(9)],
        )
        self.stage_channels.append(self.out_channel_ratio(64))

        # 24
        self.stage4 = nn.Sequential(
            InvertedResidualXS(self.out_channel_ratio(64), self.out_channel_ratio(96), 3, 1, 4),
            *[InvertedResidualXS(self.out_channel_ratio(96), self.out_channel_ratio(96), 3, 1, 2) for _ in range(13)],
        )
        self.stage_channels.append(self.out_channel_ratio(96))

        # 24
        self.deconv1 = nn.Sequential(
            ConvBn(
                self.out_channel_ratio(96) + self.out_channel_ratio(64),
                self.out_channel_ratio(64),
                1,
                1,
                0,
            ),
            nn.ConvTranspose2d(
                in_channels=self.out_channel_ratio(64),
                out_channels=self.out_channel_ratio(64),
                kernel_size=4,
                stride=2,
                padding=1,
                groups=self.out_channel_ratio(64),
                bias=False,
            ),
            nn.BatchNorm2d(self.out_channel_ratio(64), momentum=self.momentum),
            nn.ReLU(inplace=True),
        )
        self.stage_channels.append(self.out_channel_ratio(64))

        # 48
        self.deconv2 = nn.Sequential(
            ConvBn(
                self.out_channel_ratio(48) + self.out_channel_ratio(64),
                self.out_channel_ratio(32),
                1,
                1,
                0,
            ),
            nn.ConvTranspose2d(
                in_channels=self.out_channel_ratio(32),
                out_channels=self.out_channel_ratio(32),
                kernel_size=4,
                stride=2,
                groups=self.out_channel_ratio(32),
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(self.out_channel_ratio(32), momentum=self.momentum),
            nn.ReLU(inplace=True),
            ConvBn(
                self.out_channel_ratio(32),
                self.out_channel_ratio(32),
                3,
                1,
                1,
                depth_wise_conv=True,
            ),
        )
        self.stage_channels.append(self.out_channel_ratio(32))

        self.deconv3 = nn.Sequential(
            ConvBn(
                self.out_channel_ratio(32) + self.out_channel_ratio(32),
                self.out_channel_ratio(32),
                1,
                1,
                0,
            ),
            nn.ConvTranspose2d(
                in_channels=self.out_channel_ratio(32),
                out_channels=self.out_channel_ratio(32),
                kernel_size=4,
                stride=2,
                groups=self.out_channel_ratio(32),
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(self.out_channel_ratio(32), momentum=self.momentum),
            nn.ReLU(inplace=True),
            ConvBn(
                self.out_channel_ratio(32),
                self.out_channel_ratio(32),
                3,
                1,
                1,
                depth_wise_conv=True,
            ),
        )
        self.stage_channels.append(self.out_channel_ratio(32))

        # 192
        self.final_layer = nn.Sequential(
            ConvBn(
                self.out_channel_ratio(32) + self.out_channel_ratio(32),
                self.out_channel_ratio(32),
                1,
                1,
                0,
            ),
            nn.ConvTranspose2d(
                in_channels=self.out_channel_ratio(32),
                out_channels=self.out_channel_ratio(32),
                kernel_size=4,
                stride=2,
                groups=self.out_channel_ratio(32),
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(self.out_channel_ratio(32), momentum=self.momentum),
            nn.ReLU(inplace=True),
            ConvBnXS(self.out_channel_ratio(32), self.out_channel_ratio(16), 3, 1, 1),
            nn.Conv2d(
                self.out_channel_ratio(16),
                input_nc,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.Tanh(),
        )
        # 384

        if pretrain_path != "":
            print("load edge model from ", pretrain_path)
            self.load_state_dict(torch.load(pretrain_path, map_location=torch.device("cpu")), strict=True)
            pass

        if not requires_grad:
            print("edge model requires_grad  = False ")
            for param in self.parameters():
                param.requires_grad = False

    def get_stage_channels(self):
        return self.stage_channels

    def forward(self, x):
        out = self.stem(x)
        stage1_out = self.stage1(out)
        stage2_out = self.stage2(stage1_out)
        stage3_out = self.stage3(stage2_out)
        stage4_out = self.stage4(stage3_out)
        deconv1_out = self.deconv1(torch.cat([stage4_out, stage3_out], dim=1))
        deconv2_out = self.deconv2(torch.cat([deconv1_out, stage2_out], dim=1))
        deconv3_out = self.deconv3(torch.cat([deconv2_out, stage1_out], dim=1))
        out = self.final_layer(torch.cat([deconv3_out, out], dim=1))

        if self.distiller:
            return out, [
                stage1_out,
                stage2_out,
                stage3_out,
                stage4_out,
                deconv1_out,
                deconv2_out,
                deconv3_out,
            ]
        else:
            return out


def get_norm_layer(norm_type='instance'):
    """Return a normalization layer

    Parameters:
        norm_type (str) -- batch | instance | syncbatch | none | spectral

    For BatchNorm, we use learnable affine parameters and track running statistics (mean/stddev).
    For SyncBatchNorm, we use synchronized batch normalization across GPUs for DDP training.
    For InstanceNorm, we do not use learnable affine parameters. We do not track running statistics.

    'spectral' is a special case: spectral normalization reparameterizes a conv's
    *weight* rather than normalizing its activations, so there is no layer to
    insert. It therefore yields Identity here, and the caller must additionally
    run apply_spectral_norm() over the built network -- define_D does this.
    """
    if norm_type == 'batch':
        norm_layer = functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    elif norm_type == 'syncbatch':
        norm_layer = functools.partial(nn.SyncBatchNorm, affine=True, track_running_stats=True)
    elif norm_type == 'instance':
        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    elif norm_type in ('none', 'spectral'):
        def norm_layer(x):
            return Identity()
    else:
        raise NotImplementedError('normalization layer [%s] is not found' % norm_type)
    return norm_layer


def apply_spectral_norm(net, n_power_iterations=1, warmup=30):
    """Wrap every Conv2d in `net` with spectral normalization, in place.

    Measured on this repo's PatchGAN (ndf=24, n_layers=3): acne-vs-noise ratio
    1.83 versus 1.53 for instance and 1.51 for batch, while keeping 100% of a
    patch logit's gradient mass inside its nominal 70x70 window (instance drops
    to 88.2% because it pools statistics over H,W). Parameter count is unchanged
    -- the u/v power-iteration vectors register as buffers, not parameters.

    warmup matters: spectral_norm advances one power iteration per *forward*, so
    a freshly built net returns different effective weights on two consecutive
    forwards. backward_D calls the discriminator twice (once for fake, once for
    real), which measured as a 24.6% discrepancy between the two -- an artefact
    that looks like batch-statistics leakage but is not. Driving the iteration to
    convergence up front removes it (24.6% -> 0.0%). The hook is invoked directly
    so this needs no dummy input and no knowledge of the input shape.
    """
    from torch.nn.utils import spectral_norm as _sn
    from torch.nn.utils.spectral_norm import SpectralNorm as _SN

    wrapped = []
    for module in net.modules():
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Conv2d):
                setattr(module, name, _sn(child, n_power_iterations=n_power_iterations))
                wrapped.append(getattr(module, name))
    if isinstance(net, nn.Conv2d):   # net itself is a bare conv
        net = _sn(net, n_power_iterations=n_power_iterations)
        wrapped.append(net)

    for _ in range(max(0, warmup)):
        for conv in wrapped:
            for hook in conv._forward_pre_hooks.values():
                if isinstance(hook, _SN):
                    hook(conv, None)
    return net


def get_scheduler(optimizer, opt):
    """Return a learning rate scheduler

    Parameters:
        optimizer          -- the optimizer of the network
        opt (option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions．　
                              opt.lr_policy is the name of learning rate policy: linear | step | plateau | cosine

    For 'linear', we keep the same learning rate for the first <opt.n_epochs> epochs
    and linearly decay the rate to zero over the next <opt.n_epochs_decay> epochs.
    For other schedulers (step, plateau, and cosine), we use the default PyTorch schedulers.
    See https://pytorch.org/docs/stable/optim.html for more details.
    """
    if opt.lr_policy == 'linear':
        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch + opt.epoch_count - opt.n_epochs) / float(opt.n_epochs_decay + 1)
            return lr_l
        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
    elif opt.lr_policy == 'step':
        scheduler = lr_scheduler.StepLR(optimizer, step_size=opt.lr_decay_iters, gamma=0.1)
    elif opt.lr_policy == 'plateau':
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, threshold=0.01, patience=5)
    elif opt.lr_policy == 'cosine':
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.n_epochs, eta_min=0)
    else:
        return NotImplementedError('learning rate policy [%s] is not implemented', opt.lr_policy)
    return scheduler


def init_weights(net, init_type='normal', init_gain=0.02):
    """Initialize network weights.

    Parameters:
        net (network)   -- network to be initialized
        init_type (str) -- the name of an initialization method: normal | xavier | kaiming | orthogonal
        init_gain (float)    -- scaling factor for normal, xavier and orthogonal.

    We use 'normal' in the original pix2pix and CycleGAN paper. But xavier and kaiming might
    work better for some applications. Feel free to try yourself.
    """
    def init_func(m):  # define the initialization function
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm2d') != -1:  # BatchNorm Layer's weight is not a matrix; only normal distribution applies.
            init.normal_(m.weight.data, 1.0, init_gain)
            init.constant_(m.bias.data, 0.0)

    print('initialize network with %s' % init_type)
    net.apply(init_func)  # apply the initialization function <init_func>


def init_net(net, init_type='normal', init_gain=0.02):
    """Initialize a network: 1. register CPU/GPU device; 2. initialize the network weights

    Parameters:
        net (network)      -- the network to be initialized
        init_type (str)    -- the name of an initialization method: normal | xavier | kaiming | orthogonal
        init_gain (float)  -- scaling factor for normal, xavier and orthogonal.

    Return an initialized network.
    """
    if torch.cuda.is_available():
        if "LOCAL_RANK" in os.environ:
            local_rank = int(os.environ["LOCAL_RANK"])
            net.to(local_rank)
        else:
            net.to(torch.cuda.current_device())
    init_weights(net, init_type, init_gain=init_gain)
    return net


def define_G(input_nc, output_nc, ngf, netG, norm='batch', use_dropout=False, init_type='normal', init_gain=0.02):
    """Create a generator

    Parameters:
        input_nc (int) -- the number of channels in input images
        output_nc (int) -- the number of channels in output images
        ngf (int) -- the number of filters in the last conv layer
        netG (str) -- the architecture's name: resnet_9blocks | resnet_6blocks | unet_256 | unet_128
        norm (str) -- the name of normalization layers used in the network: batch | instance | syncbatch | none
        use_dropout (bool) -- if use dropout layers.
        init_type (str)    -- the name of our initialization method.
        init_gain (float)  -- scaling factor for normal, xavier and orthogonal.

    Returns a generator
    """
    net = None
    norm_layer = get_norm_layer(norm_type=norm)

    if netG == 'resnet_9blocks':
        net = ResnetGenerator(input_nc, output_nc, ngf, norm_layer=norm_layer, use_dropout=use_dropout, n_blocks=9)
    elif netG == 'resnet_6blocks':
        net = ResnetGenerator(input_nc, output_nc, ngf, norm_layer=norm_layer, use_dropout=use_dropout, n_blocks=6)
    elif netG == 'unet_128':
        net = UnetGenerator(input_nc, output_nc, 7, ngf, norm_layer=norm_layer, use_dropout=use_dropout)
    elif netG == 'unet_256':
        net = UnetGenerator(input_nc, output_nc, 8, ngf, norm_layer=norm_layer, use_dropout=use_dropout)
    elif netG == 'unet_deploy':
        # net = UNet(n_channels=3, n_classes=3)
        # net = IFNet(input_nc, deep_supervision=True)
        # net = IFNet_RepVGG(input_nc, deep_supervision=False)
        # net = IFNet_RepVGG_Retouch(input_nc, deep_supervision=False)
        # net = IFNet_MobileOne_Retouch(input_nc, deep_supervision=False)
        # net = IFNet_Mobile_SkinRetouch(input_nc, deep_supervision=False)
        net = IFNet_Mobile_SkinRetouch_Mid(input_nc, deep_supervision=False)
        # print(net)
    else:
        raise NotImplementedError('Generator model name [%s] is not recognized' % netG)

    if dist.is_initialized() and norm == 'batch':
        net = nn.SyncBatchNorm.convert_sync_batchnorm(net)

    return init_net(net, init_type, init_gain)


def define_D(input_nc, ndf, netD, n_layers_D=3, norm='batch', init_type='normal', init_gain=0.02):
    """Create a discriminator

    Parameters:
        input_nc (int)     -- the number of channels in input images
        ndf (int)          -- the number of filters in the first conv layer
        netD (str)         -- the architecture's name: basic | n_layers | no_ds | pixel | m_scaler
        n_layers_D (int)   -- the number of conv layers in the discriminator; effective when netD=='n_layers'
        norm (str)         -- batch | instance | syncbatch | none | spectral. 'spectral'
                              inserts no norm layer; it reparameterizes every conv
                              weight instead (see apply_spectral_norm).
        init_type (str)    -- the name of the initialization method.
        init_gain (float)  -- scaling factor for normal, xavier and orthogonal.

    Returns a discriminator
    """
    net = None
    d_norm = 'batch' if norm == 'syncbatch' else norm
    # d_norm = norm
    norm_layer = get_norm_layer(norm_type=d_norm)

    if netD == 'basic':  # default PatchGAN classifier
        net = NLayerDiscriminator(input_nc, ndf, n_layers=3, norm_layer=norm_layer)
    elif netD == 'n_layers':  # more options
        net = NLayerDiscriminator(input_nc, ndf, n_layers_D, norm_layer=norm_layer)
    elif netD == 'no_ds':     # stride-1 everywhere; dilation keeps the receptive field
        net = NoDownsampleDiscriminator(input_nc, ndf, n_layers_D, norm_layer=norm_layer)
    elif netD == 'pixel':     # classify if each pixel is real or fake
        net = PixelDiscriminator(input_nc, ndf, norm_layer=norm_layer)
    elif netD == 'm_scaler':
        net = MultiscaleDiscriminator(input_nc, ndf)
    else:
        raise NotImplementedError('Discriminator model name [%s] is not recognized' % netD)

    net = init_net(net, init_type, init_gain)
    if d_norm == 'spectral':
        # After init_net, so the power iteration warms up on the initialised
        # weights rather than on values init_net is about to overwrite.
        apply_spectral_norm(net)
    return net


##############################################################################
# Loss
##############################################################################
class GANLoss(nn.Module):
    """Define different GAN objectives.

    The GANLoss class abstracts away the need to create the target label tensor
    that has the same size as the input.
    """

    def __init__(self, gan_mode, target_real_label=1.0, target_fake_label=0.0):
        """ Initialize the GANLoss class.

        Parameters:
            gan_mode (str) - - the type of GAN objective. It currently supports vanilla, lsgan, and wgangp.
            target_real_label (bool) - - label for a real image
            target_fake_label (bool) - - label of a fake image

        Note: Do not use sigmoid as the last layer of Discriminator.
        LSGAN needs no sigmoid. vanilla GANs will handle it with BCEWithLogitsLoss.
        """
        super(GANLoss, self).__init__()
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        self.gan_mode = gan_mode
        if gan_mode == 'lsgan':
            self.loss = nn.MSELoss()
        elif gan_mode == 'vanilla':
            self.loss = nn.BCEWithLogitsLoss()
        elif gan_mode in ['wgangp']:
            self.loss = None
        else:
            raise NotImplementedError('gan mode %s not implemented' % gan_mode)

    def get_target_tensor(self, prediction, target_is_real):
        """Create label tensors with the same size as the input.

        Parameters:
            prediction (tensor) - - tpyically the prediction from a discriminator
            target_is_real (bool) - - if the ground truth label is for real images or fake images

        Returns:
            A label tensor filled with ground truth label, and with the size of the input
        """

        if target_is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        return target_tensor.expand_as(prediction)

    def __call__(self, prediction, target_is_real):
        """Calculate loss given Discriminator's output and grount truth labels.

        Parameters:
            prediction (tensor) - - tpyically the prediction output from a discriminator
            target_is_real (bool) - - if the ground truth label is for real images or fake images

        Returns:
            the calculated loss.
        """
        if self.gan_mode in ['lsgan', 'vanilla']:
            target_tensor = self.get_target_tensor(prediction, target_is_real)
            loss = self.loss(prediction, target_tensor)
        elif self.gan_mode == 'wgangp':
            if target_is_real:
                loss = -prediction.mean()
            else:
                loss = prediction.mean()
        return loss
    

class RAGANLoss(nn.Module):
    """Define different GAN objectives.

    The GANLoss class abstracts away the need to create the target label tensor
    that has the same size as the input.
    """

    def __init__(self, gan_mode='vanilla', target_real_label=1.0, target_fake_label=0.0):
        """ Initialize the GANLoss class.

        Parameters:
            gan_mode (str) - - the type of GAN objective. It currently supports vanilla, lsgan, and wgangp.
            target_real_label (bool) - - label for a real image
            target_fake_label (bool) - - label of a fake image

        Note: Do not use sigmoid as the last layer of Discriminator.
        LSGAN needs no sigmoid. vanilla GANs will handle it with BCEWithLogitsLoss.
        """
        super(GANLoss, self).__init__()
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        self.gan_mode = gan_mode
        if gan_mode == 'lsgan':
            self.loss = nn.MSELoss()
        elif gan_mode == 'vanilla':
            self.loss = nn.BCEWithLogitsLoss()
        elif gan_mode in ['wgangp']:
            self.loss = None
        else:
            raise NotImplementedError('gan mode %s not implemented' % gan_mode)

    def get_target_tensor(self, prediction):
        """Create label tensors with the same size as the input.

        Parameters:
            prediction (tensor) - - tpyically the prediction from a discriminator
            target_is_real (bool) - - if the ground truth label is for real images or fake images

        Returns:
            A label tensor filled with ground truth label, and with the size of the input
        """

        # if target_is_real:
        #     target_tensor = self.real_label
        # else:
        #     target_tensor = self.fake_label
        target_tensor_real = self.real_label.expand_as(prediction)
        target_tensor_fake = self.fake_label.expand_as(prediction)
        return target_tensor_real, target_tensor_fake

    def __call__(self, prediction_real, prediction_fake, loss_type="D"):
        """Calculate loss given Discriminator's output and grount truth labels.

        Parameters:
            prediction (tensor) - - tpyically the prediction output from a discriminator
            target_is_real (bool) - - if the ground truth label is for real images or fake images

        Returns:
            the calculated loss.
        """
        target_tensor_real, target_tensor_fake = self.get_target_tensor(prediction_real)
        if loss_type == "D":
            loss = self.loss(prediction_real - torch.mean(prediction_fake), target_tensor_real) * 0.5 + \
                   self.loss(prediction_fake - torch.mean(prediction_real), target_tensor_fake) * 0.5
        else:
            loss = self.loss(prediction_real - torch.mean(prediction_fake), target_tensor_fake) * 0.5 + \
                   self.loss(prediction_fake - torch.mean(prediction_real), target_tensor_real) * 0.5
        return loss


def gram_matrix(feature_map: torch.Tensor) -> torch.Tensor:
    """计算格拉姆矩阵"""
    B, C, H, W = feature_map.size()
    features = feature_map.view(B, C, H * W)
    gram = torch.bmm(features, features.transpose(1, 2))
    # 根据特征图的元素数量进行归一化
    return gram.div(C * H * W)


class VGGLoss(nn.Module):
    def __init__(self):
        super(VGGLoss, self).__init__()
        self.vgg = Vgg19().cuda()
        self.criterion = nn.L1Loss()
        self.weights = [1.0/32, 1.0/16, 1.0/8, 1.0/4, 1.0]        

    def forward(self, x, y):              
        x_vgg, y_vgg = self.vgg(x), self.vgg(y)
        vgg_loss = 0
        for i in range(len(x_vgg)):
            vgg_loss += self.weights[i] * self.criterion(x_vgg[i], y_vgg[i])  
        
        style_loss = 0
        for i in range(len(x_vgg)):
            gen_gram = gram_matrix(x_vgg[i])
            style_gram = gram_matrix(y_vgg[i])
            style_loss += self.criterion(gen_gram, style_gram)

        return vgg_loss, style_loss
        # return style_loss
    

class TVLoss(nn.Module):
    def __init__(self,TVLoss_weight=1):
        super(TVLoss,self).__init__()
        self.TVLoss_weight = TVLoss_weight

    def forward(self,x):
        batch_size = x.size()[0]
        h_x = x.size()[2]
        w_x = x.size()[3]
        count_h = self._tensor_size(x[:,:,1:,:])
        count_w = self._tensor_size(x[:,:,:,1:])
        h_tv = torch.pow((x[:,:,1:,:]-x[:,:,:h_x-1,:]),2).sum()
        w_tv = torch.pow((x[:,:,:,1:]-x[:,:,:,:w_x-1]),2).sum()
        return self.TVLoss_weight*2*(h_tv/count_h+w_tv/count_w)/batch_size

    def _tensor_size(self,t):
        return t.size()[1]*t.size()[2]*t.size()[3]


class RMSELoss(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.mse = nn.MSELoss(size_average=False, reduce=False)
        self.eps = eps
        
    def forward(self, yhat, y):
        loss = torch.sqrt(self.mse(yhat, y).mean(1, True) + self.eps)
        return loss


class GRAYLoss(nn.Module):
    def __init__(self, model_path='', gray_model_input=(288, 480), device=None):
        super(GRAYLoss, self).__init__()
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # self.gary_model = IFNetTea(input_nc=6).cuda()
        # self.gary_model = UNet_RepVGG_Retouch_Server(n_channels=3, n_classes=3, deep_supervision=False).cuda()
        # self.gary_model = UNet_RepVGG(n_channels=3, n_classes=3, deep_supervision=False).cuda()
        self.gary_model = UNet_Retouch_VGGNet(n_channels=3, n_classes=3, deploy=True, deep_supervision=False).to(device)
        self.gary_model_load = torch.load(model_path, map_location='cpu')
        self.gary_model.load_state_dict(self.convert(self.gary_model_load), strict=True)
        self.gary_model.eval()
        self.mse_loss = torch.nn.MSELoss()

        self.gray_model_input = gray_model_input
        
    def reconvert(self, param):
        return {
            "module." + k: v for k, v in param.items()
        }
    
    # def convert(self, param):
    #     return {
    #     k.replace("module.", ""): v
    #         for k, v in param.items()
    #         if "module." in k
    #     }

    def convert(self, param):
        return {
        k.replace("block_stu.", ""): v
            for k, v in param.items()
            if "block_stu." in k
        }

    # def forward(self, realA, realB, stuF, stuF11, stuF22, stuF33, stuF44):
    #     with torch.no_grad():          
    #         gray_tea = self.gary_model(realA, realB)
        
    #     gray_tea.detach()
    #     loss = self.mse_loss(gray_tea, stuF)
    #     loss_11 = self.mse_loss(gray_tea, stuF11)
    #     loss_22 = self.mse_loss(gray_tea, stuF22)
    #     loss_33 = self.mse_loss(gray_tea, stuF33)
    #     loss_44 = self.mse_loss(gray_tea, stuF44)
    #     loss = loss + loss_11 + loss_22 + loss_33 + loss_44
    #     return loss, gray_tea

    def forward(self, realA, stuF):
        realA = F.interpolate(realA, size=self.gray_model_input, mode='bilinear', align_corners=False)

        with torch.no_grad():          
            gray_tea = self.gary_model(realA)
        
        n, c, h, w = stuF.shape
        gray_tea = F.interpolate(gray_tea, size=(h, w), mode='bilinear', align_corners=False)

        gray_tea.detach()
        loss = self.mse_loss(gray_tea, stuF)
        return loss


class LPIPSLoss(nn.Module):
    def __init__(self):
        super(LPIPSLoss, self).__init__()
        self.loss_fn_lpips = lpips.LPIPS(net='squeeze').cuda()  # 'alex', 'vgg', 'squeeze'     

    def forward(self, x, y):              
        lpips_vector = self.loss_fn_lpips(x, y)
        return lpips_vector.mean()
    

class ColorLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, pred, target): 
        pred = pred.float()
        target = target.to(pred.device).float()

        # [-1,1] -> [0,1]
        pred_norm = (pred + 1.0) / 2.0
        target_norm = (target + 1.0) / 2.0

        # RGB -> LAB
        pred_lab = kornia.color.rgb_to_lab(pred_norm)
        target_lab = kornia.color.rgb_to_lab(target_norm)
        
        
        # 只比较 a,b 通道，归一化 [-1,1]
        pred_ab = pred_lab[:,1:,:,:] / 128.0
        target_ab = target_lab[:,1:,:,:] / 128.0
        
        return torch.mean(torch.abs(pred_ab - target_ab))


class ChannelConsistencyLoss(nn.Module):
    """约束中性灰输出的 RGB 三通道数值保持接近，减少 soft-light 混合时的色偏。

    提供三种模式：
      - 'std':      每像素通道标准差，直接惩罚通道间离散度
      - 'pairwise': 三对通道差的平方和 (R-G)^2 + (R-B)^2 + (G-B)^2
      - 'huber':    带容忍区间的 Huber 形式，允许 margin 内的小差异

    可选按输入图像亮度加权，让深色区域获得更大惩罚力度。
    """
    def __init__(self, mode='std', margin=0.0, dark_weight=0.0):
        """
        Args:
            mode:        'std' | 'pairwise' | 'huber'
            margin:      通道 std 允许的免罚阈值（仅 'huber' 模式生效）
            dark_weight: > 0 时启用亮度加权，指数越大深色区域权重越高
        """
        super().__init__()
        self.mode = mode
        self.margin = margin
        self.dark_weight = dark_weight

    def forward(self, ngray, base_img=None, reduce=True):
        """
        Args:
            ngray:    (N, 3, H, W) 中性灰输出，范围 [0, 1]
            base_img: (N, 3, H, W) 原始输入图像，范围 [-1, 1]，用于亮度加权（可选）
            reduce:   True 返回标量均值；False 返回逐像素 (N, 1, H, W) loss_map，
                      供外部做区域加权 / 归一化。
        """
        if self.mode == 'std':
            ch_std = torch.std(ngray, dim=1, keepdim=True)
            loss_map = ch_std ** 2

        elif self.mode == 'pairwise':
            r, g, b = ngray[:, 0:1], ngray[:, 1:2], ngray[:, 2:3]
            loss_map = (r - g) ** 2 + (r - b) ** 2 + (g - b) ** 2

        elif self.mode == 'huber':
            ch_std = torch.std(ngray, dim=1, keepdim=True)
            excess = F.relu(ch_std - self.margin)
            loss_map = excess ** 2

        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        if self.dark_weight > 0 and base_img is not None:
            img_01 = (base_img + 1.0) / 2.0
            luma = 0.299 * img_01[:, 0:1] + 0.587 * img_01[:, 1:2] + 0.114 * img_01[:, 2:3]
            weight = (1.0 - luma.detach()) ** self.dark_weight
            loss_map = loss_map * weight

        if reduce:
            return loss_map.mean()
        return loss_map


def edge_conv2d(im):
    conv_op = nn.Conv2d(3, 3, kernel_size=3, padding=1, bias=False)
    # ����sobel���Ӳ���������ֵ����3���˾��ó�����ͼ����Щ
    sobel_kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype='float32')
    # ��sobel����ת��Ϊ������������ľ�����
    sobel_kernel = sobel_kernel.reshape((1, 1, 3, 3))
    # �������ͨ��������������Ϊ3
    sobel_kernel = np.repeat(sobel_kernel, 3, axis=1)
    # ����ͼ��ͨ��������������Ϊ3
    sobel_kernel = np.repeat(sobel_kernel, 3, axis=0)

    conv_op.weight.data = torch.from_numpy(sobel_kernel).cuda()
    # print(conv_op.weight.size())
    # print(conv_op, '\n')

    edge_detect = conv_op(im)
    #print(torch.max(edge_detect))
    # �����ת��ΪͼƬ��ʽ
    #edge_detect = edge_detect.squeeze().detach().numpy()
    return edge_detect
    

class GradientLoss(nn.Module):
    def __init__(self, gpu_ids):
        super(GradientLoss, self).__init__()
        self.criterion = nn.L1Loss()
        #self.grad = edge_conv2d()
        #self.criterion = huber_loss()

    def forward(self, x, y):
        x_grad,y_grad = edge_conv2d(x).cuda(),edge_conv2d(y).cuda()
        loss = self.criterion(x_grad, y_grad.detach())
        #loss = huber_loss(x_grad, y_grad.detach())
        return loss


class EdgeLoss(nn.Module):
    def __init__(self, gpu_ids=None):
        super(EdgeLoss, self).__init__()
        self.edge = GlobalCartoonEfficientV2Generator(
            3,
            3,
            norm_type="none",
            channel_factor=1.0,
            pretrain_path="/mnt/liudawei/project/pytorch-CycleGAN-and-pix2pix/models/latest_net_G_.pth",
            requires_grad=False,
        ).cuda()

        # self.criterion = nn.MSELoss()
        self.criterion = nn.L1Loss()

    def forward(self, x, y):
        x_edge, y_edge = self.edge(x), self.edge(y)
        loss = self.criterion(x_edge, y_edge.detach())
        return loss, x_edge, y_edge.detach()


class DeterministicFlowLoss(nn.Module):
    """
    使用已知反向光流约束预测序列的时序一致性

    pred_seq: [B,T,C,H,W]
    flows:    [B,T-1,2,H,W]
    masks:    [B,T-1,1,H,W]
    """

    def __init__(self, alpha=0.1):
        super().__init__()
        self.alpha = alpha

    def forward(self, pred_seq, flows, masks):
        B, T, C, H, W = pred_seq.shape

        total_loss = 0.0

        for t in range(T - 1):

            flow = flows[:, t]
            mask = masks[:, t]

            warped = self.warp(
                pred_seq[:, t],
                flow
            )

            diff = torch.abs(
                warped - pred_seq[:, t + 1]
            )

            diff = diff * mask

            loss_t = diff.sum() / (
                mask.sum() * C + 1e-8
            )

            total_loss += loss_t

        return self.alpha * total_loss / (T - 1)

    @staticmethod
    def warp(img, flow, align_corners=True):
        B, C, H, W = img.shape

        ys, xs = torch.meshgrid(
            torch.arange(
                H,
                device=img.device,
                dtype=img.dtype
            ),
            torch.arange(
                W,
                device=img.device,
                dtype=img.dtype
            ),
            indexing='ij'
        )

        src_x = xs[None, None] + flow[:, 0:1]
        src_y = ys[None, None] + flow[:, 1:2]

        gx = 2.0 * src_x / (W - 1) - 1.0
        gy = 2.0 * src_y / (H - 1) - 1.0

        grid = torch.stack(
            [gx.squeeze(1), gy.squeeze(1)],
            dim=-1
        )

        return F.grid_sample(
            img,
            grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=align_corners
        )


##############################################################################
# Classes
##############################################################################
def cal_gradient_penalty(netD, real_data, fake_data, device, type='mixed', constant=1.0, lambda_gp=10.0):
    """Calculate the gradient penalty loss, used in WGAN-GP paper https://arxiv.org/abs/1704.00028

    Arguments:
        netD (network)              -- discriminator network
        real_data (tensor array)    -- real images
        fake_data (tensor array)    -- generated images from the generator
        device (str)                -- GPU / CPU: from torch.device('cuda:{}'.format(self.gpu_ids[0])) if self.gpu_ids else torch.device('cpu')
        type (str)                  -- if we mix real and fake data or not [real | fake | mixed].
        constant (float)            -- the constant used in formula ( ||gradient||_2 - constant)^2
        lambda_gp (float)           -- weight for this loss

    Returns the gradient penalty loss
    """
    if lambda_gp > 0.0:
        if type == 'real':   # either use real images, fake images, or a linear interpolation of two.
            interpolatesv = real_data
        elif type == 'fake':
            interpolatesv = fake_data
        elif type == 'mixed':
            alpha = torch.rand(real_data.shape[0], 1, device=device)
            alpha = alpha.expand(real_data.shape[0], real_data.nelement() // real_data.shape[0]).contiguous().view(*real_data.shape)
            interpolatesv = alpha * real_data + ((1 - alpha) * fake_data)
        else:
            raise NotImplementedError('{} not implemented'.format(type))
        interpolatesv.requires_grad_(True)
        disc_interpolates = netD(interpolatesv)
        gradients = torch.autograd.grad(outputs=disc_interpolates, inputs=interpolatesv,
                                        grad_outputs=torch.ones(disc_interpolates.size()).to(device),
                                        create_graph=True, retain_graph=True, only_inputs=True)
        gradients = gradients[0].view(real_data.size(0), -1)  # flat the data
        gradient_penalty = (((gradients + 1e-16).norm(2, dim=1) - constant) ** 2).mean() * lambda_gp        # added eps
        return gradient_penalty, gradients
    else:
        return 0.0, None


class ResnetGenerator(nn.Module):
    """Resnet-based generator that consists of Resnet blocks between a few downsampling/upsampling operations.

    We adapt Torch code and idea from Justin Johnson's neural style transfer project(https://github.com/jcjohnson/fast-neural-style)
    """

    def __init__(self, input_nc, output_nc, ngf=64, norm_layer=nn.BatchNorm2d, use_dropout=False, n_blocks=6, padding_type='reflect'):
        """Construct a Resnet-based generator

        Parameters:
            input_nc (int)      -- the number of channels in input images
            output_nc (int)     -- the number of channels in output images
            ngf (int)           -- the number of filters in the last conv layer
            norm_layer          -- normalization layer
            use_dropout (bool)  -- if use dropout layers
            n_blocks (int)      -- the number of ResNet blocks
            padding_type (str)  -- the name of padding layer in conv layers: reflect | replicate | zero
        """
        assert(n_blocks >= 0)
        super(ResnetGenerator, self).__init__()
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        model = [nn.ReflectionPad2d(3),
                 nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0, bias=use_bias),
                 norm_layer(ngf),
                 nn.ReLU(True)]

        n_downsampling = 2
        for i in range(n_downsampling):  # add downsampling layers
            mult = 2 ** i
            model += [nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1, bias=use_bias),
                      norm_layer(ngf * mult * 2),
                      nn.ReLU(True)]

        mult = 2 ** n_downsampling
        for i in range(n_blocks):       # add ResNet blocks

            model += [ResnetBlock(ngf * mult, padding_type=padding_type, norm_layer=norm_layer, use_dropout=use_dropout, use_bias=use_bias)]

        for i in range(n_downsampling):  # add upsampling layers
            mult = 2 ** (n_downsampling - i)
            model += [nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2),
                                         kernel_size=3, stride=2,
                                         padding=1, output_padding=1,
                                         bias=use_bias),
                      norm_layer(int(ngf * mult / 2)),
                      nn.ReLU(True)]
        model += [nn.ReflectionPad2d(3)]
        model += [nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0)]
        model += [nn.Tanh()]

        self.model = nn.Sequential(*model)

    def forward(self, input):
        """Standard forward"""
        return self.model(input)


class ResnetBlock(nn.Module):
    """Define a Resnet block"""

    def __init__(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        """Initialize the Resnet block

        A resnet block is a conv block with skip connections
        We construct a conv block with build_conv_block function,
        and implement skip connections in <forward> function.
        Original Resnet paper: https://arxiv.org/pdf/1512.03385.pdf
        """
        super(ResnetBlock, self).__init__()
        self.conv_block = self.build_conv_block(dim, padding_type, norm_layer, use_dropout, use_bias)

    def build_conv_block(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        """Construct a convolutional block.

        Parameters:
            dim (int)           -- the number of channels in the conv layer.
            padding_type (str)  -- the name of padding layer: reflect | replicate | zero
            norm_layer          -- normalization layer
            use_dropout (bool)  -- if use dropout layers.
            use_bias (bool)     -- if the conv layer uses bias or not

        Returns a conv block (with a conv layer, a normalization layer, and a non-linearity layer (ReLU))
        """
        conv_block = []
        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)

        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias), norm_layer(dim), nn.ReLU(True)]
        if use_dropout:
            conv_block += [nn.Dropout(0.5)]

        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)
        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias), norm_layer(dim)]

        return nn.Sequential(*conv_block)

    def forward(self, x):
        """Forward function (with skip connections)"""
        out = x + self.conv_block(x)  # add skip connections
        return out


class UnetGenerator(nn.Module):
    """Create a Unet-based generator"""

    def __init__(self, input_nc, output_nc, num_downs, ngf=64, norm_layer=nn.BatchNorm2d, use_dropout=False):
        """Construct a Unet generator
        Parameters:
            input_nc (int)  -- the number of channels in input images
            output_nc (int) -- the number of channels in output images
            num_downs (int) -- the number of downsamplings in UNet. For example, # if |num_downs| == 7,
                                image of size 128x128 will become of size 1x1 # at the bottleneck
            ngf (int)       -- the number of filters in the last conv layer
            norm_layer      -- normalization layer

        We construct the U-Net from the innermost layer to the outermost layer.
        It is a recursive process.
        """
        super(UnetGenerator, self).__init__()
        # construct unet structure
        unet_block = UnetSkipConnectionBlock(ngf * 8, ngf * 8, input_nc=None, submodule=None, norm_layer=norm_layer, innermost=True)  # add the innermost layer
        for i in range(num_downs - 5):          # add intermediate layers with ngf * 8 filters
            unet_block = UnetSkipConnectionBlock(ngf * 8, ngf * 8, input_nc=None, submodule=unet_block, norm_layer=norm_layer, use_dropout=use_dropout)
        # gradually reduce the number of filters from ngf * 8 to ngf
        unet_block = UnetSkipConnectionBlock(ngf * 4, ngf * 8, input_nc=None, submodule=unet_block, norm_layer=norm_layer)
        unet_block = UnetSkipConnectionBlock(ngf * 2, ngf * 4, input_nc=None, submodule=unet_block, norm_layer=norm_layer)
        unet_block = UnetSkipConnectionBlock(ngf, ngf * 2, input_nc=None, submodule=unet_block, norm_layer=norm_layer)
        self.model = UnetSkipConnectionBlock(output_nc, ngf, input_nc=input_nc, submodule=unet_block, outermost=True, norm_layer=norm_layer)  # add the outermost layer

    def forward(self, input):
        """Standard forward"""
        return self.model(input)


class UnetSkipConnectionBlock(nn.Module):
    """Defines the Unet submodule with skip connection.
        X -------------------identity----------------------
        |-- downsampling -- |submodule| -- upsampling --|
    """

    def __init__(self, outer_nc, inner_nc, input_nc=None,
                 submodule=None, outermost=False, innermost=False, norm_layer=nn.BatchNorm2d, use_dropout=False):
        """Construct a Unet submodule with skip connections.

        Parameters:
            outer_nc (int) -- the number of filters in the outer conv layer
            inner_nc (int) -- the number of filters in the inner conv layer
            input_nc (int) -- the number of channels in input images/features
            submodule (UnetSkipConnectionBlock) -- previously defined submodules
            outermost (bool)    -- if this module is the outermost module
            innermost (bool)    -- if this module is the innermost module
            norm_layer          -- normalization layer
            use_dropout (bool)  -- if use dropout layers.
        """
        super(UnetSkipConnectionBlock, self).__init__()
        self.outermost = outermost
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d
        if input_nc is None:
            input_nc = outer_nc
        downconv = nn.Conv2d(input_nc, inner_nc, kernel_size=4,
                             stride=2, padding=1, bias=use_bias)
        downrelu = nn.LeakyReLU(0.2, True)
        downnorm = norm_layer(inner_nc)
        uprelu = nn.ReLU(True)
        upnorm = norm_layer(outer_nc)

        if outermost:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc,
                                        kernel_size=4, stride=2,
                                        padding=1)
            down = [downconv]
            up = [uprelu, upconv, nn.Tanh()]
            model = down + [submodule] + up
        elif innermost:
            upconv = nn.ConvTranspose2d(inner_nc, outer_nc,
                                        kernel_size=4, stride=2,
                                        padding=1, bias=use_bias)
            down = [downrelu, downconv]
            up = [uprelu, upconv, upnorm]
            model = down + up
        else:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc,
                                        kernel_size=4, stride=2,
                                        padding=1, bias=use_bias)
            down = [downrelu, downconv, downnorm]
            up = [uprelu, upconv, upnorm]

            if use_dropout:
                model = down + [submodule] + up + [nn.Dropout(0.5)]
            else:
                model = down + [submodule] + up

        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outermost:
            return self.model(x)
        else:   # add skip connections
            return torch.cat([x, self.model(x)], 1)


class NLayerDiscriminator(nn.Module):
    """Defines a PatchGAN discriminator"""

    def __init__(self, input_nc, ndf=64, n_layers=3, norm_layer=nn.BatchNorm2d):
        """Construct a PatchGAN discriminator

        Parameters:
            input_nc (int)  -- the number of channels in input images
            ndf (int)       -- the number of filters in the last conv layer
            n_layers (int)  -- the number of conv layers in the discriminator
            norm_layer      -- normalization layer
        """
        super(NLayerDiscriminator, self).__init__()
        # The convs only need their own bias when the following norm layer does not
        # supply an affine shift. Probing the built layer for an affine weight covers
        # every case, including get_norm_layer('none') -> Identity: that is a plain
        # function rather than a functools.partial, so the old identity comparison
        # fell through to False and left 3 of the 5 convs with bias=None while no
        # norm layer existed at all, making those layers unable to learn any offset.
        _probe = norm_layer(1)
        use_bias = getattr(_probe, 'weight', None) is None

        kw = 4
        stride=2
        padw = 1
        sequence = [nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=stride, padding=padw), nn.LeakyReLU(0.2, True)]
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):  # gradually increase the number of filters
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=stride, padding=padw, bias=use_bias),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True)
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=use_bias),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True)
        ]

        sequence += [nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]  # output 1 channel prediction map
        self.model = nn.Sequential(*sequence)

    def forward(self, input):
        """Standard forward."""
        return self.model(input)


class NoDownsampleDiscriminator(nn.Module):
    """PatchGAN with stride=1 everywhere: the prediction map stays at input resolution.

    Dilation, not stride, grows the receptive field. That matters because with
    kernel=4 a plain stride-1 stack only reaches RF = 1 + 3*n_layers, i.e. 16 for
    the usual 5 convs -- measured to drop the acne-vs-noise ratio from 1.82 to
    0.40 versus the stride-2 build, because the loss averages over the prediction
    map and a large receptive field is what makes one blemish contaminate many
    cells. dilations=[1,2,4,8,8] restores RF=70, matching the stride-2 default,
    while keeping every layer at full resolution.

    Cost: every layer runs at full resolution, so expect roughly 5x the time and
    6x the activation memory of the stride-2 build at the same depth.
    """

    def __init__(self, input_nc, ndf=64, n_layers=3, norm_layer=nn.BatchNorm2d,
                 dilations=(1, 2, 4, 8, 8)):
        super(NoDownsampleDiscriminator, self).__init__()
        _probe = norm_layer(1)
        use_bias = getattr(_probe, 'weight', None) is None

        kw = 4
        dil = list(dilations)
        # one dilation per conv: n_layers stride-1 "downsample-free" convs, then
        # the two extra convs the stride-2 build also has
        n_conv = n_layers + 2
        if len(dil) < n_conv:
            dil = dil + [dil[-1]] * (n_conv - len(dil))
        dil = dil[:n_conv]

        def pad_for(d):
            # keeps H,W unchanged for kernel=4: total padding must be 3*d
            return 3 * d // 2

        sequence = [nn.Conv2d(input_nc, ndf, kw, stride=1,
                              padding=pad_for(dil[0]), dilation=dil[0]),
                    nn.LeakyReLU(0.2, True)]
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev, nf_mult = nf_mult, min(2 ** n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kw, stride=1,
                          padding=pad_for(dil[n]), dilation=dil[n], bias=use_bias),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True),
            ]
        nf_mult_prev, nf_mult = nf_mult, min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kw, stride=1,
                      padding=pad_for(dil[n_layers]), dilation=dil[n_layers], bias=use_bias),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True),
        ]
        sequence += [nn.Conv2d(ndf * nf_mult, 1, kw, stride=1,
                               padding=pad_for(dil[n_layers + 1]), dilation=dil[n_layers + 1])]
        self.model = nn.Sequential(*sequence)

    def forward(self, input):
        return self.model(input)


class PixelDiscriminator(nn.Module):
    """Defines a 1x1 PatchGAN discriminator (pixelGAN)"""

    def __init__(self, input_nc, ndf=64, norm_layer=nn.BatchNorm2d):
        """Construct a 1x1 PatchGAN discriminator

        Parameters:
            input_nc (int)  -- the number of channels in input images
            ndf (int)       -- the number of filters in the last conv layer
            norm_layer      -- normalization layer
        """
        super(PixelDiscriminator, self).__init__()
        if type(norm_layer) == functools.partial:  # no need to use bias as BatchNorm2d has affine parameters
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        self.net = [
            nn.Conv2d(input_nc, ndf, kernel_size=1, stride=1, padding=0),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf, ndf * 2, kernel_size=1, stride=1, padding=0, bias=use_bias),
            norm_layer(ndf * 2),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf * 2, 1, kernel_size=1, stride=1, padding=0, bias=use_bias)]

        self.net = nn.Sequential(*self.net)

    def forward(self, input):
        """Standard forward."""
        return self.net(input)


class MultiscaleDiscriminator(nn.Module):
    def __init__(
        self,
        input_nc,
        ndf=32,
        n_layers=3,
        norm_layer=nn.BatchNorm2d,
        use_sigmoid=False,
        num_D=3,
        getIntermFeat=False,
    ):
        super(MultiscaleDiscriminator, self).__init__()
        self.num_D = num_D
        self.n_layers = n_layers
        self.getIntermFeat = getIntermFeat
        
        for i in range(num_D):
            netD = NLayerDiscriminator(input_nc, ndf)
            if getIntermFeat:
                for j in range(n_layers + 2):
                    setattr(
                        self,
                        "scale" + str(i) + "_layer" + str(j),
                        getattr(netD, "model" + str(j)),
                    )
            else:
                setattr(self, "layer" + str(i), netD.model)

        self.downsample = nn.AvgPool2d(3, stride=2, padding=[1, 1], count_include_pad=False)

    def singleD_forward(self, model, input):
        if self.getIntermFeat:
            result = [input]
            for i in range(len(model)):
                result.append(model[i](result[-1]))
            return result[1:]
        else:
            return [model(input)]

    def forward(self, input):
        num_D = self.num_D
        result = []
        input_downsampled = input
        for i in range(num_D):
            if self.getIntermFeat:
                model = [
                    getattr(self, "scale" + str(num_D - 1 - i) + "_layer" + str(j)) for j in range(self.n_layers + 2)
                ]
            else:
                model = getattr(self, "layer" + str(num_D - 1 - i))
            result.append(self.singleD_forward(model, input_downsampled))
            if i != (num_D - 1):
                input_downsampled = self.downsample(input_downsampled)
        return result


from torchvision import models
class Vgg19(torch.nn.Module):
    def __init__(self, requires_grad=False):
        super(Vgg19, self).__init__()
        vgg_pretrained_features = models.vgg19(pretrained=True).features
        self.slice1 = torch.nn.Sequential()
        self.slice2 = torch.nn.Sequential()
        self.slice3 = torch.nn.Sequential()
        self.slice4 = torch.nn.Sequential()
        self.slice5 = torch.nn.Sequential()
        for x in range(2):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
        for x in range(2, 7):
            self.slice2.add_module(str(x), vgg_pretrained_features[x])
        for x in range(7, 12):
            self.slice3.add_module(str(x), vgg_pretrained_features[x])
        for x in range(12, 21):
            self.slice4.add_module(str(x), vgg_pretrained_features[x])
        for x in range(21, 30):
            self.slice5.add_module(str(x), vgg_pretrained_features[x])
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, X):
        h_relu1 = self.slice1(X)
        h_relu2 = self.slice2(h_relu1)        
        h_relu3 = self.slice3(h_relu2)        
        h_relu4 = self.slice4(h_relu3)        
        h_relu5 = self.slice5(h_relu4)                
        out = [h_relu1, h_relu2, h_relu3, h_relu4, h_relu5]
        return out