import os
import torch
import torch.distributed as dist
from pathlib import Path
from collections import OrderedDict
from abc import ABC, abstractmethod
from . import networks


class BaseModel(ABC):
    """This class is an abstract base class (ABC) for models.
    To create a subclass, you need to implement the following five functions:
        -- <__init__>:                      initialize the class; first call BaseModel.__init__(self, opt).
        -- <set_input>:                     unpack data from dataset and apply preprocessing.
        -- <forward>:                       produce intermediate results.
        -- <optimize_parameters>:           calculate losses, gradients, and update network weights.
        -- <modify_commandline_options>:    (optionally) add model-specific options and set default options.
    """

    def __init__(self, opt):
        """Initialize the BaseModel class.

        Parameters:
            opt (Option class)-- stores all the experiment flags; needs to be a subclass of BaseOptions

        When creating your custom class, you need to implement your own initialization.
        In this function, you should first call <BaseModel.__init__(self, opt)>
        Then, you need to define four lists:
            -- self.loss_names (str list):          specify the training losses that you want to plot and save.
            -- self.model_names (str list):         define networks used in our training.
            -- self.visual_names (str list):        specify the images that you want to display and save.
            -- self.optimizers (optimizer list):    define and initialize optimizers. You can define one optimizer for each network. If two networks are updated at the same time, you can use itertools.chain to group them. See cycle_gan_model.py for an example.
        """
        self.opt = opt
        self.isTrain = opt.isTrain
        self.device = opt.device
        self.save_dir = Path(opt.checkpoints_dir) / opt.name  # save all the checkpoints to save_dir
        if opt.preprocess != 'scale_width':  # with [scale_width], input images might have different sizes, which hurts the performance of cudnn.benchmark.
            torch.backends.cudnn.benchmark = True
        self.loss_names = []
        self.model_names = []
        self.visual_names = []
        self.optimizers = []
        self.image_paths = []
        self.metric = 0  # used for learning rate policy 'plateau'
        self.ddp_find_unused_parameters = True  # subclasses may set False if their forward pass always uses every parameter

    @staticmethod
    def modify_commandline_options(parser, is_train):
        """Add new model-specific options, and rewrite default values for existing options.

        Parameters:
            parser          -- original option parser
            is_train (bool) -- whether training phase or test phase. You can use this flag to add training-specific or test-specific options.

        Returns:
            the modified parser.
        """
        return parser

    @abstractmethod
    def set_input(self, input):
        """Unpack input data from the dataloader and perform necessary pre-processing steps.

        Parameters:
            input (dict): includes the data itself and its metadata information.
        """
        pass

    @abstractmethod
    def forward(self):
        """Run forward pass; called by both functions <optimize_parameters> and <test>."""
        pass

    @abstractmethod
    def optimize_parameters(self):
        """Calculate losses, gradients, and update network weights; called in every training iteration"""
        pass

    def setup(self, opt):
        """Load and print networks; create schedulers; wrap with DDP if distributed.

        Parameters:
            opt (Option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        if self.isTrain and opt.continue_train and opt.pretrained_model:
            raise ValueError('--continue_train and --pretrained_model cannot be used together')

        if self.isTrain and opt.pretrained_model:
            self.load_pretrained_networks(opt.pretrained_model, opt.pretrained_epoch)
        elif not self.isTrain or opt.continue_train:
            load_suffix = 'iter_%d' % opt.load_iter if opt.load_iter > 0 else opt.epoch
            self.load_networks(load_suffix)

        if dist.is_initialized():
            for name in self.model_names:
                if isinstance(name, str):
                    net = getattr(self, 'net' + name)
                    net = torch.nn.parallel.DistributedDataParallel(
                        net, device_ids=[self.device.index],
                        broadcast_buffers=False,
                        find_unused_parameters=self.ddp_find_unused_parameters,
                    )
                    setattr(self, 'net' + name, net)
            dist.barrier()

        self.print_networks(opt.verbose)

        if self.isTrain:
            self.schedulers = [networks.get_scheduler(optimizer, opt) for optimizer in self.optimizers]

    def eval(self):
        """Make models eval mode during test time"""
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, 'net' + name)
                net.eval()

    def test(self):
        """Forward function used in test time.

        This function wraps <forward> function in no_grad() so we don't save intermediate steps for backprop
        It also calls <compute_visuals> to produce additional visualization results
        """
        with torch.no_grad():
            self.forward()
            self.compute_visuals()

    def compute_visuals(self):
        """Calculate additional output images for HTML visualization"""
        pass

    def get_image_paths(self):
        """ Return image paths that are used to load current data"""
        return self.image_paths

    def update_learning_rate(self):
        """Update learning rates for all the networks; called at the end of every epoch"""
        old_lr = self.optimizers[0].param_groups[0]['lr']
        for scheduler in self.schedulers:
            if self.opt.lr_policy == 'plateau':
                scheduler.step(self.metric)
            else:
                scheduler.step()

        lr = self.optimizers[0].param_groups[0]['lr']
        if not dist.is_initialized() or dist.get_rank() == 0:
            print('learning rate %.7f -> %.7f' % (old_lr, lr))

    def get_current_visuals(self):
        """Return visualization images. train.py will save these images to a HTML"""
        visual_ret = OrderedDict()
        for name in self.visual_names:
            if isinstance(name, str):
                visual_ret[name] = getattr(self, name)
        return visual_ret

    def get_current_losses(self):
        """Return traning losses / errors. train.py will print out these errors on console, and save them to a file"""
        errors_ret = OrderedDict()
        for name in self.loss_names:
            if isinstance(name, str):
                errors_ret[name] = float(getattr(self, 'loss_' + name))  # float(...) works for both scalar tensor and float number
        return errors_ret

    def save_networks(self, epoch):
        """Save all the networks to the disk, unwrapping DDP first.

        Parameters:
            epoch (int) -- current epoch; used in the file name '%s_net_%s.pth' % (epoch, name)
        """
        for name in self.model_names:
            if isinstance(name, str):
                save_filename = '%s_net_%s.pth' % (epoch, name)
                save_path = self.save_dir / save_filename
                net = getattr(self, 'net' + name)

                model_to_save = net.module if hasattr(net, 'module') else net
                if hasattr(model_to_save, '_orig_mod'):
                    model_to_save = model_to_save._orig_mod

                torch.save(model_to_save.state_dict(), save_path)

    def __patch_instance_norm_state_dict(self, state_dict, module, keys, i=0):
        """Fix InstanceNorm checkpoints incompatibility (prior to 0.4)"""
        key = keys[i]
        if i + 1 == len(keys):  # at the end, pointing to a parameter/buffer
            if module.__class__.__name__.startswith('InstanceNorm') and \
                    (key == 'running_mean' or key == 'running_var'):
                if getattr(module, key) is None:
                    state_dict.pop('.'.join(keys))
            if module.__class__.__name__.startswith('InstanceNorm') and \
               (key == 'num_batches_tracked'):
                state_dict.pop('.'.join(keys))
        else:
            self.__patch_instance_norm_state_dict(state_dict, getattr(module, key), keys, i + 1)

    def load_networks(self, epoch):
        """Load all the networks from the disk. Handles DDP unwrapping.

        Parameters:
            epoch (int) -- current epoch; used in the file name '%s_net_%s.pth' % (epoch, name)
        """
        for name in self.model_names:
            if isinstance(name, str):
                load_filename = '%s_net_%s.pth' % (epoch, name)
                load_path = self.save_dir / load_filename
                net = getattr(self, 'net' + name)
                if isinstance(net, torch.nn.parallel.DistributedDataParallel):
                    net = net.module
                elif isinstance(net, torch.nn.DataParallel):
                    net = net.module
                print('loading the model from %s' % load_path)
                state_dict = torch.load(load_path, map_location=str(self.device))
                if hasattr(state_dict, '_metadata'):
                    del state_dict._metadata

                for key in list(state_dict.keys()):
                    self.__patch_instance_norm_state_dict(state_dict, net, key.split('.'))
                net.load_state_dict(state_dict)

        if dist.is_initialized():
            dist.barrier()

    def load_pretrained_networks(self, pretrained_model, epoch='latest'):
        """Initialize weights from a checkpoint file or directory, without optimizer state."""
        pretrained_path = Path(pretrained_model).expanduser()
        if not pretrained_path.exists():
            raise FileNotFoundError('pretrained model does not exist: %s' % pretrained_path)

        if pretrained_path.is_file():
            marker = '_net_'
            if marker not in pretrained_path.stem:
                if len(self.model_names) != 1:
                    raise ValueError('cannot determine target network from %s; use a name like latest_net_G.pth or pass a directory' % pretrained_path)
                checkpoint_paths = [(self.model_names[0], pretrained_path)]
            else:
                network_name = pretrained_path.stem.rsplit(marker, 1)[1]
                if network_name not in self.model_names:
                    raise ValueError('checkpoint targets network %s, but this model has networks %s' % (network_name, ', '.join(self.model_names)))
                checkpoint_paths = [(network_name, pretrained_path)]
        elif pretrained_path.is_dir():
            checkpoint_paths = [(name, pretrained_path / ('%s_net_%s.pth' % (epoch, name))) for name in self.model_names]
            checkpoint_paths = [(name, path) for name, path in checkpoint_paths if path.is_file()]
            if not checkpoint_paths:
                raise FileNotFoundError('no %s_net_<network>.pth checkpoints found in %s' % (epoch, pretrained_path))
        else:
            raise ValueError('pretrained model must be a .pth file or directory: %s' % pretrained_path)

        for name, load_path in checkpoint_paths:
            net = getattr(self, 'net' + name)
            if isinstance(net, (torch.nn.parallel.DistributedDataParallel, torch.nn.DataParallel)):
                net = net.module
            print('loading pretrained network %s from %s' % (name, load_path))
            state_dict = torch.load(load_path, map_location=str(self.device))
            if not isinstance(state_dict, dict):
                raise TypeError('checkpoint must contain a state dict: %s' % load_path)
            if 'state_dict' in state_dict and isinstance(state_dict['state_dict'], dict):
                state_dict = state_dict['state_dict']
            if state_dict and all(key.startswith('module.') for key in state_dict):
                state_dict = {key[len('module.'):]: value for key, value in state_dict.items()}
            if hasattr(state_dict, '_metadata'):
                del state_dict._metadata
            for key in list(state_dict.keys()):
                self.__patch_instance_norm_state_dict(state_dict, net, key.split('.'))
            net.load_state_dict(state_dict, strict=True)

        if pretrained_path.is_dir():
            loaded_names = {name for name, _ in checkpoint_paths}
            missing_names = [name for name in self.model_names if name not in loaded_names]
            if missing_names:
                print('warning: no pretrained checkpoint found for network(s) %s; using new initialization' % ', '.join(missing_names))

        if dist.is_initialized():
            dist.barrier()

    def print_networks(self, verbose):
        """Print the total number of parameters in the network and (if verbose) network architecture

        Parameters:
            verbose (bool) -- if verbose: print the network architecture
        """
        print('---------- Networks initialized -------------')
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, 'net' + name)
                num_params = 0
                for param in net.parameters():
                    num_params += param.numel()
                if verbose:
                    print(net)
                print('[Network %s] Total number of parameters : %.3f M' % (name, num_params / 1e6))
        print('-----------------------------------------------')

    def set_requires_grad(self, nets, requires_grad=False):
        """Set requies_grad=Fasle for all the networks to avoid unnecessary computations
        Parameters:
            nets (network list)   -- a list of networks
            requires_grad (bool)  -- whether the networks require gradients or not
        """
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad
