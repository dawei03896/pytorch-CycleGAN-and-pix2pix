"""This package includes all the modules related to data loading and preprocessing

 To add a custom dataset class called 'dummy', you need to add a file called 'dummy_dataset.py' and define a subclass 'DummyDataset' inherited from BaseDataset.
 You need to implement four functions:
    -- <__init__>:                      initialize the class, first call BaseDataset.__init__(self, opt).
    -- <__len__>:                       return the size of dataset.
    -- <__getitem__>:                   get a data point from data loader.
    -- <modify_commandline_options>:    (optionally) add dataset-specific options and set default options.

Now you can use the dataset class by specifying flag '--dataset_mode dummy'.
See our template dataset class 'template_dataset.py' for more details.
"""
import os
import importlib
import torch
import torch.distributed as dist
import torch.utils.data
from torch.utils.data.distributed import DistributedSampler
from data.base_dataset import BaseDataset


def _worker_init_fn(worker_id):
    # Workers are spawned (not forked), so there are no inherited locks.
    # Still limit threads to avoid oversubscription when many workers run in parallel.
    torch.set_num_threads(1)
    try:
        import cv2
        cv2.setNumThreads(0)
    except ImportError:
        pass


def find_dataset_using_name(dataset_name):
    """Import the module "data/[dataset_name]_dataset.py".

    In the file, the class called DatasetNameDataset() will
    be instantiated. It has to be a subclass of BaseDataset,
    and it is case-insensitive.
    """
    dataset_filename = "data." + dataset_name + "_dataset"
    datasetlib = importlib.import_module(dataset_filename)

    dataset = None
    target_dataset_name = dataset_name.replace('_', '') + 'dataset'
    for name, cls in datasetlib.__dict__.items():
        if name.lower() == target_dataset_name.lower() \
           and issubclass(cls, BaseDataset):
            dataset = cls

    if dataset is None:
        raise NotImplementedError("In %s.py, there should be a subclass of BaseDataset with class name that matches %s in lowercase." % (dataset_filename, target_dataset_name))

    return dataset


def get_option_setter(dataset_name):
    """Return the static method <modify_commandline_options> of the dataset class."""
    dataset_class = find_dataset_using_name(dataset_name)
    return dataset_class.modify_commandline_options


def create_dataset(opt):
    """Create a dataset given the option.

    This function wraps the class CustomDatasetDataLoader.
        This is the main interface between this package and 'train.py'/'test.py'

    Example:
        >>> from data import create_dataset
        >>> dataset = create_dataset(opt)
    """
    data_loader = CustomDatasetDataLoader(opt)
    dataset = data_loader.load_data()
    return dataset


class CustomDatasetDataLoader:
    """Wrapper class of Dataset class that performs multi-threaded data loading"""

    def __init__(self, opt):
        """Initialize this class

        Step 1: create a dataset instance given the name [dataset_mode]
        Step 2: create a multi-threaded data loader.
        """
        self.opt = opt
        dataset_class = find_dataset_using_name(opt.dataset_mode)
        self.dataset = dataset_class(opt)
        print("dataset [%s] was created" % type(self.dataset).__name__)

        if dist.is_initialized():
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            print(f'create DDP sampler on rank {local_rank}')
            self.sampler = DistributedSampler(self.dataset, shuffle=not opt.serial_batches)
            shuffle = False
        else:
            self.sampler = None
            shuffle = not opt.serial_batches

        _n_workers = int(opt.num_threads)
        # Use spawn workers to avoid fork+mutex deadlocks.
        # After fork, NCCL/CUDA background-thread mutexes may be permanently locked
        # in the child — any PyTorch call (including PyTorch's own _worker_loop
        # torch.set_num_threads) can deadlock. Spawn starts a fresh interpreter
        # with no inherited lock state, eliminating the risk entirely.
        #
        # persistent_workers=True keeps workers alive across epochs so spawn's
        # one-time startup cost (~60-120 s for 16 workers importing PyTorch + timm
        # on a loaded server) is paid only once per training run, not per epoch.
        # timeout=300 gives the first batch up to 5 min for workers to cold-start.
        self.dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=opt.batch_size,
            shuffle=shuffle,
            sampler=self.sampler,
            num_workers=_n_workers,
            drop_last=True,
            pin_memory=True,
            persistent_workers=(_n_workers > 0),
            prefetch_factor=(4 if _n_workers > 0 else None),
            timeout=(300 if _n_workers > 0 else 0),
            worker_init_fn=(_worker_init_fn if _n_workers > 0 else None),
            multiprocessing_context=('spawn' if _n_workers > 0 else None),
        )

    def load_data(self):
        return self

    def set_epoch(self, epoch):
        """Set epoch for DistributedSampler to ensure proper shuffling"""
        if self.sampler is not None:
            self.sampler.set_epoch(epoch)

    def __len__(self):
        """Return the number of data in the dataset"""
        return min(len(self.dataset), self.opt.max_dataset_size)

    def __iter__(self):
        """Return a batch of data"""
        for i, data in enumerate(self.dataloader):
            if i * self.opt.batch_size >= self.opt.max_dataset_size:
                break
            yield data
