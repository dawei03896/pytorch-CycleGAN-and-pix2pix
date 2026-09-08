"""DDP training entry point for the mobile *video* skin-retouch model.

Mirrors the generic ``train.py`` (the real multi-GPU entry launched via
``torchrun``) but is kept as a separate launcher so the image-training scripts
stay untouched.  Use together with:

    --model pix2pix_video   (models/pix2pix_model_video.py)
    --dataset_mode aligned_video  (data/eyebags_dataset_video.py)

Example:
    CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 train_ddp_video.py \
        --model pix2pix_video --dataset_mode aligned_video --norm syncbatch ...
"""
import time
from options.train_options import TrainOptions
from data import create_dataset
from models import create_model
from util.visualizer import Visualizer
from util.util import init_ddp, cleanup_ddp

if __name__ == '__main__':
    opt = TrainOptions().parse()   # get training options
    opt.device = init_ddp(opt.gpu_ids)  # initialize DDP or single-GPU device
    dataset = create_dataset(opt)  # create a dataset given opt.dataset_mode and other options
    dataset_size = len(dataset)    # get the number of images in the dataset.
    print(f'The number of training images = {dataset_size}')

    model = create_model(opt)      # create a model given opt.model and other options

    # Resolve epoch_count:
    #   - explicit --epoch_count N  → always use N (user override, including N=1 to reset)
    #   - pretrained_model + numeric pretrained_epoch → auto-advance to epoch+1
    #   - everything else → default to 1
    if opt.epoch_count is not None:
        pass  # user explicitly set it; respect as-is
    elif opt.pretrained_model and opt.pretrained_epoch not in ('latest', ''):
        try:
            opt.epoch_count = int(opt.pretrained_epoch) + 1
        except ValueError:
            opt.epoch_count = 1
    else:
        opt.epoch_count = 1

    model.setup(opt)               # regular setup: load and print networks; create schedulers; wrap with DDP
    visualizer = Visualizer(opt)   # create a visualizer that display/save images and plots
    total_iters = 0                # the total number of training iterations

    for epoch in range(opt.epoch_count, opt.n_epochs + opt.n_epochs_decay + 1):
        epoch_start_time = time.time()
        iter_data_time = time.time()
        epoch_iter = 0
        visualizer.reset()

        if hasattr(dataset, 'set_epoch'):
            dataset.set_epoch(epoch)

        for i, data in enumerate(dataset):
            iter_start_time = time.time()
            if total_iters % opt.print_freq == 0:
                t_data = iter_start_time - iter_data_time

            total_iters += opt.batch_size
            epoch_iter += opt.batch_size
            model.set_input(data)
            model.optimize_parameters(i)

            if total_iters % opt.display_freq == 0:
                save_result = total_iters % opt.update_html_freq == 0
                model.compute_visuals()
                visualizer.display_current_results(model.get_current_visuals(), epoch, total_iters, save_result)

            if total_iters % opt.print_freq == 0:
                losses = model.get_current_losses()
                t_comp = (time.time() - iter_start_time) / opt.batch_size
                visualizer.print_current_losses(epoch, epoch_iter, losses, t_comp, t_data)
                visualizer.plot_current_losses(total_iters, losses)

            if total_iters % opt.save_latest_freq == 0:
                print(f'saving the latest model (epoch {epoch}, total_iters {total_iters})')
                save_suffix = 'iter_%d' % total_iters if opt.save_by_iter else 'latest'
                model.save_networks(save_suffix)

            iter_data_time = time.time()

        model.update_learning_rate()

        if epoch % opt.save_epoch_freq == 0:
            print(f'saving the model at the end of epoch {epoch}, iters {total_iters}')
            model.save_networks('latest')
            model.save_networks(epoch)

        print(f'End of epoch {epoch} / {opt.n_epochs + opt.n_epochs_decay} \t Time Taken: {time.time() - epoch_start_time:.0f} sec')

    cleanup_ddp()
