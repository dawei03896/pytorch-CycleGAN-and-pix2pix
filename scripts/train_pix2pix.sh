set -ex
# python train.py --dataroot ./datasets/facades --name facades_pix2pix --model pix2pix --netG unet_256 --direction BtoA --lambda_L1 100 --dataset_mode aligned --norm batch --pool_size 0

# python train.py --gpu_ids 2,3 --dataroot /mnt/liudawei/dataset/DarkCircle/EyeDarkBagsInternet_Add_StrayLight --phase train_align_straylight --name retouchs_pix2pix_darkcircle_internet_istock_mobileone_straylight_2/ \
#                 --model pix2pix --netG unet_deploy --direction AtoB --dataset_mode aligned --norm batch --gan_mode lsgan \
#                 --pool_size 0 --preprocess resize --load_size 544 --batch_size 33 --lambda_GAN 1.0 --lambda_MSE 100.0 --lambda_L1 10.0 --lambda_VGG 1.0 --lr 0.0005 --n_epochs 250 --n_epochs_decay 0 \
#                 --lr_policy step --lr_decay_iters 175 --display_freq 200 --update_html_freq 200 --print_freq 50 --save_epoch_freq 1 --save_latest_freq 6121 --netD n_layers --n_layers_D 3 --ndf 32 --num_threads 4


# python train.py --gpu_ids 2,3 --dataroot /mnt/liudawei/dataset/DarkCircle/clean_data/EyeDarkBags_Internet --phase train_align --name retouchs_pix2pix_darkcircle_internet_istock_repvgg_nose_32 --model pix2pix --netG unet_deploy --direction AtoB --dataset_mode aligned --norm batch --gan_mode lsgan \
#                 --pool_size 0 --preprocess resize --load_size 544 --batch_size 26 --lambda_GAN 1.0 --lambda_MSE 200.0 --lambda_L1 10.0 --lambda_VGG 2.0 --lambda_GRAY 50.0 --lr 0.0005 --n_epochs 500 --n_epochs_decay 0 --lr_policy step --lr_decay_iters 150 \
#                 --display_freq 720 --update_html_freq 520 --print_freq 20 --save_epoch_freq 1 --save_latest_freq 3801 --netD n_layers --n_layers_D 3 --ndf 24 --num_threads 4


# python train.py --gpu_ids 3,6 --dataroot /mnt/liudawei/dataset/Wrinkles_Removal --phase train_align_eye_2 --name retouchs_pix2pix_wrinkles_eye_mobileone_istock_ffhq_full --model pix2pix \
#                 --netG unet_deploy --direction AtoB --dataset_mode aligned --norm batch --gan_mode lsgan --pool_size 0 --preprocess resize --load_size 544 --batch_size 16 \
#                 --lambda_GAN 1.0 --lambda_MSE 200.0 --lambda_L1 10.0 --lambda_VGG 1.0 --lambda_GRAY 50.0 --lr 0.0005 --n_epochs 250 --n_epochs_decay 0 --lr_policy step \
#                 --lr_decay_iters 150 --display_freq 720 --update_html_freq 720 --print_freq 20 --save_epoch_freq 1 --save_latest_freq 4880 --netD n_layers --n_layers_D 3 --ndf 32 --num_threads 4


# DDP multi-GPU training with torchrun (use --norm batch, SyncBatchNorm is auto-converted)
# For specific GPUs, use CUDA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 ...
# CUDA_VISIBLE_DEVICES=2,4,5,6 torchrun --nproc_per_node=4 train.py --dataroot /mnt/liudawei/dataset/Retouching/train_data --phase train_align \
#                 --name retouchs_pix2pix_acne_freckle_repvgg_server_2026_v2_5 \
#                 --model pix2pix --netG unet_deploy --direction AtoB --dataset_mode aligned --norm syncbatch --gan_mode lsgan \
#                 --pool_size 0 --preprocess resize --load_size 544 --batch_size 10 --lambda_GAN 1.0 --lambda_MSE 100.0 --lambda_L1 10.0 --lambda_VGG 1.0 --lambda_GRAY 50.0 \
#                 --lambda_TV 20.0 --lr 0.0005 --n_epochs 150 --n_epochs_decay 0 --lr_policy step --lr_decay_iters 100 \
#                 --display_freq 720 --update_html_freq 520 --print_freq 50 --save_epoch_freq 1 --save_latest_freq 27272 --netD n_layers --n_layers_D 3 --ndf 32 --num_threads 4

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 train.py --dataroot /mnt/data/liudawei/dataset/Retouching/skin_retouch --phase train_align \
                --name retouchs_pix2pix_acne_freckle_mobileone_20260605 --edge_blackout_prob 0.25 --edge_blackout_max_ratio 0.40 --edge_blackout_max_edges 2 \
                --model pix2pix --netG unet_deploy --direction AtoB --dataset_mode aligned --norm syncbatch --gan_mode lsgan \
                --pool_size 0 --preprocess resize --load_size 544 --batch_size 4 --lambda_GAN 1.0 --lambda_MSE 100.0 --lambda_L1 10.0 --lambda_VGG 1.0 --lambda_GRAY 50.0 \
                --chcon_mode huber --chcon_margin 0.02 --lambda_ChCon 10 --chcon_dark_weight 0.0 \
                --lambda_flow_neutral 1.5 --lambda_flow_tv 0.2 --adapt_change_tau 0.025 --adapt_change_k 0.03 \
                --chcon_chroma_tau 0.12 --chcon_chroma_k 0.05 \
                --lambda_flow_gt 10.0 --flow_gt_lever_floor 0.05 --flow_gt_clamp_lo -1.0 --flow_gt_clamp_hi 2.0 --flow_gt_huber_beta 0.1 \
                --flow_gt_topk_ratio 0.01 --flow_gt_topk_weight 2.0 \
                --lambda_TV 20.0 --lr 0.0005 --n_epochs 100 --n_epochs_decay 0 --lr_policy step --lr_decay_iters 60 \
                --display_freq 720 --update_html_freq 520 --print_freq 50 --save_epoch_freq 1 --save_latest_freq 27310 --netD n_layers --n_layers_D 3 --ndf 32 --num_threads 4

# 56447
# python train.py --gpu_ids 3,5 --dataroot /mnt/liudawei/dataset/Retouching/train_data --phase train_align --name retouchs_pix2pix_acne_freckle_mobileone_mobile_2026_v1 \
#                 --model pix2pix --netG unet_deploy --direction AtoB --dataset_mode aligned --norm batch --gan_mode lsgan \
#                 --pool_size 0 --preprocess resize --load_size 544 --batch_size 15 --lambda_GAN 1.0 --lambda_MSE 100.0 --lambda_L1 10.0 --lambda_VGG 1.0 --lambda_GRAY 50.0 \
#                 --lambda_TV 20.0 --lr 0.0005 --n_epochs 200 --n_epochs_decay 0 --lr_policy step --lr_decay_iters 125 \
#                 --display_freq 720 --update_html_freq 520 --print_freq 50 --save_epoch_freq 1 --save_latest_freq 56447 --netD n_layers --n_layers_D 3 --ndf 32 --num_threads 4


# python train.py --gpu_ids 5,6,7 --dataroot /mnt/liudawei/dataset/Retouching/train_data --phase train_align --name retouchs_pix2pix_acne_freckle_repvgg_nose_server_CV_4 --model pix2pix --netG unet_deploy --direction AtoB --dataset_mode aligned --norm batch --gan_mode lsgan \
#                 --pool_size 0 --preprocess resize --load_size 544 --batch_size 12 --lambda_GAN 1.0 --lambda_MSE 100.0 --lambda_L1 10.0 --lambda_VGG 1.0 --lambda_GRAY 50.0 --lambda_TV 20.0 --lr 0.0005 --n_epochs 100 --n_epochs_decay 0 --lr_policy step --lr_decay_iters 60 \
#                 --display_freq 720 --update_html_freq 520 --print_freq 20 --save_epoch_freq 1 --save_latest_freq 46572 --netD n_layers --n_layers_D 3 --ndf 32 --num_threads 4

# python train.py --gpu_ids 1,6 --dataroot /mnt/liudawei/dataset/Retouching/train_data --phase train_align_eyebags_wrinkle_retouch_png_6 --name retouchs_pix2pix_eyebgs_wrinkles_retouch_png_6_upgrade_nomask_baidu_bgr_mobileone_v3 --model pix2pix --netG unet_deploy --direction AtoB --dataset_mode aligned --norm batch --gan_mode lsgan \
#                 --pool_size 0 --preprocess resize --load_size 544 --batch_size 14 --lambda_GAN 1.0 --lambda_MSE 100.0 --lambda_L1 10.0 --lambda_VGG 1.0 --lambda_GRAY 50.0 --lambda_TV 10 --lr 0.0005 --n_epochs 100 --n_epochs_decay 0 \
#                 --lr_policy step --lr_decay_iters 75 --display_freq 2100 --update_html_freq 2100 --print_freq 100 --save_epoch_freq 1 --save_latest_freq 61232 --netD n_layers --n_layers_D 3 --ndf 32 --num_threads 4

# python train.py --gpu_ids 7 --dataroot /mnt/liudawei/dataset/Retouching/ClothesRetouch --phase train_align --name retouchs_pix2pix_clothes_CRHD-3K_server \
#                 --model pix2pix --netG unet_deploy --direction AtoB --dataset_mode aligned --norm batch --gan_mode lsgan \
#                 --pool_size 0 --preprocess resize --load_size 544 --batch_size 3 --lambda_GAN 1.0 --lambda_MSE 100.0 --lambda_L1 10.0 --lambda_VGG 1.0 --lr 0.0005 --n_epochs 250 --n_epochs_decay 0 \
#                 --lr_policy step --lr_decay_iters 150 --display_freq 100 --update_html_freq 100 --print_freq 50 --save_epoch_freq 1 --save_latest_freq 3018 --netD n_layers --n_layers_D 3 --ndf 32 --num_threads 4

# python train.py --gpu_ids 2,4,5,6 --dataroot /mnt/liudawei/dataset/Wrinkles_Removal --phase train_align_eye_2 --name retouchs_pix2pix_wrinkles_eye_mobileone_istock_ffhq_2026_v2 \
#                 --model pix2pix --netG unet_deploy --direction AtoB --dataset_mode aligned --norm batch --gan_mode lsgan --pool_size 0 --preprocess resize --load_size 544 \
#                 --batch_size 8 --lambda_GAN 1.0 --lambda_MSE 200.0 --lambda_L1 10.0 --lambda_VGG 1.0 --lambda_GRAY 50.0 --lr 0.0005 --n_epochs 250 --n_epochs_decay 0 \
#                 --lr_policy step --lr_decay_iters 150 --display_freq 720 --update_html_freq 720 --print_freq 20 --save_epoch_freq 1 --save_latest_freq 4906 \
#                 --netD n_layers --n_layers_D 3 --ndf 32 --num_threads 4


# CUDA_VISIBLE_DEVICES=2,3,4,5,6 torchrun --nproc_per_node=5 --master_port=2950 train.py --dataroot /mnt/liudawei/dataset/Wrinkles_Removal --phase train_align_eye_2 \
#                 --name retouchs_pix2pix_wrinkles_eye_mobileone_istock_ffhq_2026_v9_2 \
#                 --model pix2pix --netG unet_deploy --direction AtoB --dataset_mode aligned --norm syncbatch --gan_mode lsgan \
#                 --pool_size 0 --preprocess resize --load_size 544 --batch_size 10 --lambda_GAN 1.0 --lambda_MSE 100.0 --lambda_L1 10.0 --lambda_VGG 1.0 --lambda_GRAY 50.0 \
#                 --lambda_TV 20.0 --lr 0.0005 --n_epochs 150 --n_epochs_decay 0 --lr_policy step --lr_decay_iters 100 \
#                 --display_freq 100 --update_html_freq 100 --print_freq 20 --save_epoch_freq 1 --save_latest_freq 4859 --netD n_layers --n_layers_D 3 --ndf 32 --num_threads 4
