set -ex
# python train.py --dataroot ./datasets/facades --name facades_pix2pix --model pix2pix --netG unet_256 --direction BtoA --lambda_L1 100 --dataset_mode aligned --norm batch --pool_size 0

# python train.py --gpu_ids 1,2 --dataroot /mnt/liudawei/dataset/DarkCircle/clean_data/EyeDarkBags_Internet --phase train_align --name retouchs_pix2pix_darkcircle_internet_istock_repvgg_nose --model pix2pix --netG unet_deploy --direction AtoB --dataset_mode aligned --norm batch --gan_mode lsgan \
#                 --pool_size 0 --preprocess resize --load_size 544 --batch_size 44 --lambda_GAN 1.0 --lambda_MSE 100.0 --lambda_L1 10.0 --lambda_VGG 1.0 --lr 0.0005 --n_epochs 500 --n_epochs_decay 0 --lr_policy step --lr_decay_iters 150 \
#                 --display_freq 720 --update_html_freq 720 --print_freq 20 --save_epoch_freq 1 --save_latest_freq 3801 --netD n_layers --n_layers_D 3 --ndf 24 --num_threads 4


# python train.py --gpu_ids 2,3 --dataroot /mnt/liudawei/dataset/DarkCircle/clean_data/EyeDarkBags_Internet --phase train_align --name retouchs_pix2pix_darkcircle_internet_istock_repvgg_nose_32 --model pix2pix --netG unet_deploy --direction AtoB --dataset_mode aligned --norm batch --gan_mode lsgan \
#                 --pool_size 0 --preprocess resize --load_size 544 --batch_size 26 --lambda_GAN 1.0 --lambda_MSE 200.0 --lambda_L1 10.0 --lambda_VGG 2.0 --lambda_GRAY 50.0 --lr 0.0005 --n_epochs 500 --n_epochs_decay 0 --lr_policy step --lr_decay_iters 150 \
#                 --display_freq 720 --update_html_freq 520 --print_freq 20 --save_epoch_freq 1 --save_latest_freq 3801 --netD n_layers --n_layers_D 3 --ndf 24 --num_threads 4


# python train.py --gpu_ids 1,4 --dataroot /mnt/liudawei/dataset/Wrinkles_Removal --phase train_align_eye --name retouchs_pix2pix_wrinkles_eye_repvgg_istock --model pix2pix --netG unet_deploy --direction AtoB --dataset_mode aligned --norm batch --gan_mode lsgan \
#                 --pool_size 0 --preprocess resize --load_size 544 --batch_size 10 --lambda_GAN 1.0 --lambda_MSE 200.0 --lambda_L1 10.0 --lambda_VGG 2.0 --lambda_GRAY 50.0 --lr 0.0005 --n_epochs 500 --n_epochs_decay 0 \
#                 --lr_policy step --lr_decay_iters 150 --display_freq 720 --update_html_freq 720 --print_freq 20 --save_epoch_freq 1 --save_latest_freq 2174 --netD n_layers --n_layers_D 3 --ndf 24 --num_threads 4


# python train.py --gpu_ids 5,6,7 --dataroot /mnt/liudawei/dataset/Retouching/train_data --phase train_align --name retouchs_pix2pix_acne_freckle_repvgg_nose_server_CV_4 --model pix2pix --netG unet_deploy --direction AtoB --dataset_mode aligned --norm batch --gan_mode lsgan \
#                 --pool_size 0 --preprocess resize --load_size 544 --batch_size 12 --lambda_GAN 1.0 --lambda_MSE 100.0 --lambda_L1 10.0 --lambda_VGG 1.0 --lambda_GRAY 50.0 --lambda_TV 20.0 --lr 0.0005 --n_epochs 100 --n_epochs_decay 0 --lr_policy step --lr_decay_iters 60 \
#                 --display_freq 720 --update_html_freq 520 --print_freq 20 --save_epoch_freq 1 --save_latest_freq 46572 --netD n_layers --n_layers_D 3 --ndf 32 --num_threads 4

python train.py --gpu_ids 1,6 --dataroot /mnt/liudawei/dataset/Retouching/train_data --phase train_align_eyebags_wrinkle_retouch_png_6 --name retouchs_pix2pix_eyebgs_wrinkles_retouch_png_6_upgrade_nomask_baidu_bgr_mobileone_v2 --model pix2pix --netG unet_deploy --direction AtoB --dataset_mode aligned --norm batch --gan_mode lsgan \
                --pool_size 0 --preprocess resize --load_size 544 --batch_size 15 --lambda_GAN 1.0 --lambda_MSE 100.0 --lambda_L1 10.0 --lambda_VGG 1.0 --lambda_GRAY 50.0 --lambda_TV 10 --lr 0.0005 --n_epochs 100 --n_epochs_decay 0 \
                --lr_policy step --lr_decay_iters 75 --display_freq 2200 --update_html_freq 2200 --print_freq 100 --save_epoch_freq 1 --save_latest_freq 61232 --netD n_layers --n_layers_D 3 --ndf 32 --num_threads 4