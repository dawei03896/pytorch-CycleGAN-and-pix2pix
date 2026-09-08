#!/usr/bin/env bash
set -ex
# ---------------------------------------------------------------------------
# Mobile VIDEO skin-retouch training.
#   Generator : IFNet_Mobile_SkinRetouch_MobilenetV4  (MobileNetV4 encoder with
#               stem stride=1; flow/output at FULL input resolution)
#   Model     : pix2pix_video   (models/pix2pix_model_video.py)
#   Dataset   : aligned_video   (data/eyebags_dataset_video.py) -- adds per-frame
#               video degradations, a temporal frame pair (A/A2 + temporal_theta),
#               and produces GT/base/mask at the same resolution as the input.
#
# DDP multi-GPU with torchrun. For specific GPUs use CUDA_VISIBLE_DEVICES.
# ---------------------------------------------------------------------------

# Optional full-model checkpoint for fine-tuning. When it is supplied,
# PRETRAINED_PATH stays empty and RepGhost ImageNet initialization is skipped.
# Usage: bash scripts/train_pix2pix_video.sh <pretrained_model> [pretrained_epoch]
# Example: bash scripts/train_pix2pix_video.sh ./checkpoints/old_run 40
# A single checkpoint file is also supported, for example: 40_net_G.pth
PRETRAINED_MODEL="${1:-}"
PRETRAINED_EPOCH="${2:-latest}"
FINETUNE_ARGS=()
if [[ -n "$PRETRAINED_MODEL" ]]; then
    FINETUNE_ARGS+=(--pretrained_model "$PRETRAINED_MODEL" --pretrained_epoch "$PRETRAINED_EPOCH")
fi

PRETRAINED_PATH=""
ENCODER_PRETRAIN_ARGS=()
if [[ -z "$PRETRAINED_MODEL" ]]; then
    # PRETRAINED_PATH="/mnt/data/liudawei/ckpt/RepGhostNet/repghostnet_1_5x_301M_77.45.pth"
    # PRETRAINED_PATH="/mnt/data/liudawei/ckpt/RepGhostNet/repghostnet_1_3x_231M_76.37.pth"
    # PRETRAINED_PATH="/mnt/data/liudawei/ckpt/RepGhostNet/repghostnet_1_11x_170M_75.07.pth"
    # MobileNetV4 ImageNet 预训练:留空 pretrained_path,让 timm 从默认 hub 下载
    # (对应 --variant conv_small 的默认权重 mobilenetv4_conv_small.e2400_r224_in1k)。
    # 离线服务器请改成本地 .safetensors 路径,例如:
    # PRETRAINED_PATH="/mnt/data/liudawei/ckpt/mobilenet_v4/mobilenetv4_conv_small/model.safetensors"
    # PRETRAINED_PATH="/mnt/data/liudawei/ckpt/mobilenet_v4/mobilenetv4_conv_small_050/model.safetensors"
    ENCODER_PRETRAIN_ARGS+=(--pretrained --pretrained_path "$PRETRAINED_PATH")
fi

# CUDA_VISIBLE_DEVICES=1,2,3 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 torchrun --master_port=29500 --nproc_per_node=3 train_ddp_video.py \
#                 "${FINETUNE_ARGS[@]}" \
#                 --dataroot /mnt/data/liudawei/dataset/EyebagsRetouch/EyeDarkBagsInternet_Add_StrayLight --phase train_align_straylight \
#                 --name eyebags_video_repghostnet_1_5x_landmarks_repvgg_20260811_sigmoid \
#                 --model pix2pix_video --dataset_mode aligned_video --direction AtoB \
#                 --netG unet_deploy --norm syncbatch --gan_mode lsgan --pool_size 0 \
#                 --variant repghostnet_1_5x "${ENCODER_PRETRAIN_ARGS[@]}" \
#                 --output_scale 1 \
#                 --preprocess resize --load_size 544 --batch_size 8 \
#                 --video_temporal_prob 0.8 --video_max_rot 2.0 --video_max_trans 0.02 --video_max_scale 0.02 \
#                 --video_landmark_jitter_prob 0.8 --video_landmark_small_sigma 0.01 \
#                 --video_landmark_outlier_prob 0.35 --video_landmark_outlier_min 0.08 --video_landmark_outlier_max 0.25 --video_landmark_max_outliers 2 \
#                 --video_blur_prob 0.3 --video_blur_max_ksize 9 \
#                 --video_jpeg_prob 0.4 --video_jpeg_q_min 40 --video_jpeg_q_max 85 \
#                 --video_noise_prob 0.3 --video_noise_sigma 5.0 \
#                 --video_ae_prob 0.6 --video_ae_brightness 0.06 --video_ae_contrast 0.06 --video_ae_gamma 0.08 --video_awb_gain 0.04 \
#                 --lambda_GAN 1.0 --lambda_MSE 100.0 --lambda_L1 10.0 --lambda_VGG 1.0 --lambda_GRAY 50.0 --lambda_Style 500 \
#                 --lambda_temporal 10.0 --lambda_deterministic_flow 20.0 --temporal_target flow \
#                 --chcon_mode huber --chcon_margin 0.02 --lambda_ChCon 10 --chcon_dark_weight 0.0 \
#                 --lambda_flow_neutral 1.5 --lambda_flow_tv 50 --adapt_change_tau 0.025 --adapt_change_k 0.03 \
#                 --chcon_chroma_tau 0.12 --chcon_chroma_k 0.05 \
#                 --lambda_flow_gt 2.5 --flow_gt_lever_floor 0.05 --flow_gt_clamp_lo -1.0 --flow_gt_clamp_hi 2.0 --flow_gt_huber_beta 0.1 \
#                 --flow_gt_topk_ratio 0.01 --flow_gt_topk_weight 2.0 \
#                 --lambda_TV 20.0 --lr 0.0005 --n_epochs 40 --n_epochs_decay 0 --lr_policy step --lr_decay_iters 35 \
#                 --display_freq 50 --update_html_freq 50 --print_freq 10 --save_epoch_freq 1 --save_latest_freq 6018 \
#                 --netD n_layers --n_layers_D 3 --ndf 24 --num_threads 4


# CUDA_VISIBLE_DEVICES=4,5,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 torchrun --master_port=29500 --nproc_per_node=4 train_ddp_video.py \
#                 "${FINETUNE_ARGS[@]}" \
#                 --dataroot /mnt/data/liudawei/dataset/WrinkleRetouch --phase train_align_eye_2 \
#                 --name wrinkle_video_mobileone_s0_75_wrinkle_20260824 \
#                 --model pix2pix_video --dataset_mode aligned_video --direction AtoB \
#                 --netG unet_deploy --norm syncbatch --gan_mode lsgan --pool_size 0 \
#                 --variant s0_75_wrinkle "${ENCODER_PRETRAIN_ARGS[@]}" \
#                 --output_scale 1 \
#                 --preprocess resize --load_size 544 --batch_size 3 \
#                 --video_temporal_prob 0.8 --video_max_rot 2.0 --video_max_trans 0.02 --video_max_scale 0.02 \
#                 --video_landmark_jitter_prob 0.8 --video_landmark_small_sigma 0.01 \
#                 --video_landmark_outlier_prob 0.35 --video_landmark_outlier_min 0.08 --video_landmark_outlier_max 0.25 --video_landmark_max_outliers 2 \
#                 --video_blur_prob 0.3 --video_blur_max_ksize 9 \
#                 --video_jpeg_prob 0.4 --video_jpeg_q_min 40 --video_jpeg_q_max 85 \
#                 --video_noise_prob 0.3 --video_noise_sigma 5.0 \
#                 --video_ae_prob 0.6 --video_ae_brightness 0.06 --video_ae_contrast 0.06 --video_ae_gamma 0.08 --video_awb_gain 0.04 \
#                 --lambda_GAN 1.0 --lambda_MSE 100.0 --lambda_L1 10.0 --lambda_VGG 1.0 --lambda_GRAY 50.0 --lambda_Style 500 \
#                 --lambda_temporal 10.0 --lambda_deterministic_flow 20.0 --temporal_target flow \
#                 --chcon_mode huber --chcon_margin 0.02 --lambda_ChCon 10 --chcon_dark_weight 0.0 \
#                 --lambda_flow_neutral 1.5 --lambda_flow_tv 50 --adapt_change_tau 0.025 --adapt_change_k 0.03 \
#                 --chcon_chroma_tau 0.12 --chcon_chroma_k 0.05 \
#                 --lambda_flow_gt 2.5 --flow_gt_lever_floor 0.05 --flow_gt_clamp_lo -1.0 --flow_gt_clamp_hi 2.0 --flow_gt_huber_beta 0.1 \
#                 --flow_gt_topk_ratio 0.01 --flow_gt_topk_weight 2.0 \
#                 --lambda_TV 20.0 --lr 0.0005 --n_epochs 100 --n_epochs_decay 0 --lr_policy step --lr_decay_iters 75 \
#                 --display_freq 200 --update_html_freq 200 --print_freq 10 --save_epoch_freq 1 --save_latest_freq 6018 \
#                 --netD n_layers --n_layers_D 3 --ndf 32 --num_threads 4



# CUDA_VISIBLE_DEVICES=4,5,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 torchrun --master_port=29500 --nproc_per_node=4 train_ddp_video.py \
#                 "${FINETUNE_ARGS[@]}" \
#                 --dataroot /mnt/data/liudawei/dataset/WrinkleRetouch --phase train_align_eye_2 \
#                 --name wrinkle_video_mnv4_conv_small_20260826 \
#                 --model pix2pix_video --dataset_mode aligned_video --direction AtoB \
#                 --netG unet_deploy --norm syncbatch --gan_mode lsgan --pool_size 0 \
#                 --variant conv_small "${ENCODER_PRETRAIN_ARGS[@]}" \
#                 --output_scale 1 \
#                 --preprocess resize --load_size 544 --batch_size 5 \
#                 --video_temporal_prob 0.8 --video_max_rot 2.0 --video_max_trans 0.02 --video_max_scale 0.02 \
#                 --video_landmark_jitter_prob 0.8 --video_landmark_small_sigma 0.01 \
#                 --video_landmark_outlier_prob 0.35 --video_landmark_outlier_min 0.08 --video_landmark_outlier_max 0.25 --video_landmark_max_outliers 2 \
#                 --video_blur_prob 0.3 --video_blur_max_ksize 9 \
#                 --video_jpeg_prob 0.4 --video_jpeg_q_min 40 --video_jpeg_q_max 85 \
#                 --video_noise_prob 0.3 --video_noise_sigma 5.0 \
#                 --video_ae_prob 0.6 --video_ae_brightness 0.06 --video_ae_contrast 0.06 --video_ae_gamma 0.08 --video_awb_gain 0.04 \
#                 --lambda_GAN 1.0 --lambda_MSE 100.0 --lambda_L1 10.0 --lambda_VGG 1.0 --lambda_GRAY 50.0 --lambda_Style 500 \
#                 --lambda_temporal 10.0 --lambda_deterministic_flow 20.0 --temporal_target flow \
#                 --chcon_mode huber --chcon_margin 0.02 --lambda_ChCon 10 --chcon_dark_weight 0.0 \
#                 --lambda_flow_neutral 1.5 --lambda_flow_tv 50 --adapt_change_tau 0.025 --adapt_change_k 0.03 \
#                 --chcon_chroma_tau 0.12 --chcon_chroma_k 0.05 \
#                 --lambda_flow_gt 2.5 --flow_gt_lever_floor 0.05 --flow_gt_clamp_lo -1.0 --flow_gt_clamp_hi 2.0 --flow_gt_huber_beta 0.1 \
#                 --flow_gt_topk_ratio 0.01 --flow_gt_topk_weight 2.0 \
#                 --lambda_TV 20.0 --lr 0.0005 --n_epochs 100 --n_epochs_decay 0 --lr_policy step --lr_decay_iters 85 \
#                 --display_freq 200 --update_html_freq 200 --print_freq 10 --save_epoch_freq 1 --save_latest_freq 6018 \
#                 --netD n_layers --n_layers_D 3 --ndf 22 --num_threads 4

CUDA_VISIBLE_DEVICES=1,6,7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 torchrun --master_port=29502 --nproc_per_node=3 train_ddp_video.py \
                "${FINETUNE_ARGS[@]}" \
                --dataroot /data/liudawei/dataset/SkinRetouch --phase train_align_nohighres \
                --name skin_video_repvgg_20260903_3 \
                --model pix2pix_video --dataset_mode aligned_video --direction AtoB \
                --netG unet_deploy --norm syncbatch --gan_mode lsgan --pool_size 0 \
                --variant conv_small_050 "${ENCODER_PRETRAIN_ARGS[@]}" \
                --output_scale 1 \
                --preprocess resize --load_size 544 --batch_size 31 \
                --video_temporal_prob 0.8 --video_max_rot 2.0 --video_max_trans 0.02 --video_max_scale 0.02 \
                --video_landmark_jitter_prob 0.8 --video_landmark_small_sigma 0.01 \
                --video_landmark_outlier_prob 0.35 --video_landmark_outlier_min 0.08 --video_landmark_outlier_max 0.25 --video_landmark_max_outliers 2 \
                --video_blur_prob 0.3 --video_blur_max_ksize 9 \
                --video_jpeg_prob 0.4 --video_jpeg_q_min 40 --video_jpeg_q_max 85 \
                --video_noise_prob 0.3 --video_noise_sigma 5.0 \
                --video_ae_prob 0.6 --video_ae_brightness 0.06 --video_ae_contrast 0.06 --video_ae_gamma 0.08 --video_awb_gain 0.04 \
                --lambda_GAN 1.0 --lambda_MSE 100.0 --lambda_L1 10.0 --lambda_VGG 1.0 --lambda_GRAY 50.0 --lambda_Style 500 \
                --lambda_temporal 10.0 --lambda_deterministic_flow 20.0 --temporal_target flow \
                --chcon_mode huber --chcon_margin 0.02 --lambda_ChCon 10 --chcon_dark_weight 0.0 \
                --lambda_flow_neutral 1.5 --lambda_flow_tv 50 --adapt_change_tau 0.025 --adapt_change_k 0.03 \
                --chcon_chroma_tau 0.12 --chcon_chroma_k 0.05 \
                --lambda_flow_gt 2.5 --flow_gt_lever_floor 0.05 --flow_gt_clamp_lo -1.0 --flow_gt_clamp_hi 2.0 --flow_gt_huber_beta 0.1 \
                --flow_gt_topk_ratio 0.01 --flow_gt_topk_weight 2.0 \
                --lambda_TV 20.0 --lr 0.0005 --n_epochs 100 --n_epochs_decay 0 --lr_policy step --lr_decay_iters 85 \
                --display_freq 200 --update_html_freq 200 --print_freq 10 --save_epoch_freq 1 --save_latest_freq 56457 \
                --netD n_layers --n_layers_D 3 --ndf 24 --num_threads 4
