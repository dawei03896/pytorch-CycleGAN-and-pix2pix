#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# 单卡训练脚本（torchrun 方式）
#
# 与 train_pix2pix_video.sh 的区别：
#   - CUDA_VISIBLE_DEVICES 指定单张卡
#   - --nproc_per_node=1  →  torchrun 设置 WORLD_SIZE=1、LOCAL_RANK=0
#   - WORLD_SIZE=1 时 init_ddp 不初始化 dist process group：
#       · dist.is_initialized() == False
#       · 不创建 DistributedSampler（整个数据集由单卡完整遍历）
#       · 模型不做 DDP 包装
#       · SyncBN 不执行 convert_sync_batchnorm（内部 BN 保持普通 BatchNorm）
#   - --norm syncbatch 与 --norm batch 在单卡下效果等价，无需改动
#   - 每 epoch 遍历完整数据集（4 卡时每卡只看 1/4），--save_latest_freq 可按比例
#     调大，或保持原值（只是存档更稀疏）
#   - --batch_size 建议从 3 提高到 12 以维持与 4 卡相同的 global batch size；
#     显存不足时可降回 3（损失曲线收敛速度会不同）
#   - --master_port 改为与多卡脚本不同的端口，避免同机并行时冲突
#
# 用法：
#   bash scripts/train_pix2pix_video_single_gpu.sh [pretrained_model] [pretrained_epoch]
#
# 示例（从头训练）：
#   CUDA_VISIBLE_DEVICES=4 bash scripts/train_pix2pix_video_single_gpu.sh
#
# 示例（从 epoch 41 继续）：
#   CUDA_VISIBLE_DEVICES=4 bash scripts/train_pix2pix_video_single_gpu.sh \
#       ./checkpoints/wrinkle_video_mobileone_s0_75_wrinkle_20260824 41
# ---------------------------------------------------------------------------
set -ex

# ---------- 可选：断点续训 / 迁移学习 ----------
PRETRAINED_MODEL="${1:-}"
PRETRAINED_EPOCH="${2:-latest}"
FINETUNE_ARGS=()
if [[ -n "$PRETRAINED_MODEL" ]]; then
    FINETUNE_ARGS+=(--pretrained_model "$PRETRAINED_MODEL" --pretrained_epoch "$PRETRAINED_EPOCH")
fi

# ---------- 编码器 ImageNet 预训练（仅从头训练时生效）----------
ENCODER_PRETRAIN_ARGS=()
if [[ -z "$PRETRAINED_MODEL" ]]; then
    # 不传 pretrained_path 则自动从 timm/hub 下载
    ENCODER_PRETRAIN_ARGS+=(--pretrained --pretrained_path "")
fi

# ---------- 单卡核心设置 ----------
# CUDA_VISIBLE_DEVICES 可在此处固定，也可在命令行前缀覆盖
GPU_ID="${CUDA_VISIBLE_DEVICES:-4}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
torchrun \
    --master_port=29501 \
    --nproc_per_node=1 \
    train_ddp_video.py \
        "${FINETUNE_ARGS[@]}" \
        --dataroot /mnt/data/liudawei/dataset/WrinkleRetouch --phase train_align_eye_2 \
        --name wrinkle_video_mobileone_s0_75_wrinkle_20260824 \
        --model pix2pix_video --dataset_mode aligned_video --direction AtoB \
        --netG unet_deploy --norm syncbatch --gan_mode lsgan --pool_size 0 \
        --variant s0_75_wrinkle "${ENCODER_PRETRAIN_ARGS[@]}" \
        --output_scale 1 \
        --preprocess resize --load_size 544 \
        --batch_size 3 \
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
        --lambda_TV 20.0 --lr 0.0005 --n_epochs 100 --n_epochs_decay 0 --lr_policy step --lr_decay_iters 75 \
        --display_freq 50 --update_html_freq 50 --print_freq 10 --save_epoch_freq 1 --save_latest_freq 6018 \
        --netD n_layers --n_layers_D 3 --ndf 32 --num_threads 4
