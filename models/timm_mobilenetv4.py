"""
MobileNetV4 backbone wrappers based on timm.

- Uses timm's MobileNetV4 implementation directly (no local block re-implementation).
- Keeps segmentation-style feature outputs (default stem stride=2):
    features[0] input, features[1] stem (/2), features[2..5] blocks[0..3] (/4,/8,/16,/32 pre-expansion).
- Optional ``stem_stride=1`` keeps the stem at full resolution, shifting all later
  stages by 2x: stem=/1, then /2,/4,/8,/16 (pre-expansion).
- Drops the final classification expansion block (blocks[-1]).
"""

import os
import warnings
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

try:
    import timm  # type: ignore
except ImportError as e:  # pragma: no cover
    raise ImportError("timm is required for timm_mobilenetv4.py. Install with: pip install timm") from e


__all__ = [
    "MobileNetV4Encoder",
    "mobilenetv4",
    "mobilenetv4_encoders",
    "MOBILENETV4_STAGE_CHANNELS",
    "TIMM_HF_HUB_ID",
    "TIMM_IMAGENET_PRETRAINED",
    "get_variant_out_channels",
    "get_pretrained_download_paths",
]


# features: (input, /2 stem, /4, /8, /16, /32 pre-expansion)
MOBILENETV4_STAGE_CHANNELS: Dict[str, Tuple[int, int, int, int, int, int]] = {
    "conv_small_035": (3, 32, 16, 24, 32, 48),
    "conv_small_050": (3, 32, 16, 32, 48, 64),
    "conv_small": (3, 32, 32, 64, 96, 128),
    "conv_medium": (3, 32, 48, 80, 160, 256),
    "conv_large": (3, 24, 48, 96, 192, 512),
    "hybrid_medium": (3, 32, 48, 80, 160, 256),
    "hybrid_large": (3, 24, 48, 96, 192, 512),
}


TIMM_MODEL_NAMES = {
    "conv_small_035": "mobilenetv4_conv_small_035",
    "conv_small_050": "mobilenetv4_conv_small_050",
    "conv_small": "mobilenetv4_conv_small",
    "conv_medium": "mobilenetv4_conv_medium",
    "conv_large": "mobilenetv4_conv_large",
    "hybrid_medium": "mobilenetv4_hybrid_medium",
    "hybrid_large": "mobilenetv4_hybrid_large",
}


TIMM_HF_HUB_ID = {
    "conv_small_035": "timm/mobilenetv4_conv_small_035.e400_r224_in1k",
    "conv_small_050": "timm/mobilenetv4_conv_small_050.e3000_r224_in1k",
    "conv_small": "timm/mobilenetv4_conv_small.e2400_r224_in1k",
    "conv_medium": "timm/mobilenetv4_conv_medium.e500_r256_in1k",
    "conv_large": "timm/mobilenetv4_conv_large.e600_r384_in1k",
    "hybrid_medium": "timm/mobilenetv4_hybrid_medium.e200_r256_in12k_ft_in1k",
    "hybrid_large": "timm/mobilenetv4_hybrid_large.e600_r384_in1k",
}


TIMM_IMAGENET_PRETRAINED = {
    "mobilenetv4_conv_small_035.e400_r224_in1k": {
        "repo": "https://huggingface.co/timm/mobilenetv4_conv_small_035.e400_r224_in1k",
        "safetensors": "https://huggingface.co/timm/mobilenetv4_conv_small_035.e400_r224_in1k/resolve/main/model.safetensors",
        "pytorch_bin": "https://huggingface.co/timm/mobilenetv4_conv_small_035.e400_r224_in1k/resolve/main/pytorch_model.bin",
    },
    "mobilenetv4_conv_small_050.e3000_r224_in1k": {
        "repo": "https://huggingface.co/timm/mobilenetv4_conv_small_050.e3000_r224_in1k",
        "safetensors": "https://huggingface.co/timm/mobilenetv4_conv_small_050.e3000_r224_in1k/resolve/main/model.safetensors",
        "pytorch_bin": "https://huggingface.co/timm/mobilenetv4_conv_small_050.e3000_r224_in1k/resolve/main/pytorch_model.bin",
    },
    "mobilenetv4_conv_small.e2400_r224_in1k": {
        "repo": "https://huggingface.co/timm/mobilenetv4_conv_small.e2400_r224_in1k",
        "safetensors": "https://huggingface.co/timm/mobilenetv4_conv_small.e2400_r224_in1k/resolve/main/model.safetensors",
        "pytorch_bin": "https://huggingface.co/timm/mobilenetv4_conv_small.e2400_r224_in1k/resolve/main/pytorch_model.bin",
    },
    "mobilenetv4_conv_medium.e500_r256_in1k": {
        "repo": "https://huggingface.co/timm/mobilenetv4_conv_medium.e500_r256_in1k",
        "safetensors": "https://huggingface.co/timm/mobilenetv4_conv_medium.e500_r256_in1k/resolve/main/model.safetensors",
        "pytorch_bin": "https://huggingface.co/timm/mobilenetv4_conv_medium.e500_r256_in1k/resolve/main/pytorch_model.bin",
    },
    "mobilenetv4_conv_large.e600_r384_in1k": {
        "repo": "https://huggingface.co/timm/mobilenetv4_conv_large.e600_r384_in1k",
        "safetensors": "https://huggingface.co/timm/mobilenetv4_conv_large.e600_r384_in1k/resolve/main/model.safetensors",
        "pytorch_bin": "https://huggingface.co/timm/mobilenetv4_conv_large.e600_r384_in1k/resolve/main/pytorch_model.bin",
    },
    "mobilenetv4_hybrid_medium.e200_r256_in12k_ft_in1k": {
        "repo": "https://huggingface.co/timm/mobilenetv4_hybrid_medium.e200_r256_in12k_ft_in1k",
        "safetensors": "https://huggingface.co/timm/mobilenetv4_hybrid_medium.e200_r256_in12k_ft_in1k/resolve/main/model.safetensors",
        "pytorch_bin": "https://huggingface.co/timm/mobilenetv4_hybrid_medium.e200_r256_in12k_ft_in1k/resolve/main/pytorch_model.bin",
    },
    "mobilenetv4_hybrid_large.e600_r384_in1k": {
        "repo": "https://huggingface.co/timm/mobilenetv4_hybrid_large.e600_r384_in1k",
        "safetensors": "https://huggingface.co/timm/mobilenetv4_hybrid_large.e600_r384_in1k/resolve/main/model.safetensors",
        "pytorch_bin": "https://huggingface.co/timm/mobilenetv4_hybrid_large.e600_r384_in1k/resolve/main/pytorch_model.bin",
    },
}


def get_variant_out_channels(variant: str) -> Tuple[int, int, int, int, int, int]:
    if variant not in MOBILENETV4_STAGE_CHANNELS:
        raise KeyError(f"Unknown variant={variant}.")
    return MOBILENETV4_STAGE_CHANNELS[variant]


def get_pretrained_download_paths(model_name: str) -> Dict[str, str]:
    if model_name not in TIMM_IMAGENET_PRETRAINED:
        raise KeyError(f"Unknown model_name={model_name}.")
    return TIMM_IMAGENET_PRETRAINED[model_name]


class MobileNetV4Encoder(nn.Module):
    """timm MobileNetV4 backbone as segmentation-style encoder."""

    def __init__(
        self,
        timm_name: str,
        out_channels: Tuple[int, int, int, int, int, int],
        depth: int = 5,
        in_channels: int = 3,
        pretrained: bool = False,
        hf_hub_id: Optional[str] = None,
        pretrained_path: Optional[str] = None,
        stem_stride: int = 2,
    ):
        super().__init__()
        if stem_stride not in (1, 2):
            raise ValueError(f"stem_stride must be 1 or 2, got {stem_stride}")
        self._timm_name = timm_name
        self._depth = depth
        self._out_channels = out_channels
        self._in_channels = in_channels
        self._stem_stride = stem_stride

        m = self._create_timm_model(timm_name, in_channels, pretrained, pretrained_path)

        self.conv_stem = m.conv_stem
        self.bn1 = m.bn1
        # Override the first downsampling convolution so the stem can stay at
        # full resolution (stem_stride=1). Weight shapes are unchanged, so
        # ImageNet pretrained kernels still load; only the spatial stride changes.
        if stem_stride == 1:
            self.conv_stem.stride = (1, 1)
        # Drop the classification expansion block, then keep only as many block
        # stages as the requested depth actually consumes. features layout is
        # [input, stem, blk0, blk1, ...]; to expose feature index `depth` we need
        # exactly (depth-1) block stages. Keeping deeper stages that the decoder
        # never reads leaves dead parameters -> DDP "unused parameters" crash.
        blocks = m.blocks[:-1]
        keep = max(1, depth - 1)
        self.blocks = blocks[:keep]

    @staticmethod
    def _create_timm_model(timm_name, in_channels, pretrained, pretrained_path):
        """Build the timm model, loading ImageNet weights robustly.

        Priority when ``pretrained`` is True:
          1. a local weights file (``pretrained_path``, a .safetensors/.pth on disk)
             -> passed to timm via the ``file`` overlay (which expects a LOCAL PATH,
             NOT an ``hf-hub:`` URL -- that was the previous FileNotFoundError bug);
          2. otherwise timm's default pretrained_cfg (downloads from the HuggingFace
             hub, needs network access or a warm HF cache).
        If loading fails (e.g. offline server with no cache), we warn and fall back
        to random initialization instead of crashing the whole training job.
        """
        if not pretrained:
            return timm.create_model(timm_name, features_only=False,
                                     pretrained=False, in_chans=in_channels)

        overlay = None
        if pretrained_path:
            if os.path.isfile(pretrained_path):
                overlay = {"file": pretrained_path}
            else:
                warnings.warn(
                    f"[mobilenetv4] pretrained_path '{pretrained_path}' not found; "
                    f"falling back to the HuggingFace hub default.")
        try:
            return timm.create_model(timm_name, features_only=False, pretrained=True,
                                     in_chans=in_channels, pretrained_cfg_overlay=overlay)
        except Exception as e:  # offline / missing checkpoint -> don't kill training
            warnings.warn(
                f"[mobilenetv4] failed to load pretrained weights for '{timm_name}' "
                f"({type(e).__name__}: {e}). Falling back to RANDOM init. To use "
                f"pretrained weights offline, download the .safetensors and pass "
                f"--mnv4_pretrained_path /path/to/weights.safetensors")
            return timm.create_model(timm_name, features_only=False,
                                     pretrained=False, in_chans=in_channels)

    def forward(self, x: torch.Tensor):
        # features[0] = input passthrough; features[1] = stem; then one entry per block stage.
        # UNet_SkinRetouch_MobilenetV4 (depth=5, stem_stride=1) uses skips feats[1..5]:
        #   /1, /2, /4, /8, /16
        features = [x]
        x = self.bn1(self.conv_stem(x))
        features.append(x)
        for blk in self.blocks:
            x = blk(x)
            features.append(x)
        return features[: self._depth + 1]

    def load_state_dict(self, state_dict, **kwargs):
        model_state = self.state_dict()
        filtered = {k: v for k, v in state_dict.items() if k in model_state and model_state[k].shape == v.shape}
        nn.Module.load_state_dict(self, filtered, strict=False)


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_HALF_MEAN = (0.5, 0.5, 0.5)
_HALF_STD = (0.5, 0.5, 0.5)


def _settings(hf_hub_id, mean, std):
    if hf_hub_id is None:
        return {}
    return {
        "imagenet": {
            "url": f"hf-hub:{hf_hub_id}",
            "input_space": "RGB",
            "input_range": [0, 1],
            "mean": mean,
            "std": std,
        }
    }


mobilenetv4_encoders = {
    "mobilenetv4_conv_small_035": {
        "encoder": MobileNetV4Encoder,
        "pretrained_settings": _settings("timm/mobilenetv4_conv_small_035.e400_r224_in1k", _IMAGENET_MEAN, _IMAGENET_STD),
        "params": {"timm_name": "mobilenetv4_conv_small_035", "out_channels": MOBILENETV4_STAGE_CHANNELS["conv_small_035"]},
    },
    "mobilenetv4_conv_small_050": {
        "encoder": MobileNetV4Encoder,
        "pretrained_settings": _settings("timm/mobilenetv4_conv_small_050.e3000_r224_in1k", _HALF_MEAN, _HALF_STD),
        "params": {"timm_name": "mobilenetv4_conv_small_050", "out_channels": MOBILENETV4_STAGE_CHANNELS["conv_small_050"]},
    },
    "mobilenetv4_conv_small": {
        "encoder": MobileNetV4Encoder,
        "pretrained_settings": _settings("timm/mobilenetv4_conv_small.e2400_r224_in1k", _IMAGENET_MEAN, _IMAGENET_STD),
        "params": {"timm_name": "mobilenetv4_conv_small", "out_channels": MOBILENETV4_STAGE_CHANNELS["conv_small"]},
    },
    "mobilenetv4_conv_medium": {
        "encoder": MobileNetV4Encoder,
        "pretrained_settings": _settings("timm/mobilenetv4_conv_medium.e500_r256_in1k", _IMAGENET_MEAN, _IMAGENET_STD),
        "params": {"timm_name": "mobilenetv4_conv_medium", "out_channels": MOBILENETV4_STAGE_CHANNELS["conv_medium"]},
    },
    "mobilenetv4_conv_large": {
        "encoder": MobileNetV4Encoder,
        "pretrained_settings": _settings("timm/mobilenetv4_conv_large.e600_r384_in1k", _IMAGENET_MEAN, _IMAGENET_STD),
        "params": {"timm_name": "mobilenetv4_conv_large", "out_channels": MOBILENETV4_STAGE_CHANNELS["conv_large"]},
    },
    "mobilenetv4_hybrid_medium": {
        "encoder": MobileNetV4Encoder,
        "pretrained_settings": _settings("timm/mobilenetv4_hybrid_medium.e200_r256_in12k_ft_in1k", _IMAGENET_MEAN, _IMAGENET_STD),
        "params": {"timm_name": "mobilenetv4_hybrid_medium", "out_channels": MOBILENETV4_STAGE_CHANNELS["hybrid_medium"]},
    },
    "mobilenetv4_hybrid_large": {
        "encoder": MobileNetV4Encoder,
        "pretrained_settings": _settings("timm/mobilenetv4_hybrid_large.e600_r384_in1k", _IMAGENET_MEAN, _IMAGENET_STD),
        "params": {"timm_name": "mobilenetv4_hybrid_large", "out_channels": MOBILENETV4_STAGE_CHANNELS["hybrid_large"]},
    },
}


def mobilenetv4(
    in_channels: int = 3,
    variant: str = "conv_small",
    pretrained: bool = False,
    depth: int = 5,
    pretrained_path: Optional[str] = None,
    stem_stride: int = 2,
) -> MobileNetV4Encoder:
    if variant not in TIMM_MODEL_NAMES:
        raise KeyError(f"Unknown variant={variant}. Choices: {list(TIMM_MODEL_NAMES.keys())}")
    timm_name = TIMM_MODEL_NAMES[variant]
    out_channels = MOBILENETV4_STAGE_CHANNELS[variant]
    hf_hub_id = TIMM_HF_HUB_ID.get(variant)
    return MobileNetV4Encoder(
        timm_name=timm_name,
        out_channels=out_channels,
        depth=depth,
        in_channels=in_channels,
        pretrained=pretrained,
        hf_hub_id=hf_hub_id,
        pretrained_path=pretrained_path,
        stem_stride=stem_stride,
    )
