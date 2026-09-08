"""MobileNetV4 encoder for the UNet_SkinRetouch decoders.

Self-contained backbone wrapper around timm's MobileNetV4, organised like
``models/repghost.py``: a backbone ``nn.Module`` plus a ``mobilenetv4(...)``
factory that ``models/unet_deploy.py`` can call directly as ``self.down``.

Feature layout (depth=5). With the default stem stride=2:
    features[0]  input        /1
    features[1]  stem         /2
    features[2]  blocks[0]    /4
    features[3]  blocks[1]    /8
    features[4]  blocks[2]    /16
    features[5]  blocks[3]    /32   (pre-expansion; classification block dropped)

With ``stem_stride=1`` every stage keeps 2x more resolution:
    /1, /1, /2, /4, /8, /16   -- this is what the full-resolution skin-retouch
    decoder consumes (skips feats[1..5]).

The final ConvBnAct classification expansion block (``blocks[-1]``) is always
dropped: for dense prediction the pre-expansion feature carries the same spatial
information at far fewer channels.

Custom variant ``conv_small_075`` (width 0.75) is registered with timm here
because upstream timm does not ship it.
"""

import os
import warnings
from typing import Dict, Optional, Tuple

import timm
import torch
import torch.nn as nn
from timm.models._registry import register_model
from timm.models.mobilenetv3 import _gen_mobilenet_v4


__all__ = [
    "MobileNetV4Encoder",
    "mobilenetv4",
    "mobilenetv4_encoders",
    "MOBILENETV4_STAGE_CHANNELS",
    "get_variant_out_channels",
]


# ─────────────────────────────────────────────────────────────────────────────
# Custom variants not present in upstream timm.
# Registered at import time so timm.create_model() can find them.
# ─────────────────────────────────────────────────────────────────────────────
if "mobilenetv4_conv_small_075" not in timm.list_models():
    @register_model
    def mobilenetv4_conv_small_075(pretrained: bool = False, **kwargs):
        return _gen_mobilenet_v4("mobilenetv4_conv_small_075", 0.75, pretrained=pretrained, **kwargs)


# Per-stage channels: (input, stem, /4or/2, /8or/4, /16or/8, /32or/16),
# i.e. (features[0..5]) with the classification expansion block excluded.
MOBILENETV4_STAGE_CHANNELS: Dict[str, Tuple[int, int, int, int, int, int]] = {
    "conv_small_035": (3, 32, 16, 24, 32, 48),
    "conv_small_050": (3, 32, 16, 32, 48, 64),
    "conv_small_075": (3, 32, 24, 48, 72, 96),
    "conv_small": (3, 32, 32, 64, 96, 128),
    # "conv_medium_small": (3, 32, 48, 80, 144, 192),
    "conv_medium": (3, 32, 48, 80, 160, 256),
    "conv_large": (3, 24, 48, 96, 192, 512),
    "hybrid_medium": (3, 32, 48, 80, 160, 256),
    "hybrid_large": (3, 24, 48, 96, 192, 512),
}


# Short variant key -> timm model name.
TIMM_MODEL_NAMES: Dict[str, str] = {
    "conv_small_035": "mobilenetv4_conv_small_035",
    "conv_small_050": "mobilenetv4_conv_small_050",
    "conv_small_075": "mobilenetv4_conv_small_075",
    "conv_small": "mobilenetv4_conv_small",
    "conv_medium": "mobilenetv4_conv_medium",
    # "conv_medium_small": "mobilenetv4_conv_medium_small",
    "conv_large": "mobilenetv4_conv_large",
    "hybrid_medium": "mobilenetv4_hybrid_medium",
    "hybrid_large": "mobilenetv4_hybrid_large",
}


# HuggingFace hub ids for ImageNet-pretrained weights (None where unavailable,
# e.g. the custom conv_small_075).
TIMM_HF_HUB_ID: Dict[str, Optional[str]] = {
    "conv_small_035": "timm/mobilenetv4_conv_small_035.e400_r224_in1k",
    "conv_small_050": "timm/mobilenetv4_conv_small_050.e3000_r224_in1k",
    "conv_small_075": None,
    "conv_small": "timm/mobilenetv4_conv_small.e2400_r224_in1k",
    "conv_medium": "timm/mobilenetv4_conv_medium.e500_r256_in1k",
    # "conv_medium_small": None,
    "conv_large": "timm/mobilenetv4_conv_large.e600_r384_in1k",
    "hybrid_medium": "timm/mobilenetv4_hybrid_medium.e200_r256_in12k_ft_in1k",
    "hybrid_large": "timm/mobilenetv4_hybrid_large.e600_r384_in1k",
}


def get_variant_out_channels(variant: str) -> Tuple[int, int, int, int, int, int]:
    if variant not in MOBILENETV4_STAGE_CHANNELS:
        raise KeyError(f"Unknown variant={variant!r}. "
                       f"Choices: {list(MOBILENETV4_STAGE_CHANNELS)}")
    return MOBILENETV4_STAGE_CHANNELS[variant]


class MobileNetV4Encoder(nn.Module):
    """timm MobileNetV4 backbone as a multi-scale segmentation encoder.

    Runs the stem and block stages manually, collecting one feature map per
    stage; the classification expansion block is dropped and stages deeper than
    ``depth`` are removed so no parameter is left unused (which would crash DDP).
    """

    def __init__(
        self,
        timm_name: str,
        out_channels: Tuple[int, int, int, int, int, int],
        depth: int = 5,
        in_channels: int = 3,
        pretrained: bool = False,
        pretrained_path: Optional[str] = None,
        stem_stride: int = 2,
    ):
        super().__init__()
        if stem_stride not in (1, 2):
            raise ValueError(f"stem_stride must be 1 or 2, got {stem_stride}")
        if depth < 1 or depth > 5:
            raise ValueError(f"depth must be in [1, 5], got {depth}")

        self._timm_name = timm_name
        self._depth = depth
        self._out_channels = out_channels
        self._in_channels = in_channels
        self._stem_stride = stem_stride

        m = self._create_timm_model(timm_name, in_channels, pretrained, pretrained_path)

        self.conv_stem = m.conv_stem
        self.bn1 = m.bn1
        # Keep the stem at full resolution when requested. Only the spatial
        # stride changes; kernel shapes are untouched so pretrained weights still
        # load.
        if stem_stride == 1:
            self.conv_stem.stride = (1, 1)

        # Drop the classification expansion block (blocks[-1]), then keep only as
        # many block stages as ``depth`` consumes. features layout is
        # [input, stem, blk0, blk1, ...]; exposing feature index ``depth`` needs
        # exactly ``depth - 1`` block stages.
        blocks = m.blocks[:-1]
        keep = max(1, depth - 1)
        self.blocks = blocks[:keep]

    # Preferred weight filenames when pretrained_path is a directory (HF snapshot).
    _WEIGHT_FILENAMES = ("model.safetensors", "pytorch_model.bin")

    @classmethod
    def _resolve_weights_file(cls, pretrained_path):
        """Return a concrete weights FILE from ``pretrained_path``.

        Accepts either a file (used as-is) or a directory (an HF snapshot): in the
        directory case, look for model.safetensors / pytorch_model.bin inside.
        Returns None if nothing usable is found.
        """
        if not pretrained_path:
            return None
        if os.path.isfile(pretrained_path):
            return pretrained_path
        if os.path.isdir(pretrained_path):
            for name in cls._WEIGHT_FILENAMES:
                candidate = os.path.join(pretrained_path, name)
                if os.path.isfile(candidate):
                    return candidate
        return None

    @classmethod
    def _create_timm_model(cls, timm_name, in_channels, pretrained, pretrained_path):
        """Build the timm model, loading ImageNet weights robustly.

        When ``pretrained`` is True:
          1. a local weights ``pretrained_path`` is passed via timm's ``file``
             overlay (expects a LOCAL PATH, not an ``hf-hub:`` URL). The path may
             be the weights FILE itself, or a DIRECTORY containing
             model.safetensors / pytorch_model.bin (HF snapshot layout);
          2. otherwise timm's default pretrained_cfg downloads from the hub.
        On any failure (offline, missing checkpoint, or a variant with no
        published weights such as conv_small_075) we warn and fall back to random
        init instead of crashing training.
        """
        if not pretrained:
            return timm.create_model(timm_name, features_only=False,
                                     pretrained=False, in_chans=in_channels)

        overlay = None
        if pretrained_path:
            weights_file = cls._resolve_weights_file(pretrained_path)
            if weights_file is not None:
                overlay = {"file": weights_file}
                print(f"[mobilenetv4] loading local pretrained weights: {weights_file}",
                      flush=True)
            else:
                warnings.warn(
                    f"[mobilenetv4] pretrained_path '{pretrained_path}' has no usable "
                    f"weights (expected a file, or a dir with one of "
                    f"{cls._WEIGHT_FILENAMES}); falling back to the HuggingFace hub default.")
        try:
            return timm.create_model(timm_name, features_only=False, pretrained=True,
                                     in_chans=in_channels, pretrained_cfg_overlay=overlay)
        except Exception as e:  # offline / missing checkpoint -> don't kill training
            warnings.warn(
                f"[mobilenetv4] failed to load pretrained weights for '{timm_name}' "
                f"({type(e).__name__}: {e}). Falling back to RANDOM init. To use "
                f"pretrained weights offline, download the .safetensors and pass "
                f"its local path as pretrained_path.")
            return timm.create_model(timm_name, features_only=False,
                                     pretrained=False, in_chans=in_channels)

    def forward(self, x: torch.Tensor):
        # features[0] = input passthrough; features[1] = stem; then one per block.
        features = [x]
        x = self.bn1(self.conv_stem(x))
        features.append(x)
        for blk in self.blocks:
            x = blk(x)
            features.append(x)
        return features[: self._depth + 1]

    def load_state_dict(self, state_dict, **kwargs):
        """Tolerant load: accept a full timm classification state dict and drop
        keys absent here (expansion block, conv_head, classifier) or mismatched.
        """
        model_state = self.state_dict()
        filtered = {
            k: v for k, v in state_dict.items()
            if k in model_state and model_state[k].shape == v.shape
        }
        nn.Module.load_state_dict(self, filtered, strict=False)


# ─────────────────────────────────────────────────────────────────────────────
# Registry (segmentation-models-pytorch style; kept for parity / external use).
# ─────────────────────────────────────────────────────────────────────────────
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
    TIMM_MODEL_NAMES[variant]: {
        "encoder": MobileNetV4Encoder,
        "pretrained_settings": _settings(
            TIMM_HF_HUB_ID[variant],
            _HALF_MEAN if variant in ("conv_small_050", "conv_small_075") else _IMAGENET_MEAN,
            _HALF_STD if variant in ("conv_small_050", "conv_small_075") else _IMAGENET_STD,
        ),
        "params": {
            "timm_name": TIMM_MODEL_NAMES[variant],
            "out_channels": MOBILENETV4_STAGE_CHANNELS[variant],
        },
    }
    for variant in TIMM_MODEL_NAMES
}


def mobilenetv4(
    in_channels: int = 3,
    variant: str = "conv_small",
    pretrained: bool = False,
    depth: int = 5,
    pretrained_path: Optional[str] = None,
    stem_stride: int = 2,
) -> MobileNetV4Encoder:
    """Factory used by ``models/unet_deploy.py`` (``self.down = mobilenetv4(...)``)."""
    if variant not in TIMM_MODEL_NAMES:
        raise KeyError(f"Unknown variant={variant!r}. Choices: {list(TIMM_MODEL_NAMES)}")
    return MobileNetV4Encoder(
        timm_name=TIMM_MODEL_NAMES[variant],
        out_channels=MOBILENETV4_STAGE_CHANNELS[variant],
        depth=depth,
        in_channels=in_channels,
        pretrained=pretrained,
        pretrained_path=pretrained_path,
        stem_stride=stem_stride,
    )
