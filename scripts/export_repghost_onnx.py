#!/usr/bin/env python3
"""Export ``UNet_SkinRetouch_RepGhost`` to ONNX.

Examples
--------
python scripts/export_repghost_onnx.py \
    --ckpt checkpoints/retouch/latest_net_G.pth \
    --output checkpoints/retouch/latest_net_G.onnx \
    --variant repghostnet_0_5x --height 256 --width 256

python scripts/export_repghost_onnx.py --ckpt path/to/model.pth --dynamic --verify
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.repghost import _REPGHOST_VARIANTS
from models.mobileone import MobileOneBlock
from models.repvgg import RepVGGBlock
from models.unet_deploy import (
    UNet_SkinRetouch_RepGhost,
    UNet_SkinRetouch_Mobile_Video,
    UNet_RepVGG_Video,
    UNet_Wrinkle_Video_Up,
    IFNet_Mobile_SkinRetouch_RepGhostNet,
)


class RepGhostFlowONNX(nn.Module):
    """ONNX wrapper with a single input: ``real_A -> flow``."""

    def __init__(self, n_channels: int, n_classes: int, variant: str, deploy: bool,
                 inference_mode: bool, arch: str = "mv4_video", use_se: bool = False):
        super().__init__()
        if arch == "repvgg_video":
            # Pure-RepVGG U-Net video model: single input/output, no encoder
            # variant / inference_mode. Built in training form (deploy=False) so
            # the checkpoint loads, then reparameterize_repvgg() fuses the branches.
            self.net = UNet_RepVGG_Video(
                n_channels=n_channels,
                n_classes=n_classes,
                deep_supervision=False,
                deploy=deploy,
                use_se=use_se,
                init_weights=True,
            )
        elif arch == "repvgg_up_video":
            self.net = UNet_Wrinkle_Video_Up(
                n_channels=n_channels,
                n_classes=n_classes,
                deep_supervision=False,
                inference_mode=inference_mode,
                deploy=deploy,
                use_se=use_se,
                init_weights=True,
            )
        else:  # "mv4_video" (default)
            # Build the MV4 video flow net via its IFNet wrapper (the single place
            # that decides which UNet the RepGhostNet-family generator uses), then
            # export only the flow sub-net: real_A -> flow. deploy/inference_mode
            # are ignored (the timm MobileNetV4 encoder has no reparameterization).
            ifnet = IFNet_Mobile_SkinRetouch_RepGhostNet(
                input_nc=n_channels,
                deep_supervision=False,
                inference_mode=inference_mode,
                variant=variant,
            )
            self.net = ifnet.block_stu

    def forward(self, real_A: torch.Tensor) -> torch.Tensor:
        return self.net(real_A)


def _strip_prefix(state_dict: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    return {
        key[len(prefix):] if key.startswith(prefix) else key: value
        for key, value in state_dict.items()
    }


def load_weights(model: RepGhostFlowONNX, ckpt_path: str, strict: bool) -> None:
    """Load either a bare UNet checkpoint or an IFNet ``block_stu.*`` checkpoint."""
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint format: {type(state)!r}")

    state = _strip_prefix(state, "module.")
    if any(key.startswith("block_stu.") for key in state):
        state = _strip_prefix(state, "block_stu.")
    elif any(key.startswith("net.") for key in state):
        state = _strip_prefix(state, "net.")

    incompatible = model.net.load_state_dict(state, strict=strict)
    if incompatible.missing_keys:
        print(f"[load] missing ({len(incompatible.missing_keys)}): {incompatible.missing_keys[:8]}")
    if incompatible.unexpected_keys:
        print(f"[load] unexpected ({len(incompatible.unexpected_keys)}): {incompatible.unexpected_keys[:8]}")


def reparameterize_repvgg(model: nn.Module) -> int:
    """Fuse decoder RepVGG Conv+BN branches in-place for inference export."""
    blocks = [module for module in model.modules() if isinstance(module, RepVGGBlock)]
    for block in blocks:
        block.switch_to_deploy()
    return len(blocks)


def reparameterize_mobileone(model: nn.Module) -> int:
    """Fuse decoder MobileOne multi-branch blocks in-place for ONNX export."""
    blocks = [module for module in model.modules() if isinstance(module, MobileOneBlock)]
    for block in blocks:
        block.reparameterize()
    return len(blocks)


def export_onnx(model: nn.Module, args: argparse.Namespace) -> str:
    output_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    dummy = torch.randn(1, args.n_channels, args.height, args.width, device=args.device)
    dynamic_axes = None
    if args.dynamic:
        dynamic_axes = {
            "real_A": {0: "batch", 2: "height", 3: "width"},
            "flow": {0: "batch", 2: "height", 3: "width"},
        }

    print(f"[export] {output_path}")
    with torch.no_grad():
        torch.onnx.export(
            model, dummy, output_path,
            input_names=["real_A"], output_names=["flow"],
            opset_version=args.opset, export_params=True, do_constant_folding=True,
            dynamic_axes=dynamic_axes,
        )
    if args.no_simplify:
        return output_path

    try:
        import onnx
        from onnxsim import simplify
    except ImportError as exc:
        print(f"[export] skip simplification ({exc})")
        return output_path

    simple_path = output_path.removesuffix(".onnx") + "_simple.onnx"
    simplified, valid = simplify(onnx.load(output_path))
    if not valid:
        print("[export] WARNING: simplified model validation failed; keeping raw ONNX")
        return output_path
    onnx.save(simplified, simple_path)
    print(f"[export] simplified: {simple_path}")
    return simple_path


_IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def _validation_inputs(args: argparse.Namespace):
    """Yield (source_name, normalized_model_input, original_base_image)."""
    image_paths = []
    if args.val_dir:
        val_dir = Path(args.val_dir)
        if val_dir.is_dir():
            image_paths = sorted(
                path for path in val_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
            )[:args.max_verify_images]
            if not image_paths:
                print(f"[verify] no readable images under {val_dir}; using random input")
        else:
            print(f"[verify] validation directory not found: {val_dir}; using random input")

    if image_paths:
        if args.n_channels != 3:
            raise ValueError("--val-dir image verification currently requires --n-channels 3")
        resampling = getattr(Image, "Resampling", Image).BILINEAR
        for path in image_paths:
            with Image.open(path) as image:
                image = image.convert("RGB").resize((args.width, args.height), resampling)
                array = np.asarray(image, dtype=np.float32) / 255.0
            base = torch.from_numpy(array.transpose(2, 0, 1)).unsqueeze(0)
            model_input = base * 2.0 - 1.0
            yield str(path), model_input.to(args.device), base.to(args.device)
        return

    for index in range(args.random_verify_count):
        base = torch.rand(1, args.n_channels, args.height, args.width, device=args.device)
        yield f"random[{index}]", base * 2.0 - 1.0, base


def _apply_flow(base_image: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Apply the IFNet retouch formula in the [0, 1] image domain."""
    return (1.0 - 2.0 * flow) * base_image * base_image + 2.0 * flow * base_image


def _save_output_comparison(base_image: np.ndarray, torch_flow: np.ndarray,
                            onnx_flow: np.ndarray, output_dir: Path,
                            index: int, source: str) -> Path:
    """Save original | PyTorch result | ONNX result as a side-by-side JPEG."""
    def to_uint8(output: np.ndarray) -> np.ndarray:
        image = output[0].transpose(1, 2, 0)
        if image.shape[2] == 1:
            image = np.repeat(image, 3, axis=2)
        elif image.shape[2] != 3:
            raise ValueError(
                f"comparison image requires 1 or 3 output channels, got {image.shape[2]}"
            )
        return (np.clip(image, 0.0, 1.0) * 255.0).round().astype(np.uint8)

    original = to_uint8(base_image)
    torch_image = to_uint8(_apply_flow(base_image, torch_flow))
    onnx_image = to_uint8(_apply_flow(base_image, onnx_flow))
    comparison = np.concatenate((original, torch_image, onnx_image), axis=1)
    source_name = Path(source).stem or "random"
    save_path = output_dir / f"{index:04d}_{source_name}_origin_torch_onnx.jpg"
    Image.fromarray(comparison).save(save_path, quality=95)
    return save_path


def verify(model: nn.Module, onnx_path: str, args: argparse.Namespace) -> None:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit(f"ONNXRuntime is required for --verify: {exc}") from exc

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    all_ok = True
    max_abs = 0.0
    mean_abs = []
    compare_dir = Path(args.compare_dir) if args.compare_dir else None
    if compare_dir:
        compare_dir.mkdir(parents=True, exist_ok=True)
        print(f"[verify] saving original | PyTorch | ONNX comparisons to {compare_dir}")
    for index, (source, x, base) in enumerate(_validation_inputs(args)):
        with torch.no_grad():
            torch_flow = model(x).cpu().numpy()
        onnx_flow = session.run(None, {"real_A": x.cpu().numpy()})[0]
        base_image = base.cpu().numpy()
        torch_result = _apply_flow(base_image, torch_flow)
        onnx_result = _apply_flow(base_image, onnx_flow)
        diff = np.abs(torch_result - onnx_result)
        current_max = float(diff.max())
        current_mean = float(diff.mean())
        ok = np.allclose(torch_flow, onnx_flow, rtol=1e-3, atol=1e-4)
        if compare_dir:
            _save_output_comparison(base_image, torch_flow, onnx_flow, compare_dir, index, source)
        status = "OK" if ok else "DIFF"
        print(f"[verify] {source}: result_max_abs={current_max:.3e} "
              f"result_mean_abs={current_mean:.3e} {status}")
        max_abs = max(max_abs, current_max)
        mean_abs.append(current_mean)
        all_ok = all_ok and ok
    print(f"[verify] summary: result_max_abs={max_abs:.3e} "
          f"result_mean_abs={np.mean(mean_abs):.3e}")
    if not all_ok:
        raise RuntimeError("PyTorch and ONNX flow outputs differ beyond tolerance")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export UNet_SkinRetouch_RepGhost to ONNX")
    parser.add_argument("--ckpt", default="", help="optional UNet or IFNet generator checkpoint")
    parser.add_argument("--output", default="", help="output .onnx")
    parser.add_argument("--arch", default="mv4_video", choices=["mv4_video", "repvgg_video", "repvgg_up_video"],
                        help="generator architecture to export: 'mv4_video' (MobileNetV4 IFNet, "
                             "default) or 'repvgg_video' (pure-RepVGG UNet_RepVGG_Video)")
    parser.add_argument("--use-se", action="store_true",
                        help="repvgg_video only: build the RepVGG blocks with Squeeze-Excite")
    parser.add_argument("--variant", default="repghostnet_0_5x", )   # choices=sorted(_REPGHOST_VARIANTS)
    parser.add_argument("--height", type=int, default=144)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--n-channels", type=int, default=3)
    parser.add_argument("--n-classes", type=int, default=3)
    parser.add_argument("--opset", type=int, default=11)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--deploy", action="store_true",
                        help="deprecated; weights are loaded in training form then reparameterized")
    parser.add_argument("--inference-mode", action="store_true",
                        help="build the model in inference/deploy mode from the start (skip manual reparameterization)")
    parser.add_argument("--dynamic", action="store_true", help="make batch/height/width dynamic")
    parser.add_argument("--no-simplify", action="store_true")
    parser.add_argument("--verify", action="store_true",
                        help="compare reparameterized PyTorch and ONNX outputs")
    parser.add_argument("--val-dir", default="",
                        help="optional validation-image folder; uses random tensors when absent or empty")
    parser.add_argument("--max-verify-images", type=int, default=16,
                        help="maximum validation images to compare")
    parser.add_argument("--random-verify-count", type=int, default=1,
                        help="random inputs to compare when --val-dir has no images")
    parser.add_argument("--compare-dir", default="",
                        help="directory for original | PyTorch | ONNX retouch-result JPEGs")
    parser.add_argument("--non-strict", action="store_true", help="allow missing/unexpected checkpoint keys")
    args = parser.parse_args()

    if args.height <= 0 or args.width <= 0:
        parser.error("height and width must be positive")
    if args.max_verify_images <= 0 or args.random_verify_count <= 0:
        parser.error("verification image counts must be positive")
    if (args.val_dir or args.compare_dir) and not args.verify:
        args.verify = True
        print("[verify] enabled automatically because --val-dir or --compare-dir was provided")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but CUDA is not available")
    if not args.output:
        args.output = (
            os.path.splitext(args.ckpt)[0] + ".onnx"
            if args.ckpt else f"repghost_{args.variant}.onnx"
        )

    # A training checkpoint contains Conv+BN RepGhost branches. Load it before
    # convert_to_deploy() fuses those branches into deploy convolutions.
    if args.deploy:
        print("[deploy] --deploy is unnecessary; loading training-form weights before fusion")
    model = RepGhostFlowONNX(
        args.n_channels, args.n_classes, args.variant,
        deploy=False, inference_mode=args.inference_mode,
        arch=args.arch, use_se=args.use_se,
    ).to(args.device).eval()
    if args.ckpt and os.path.isfile(args.ckpt):
        load_weights(model, args.ckpt, strict=not args.non_strict)
    elif args.ckpt:
        print(f"[load] checkpoint not found: {args.ckpt}; exporting randomly initialized weights")
    else:
        print("[load] no checkpoint supplied; exporting randomly initialized weights")

    # Fuse training-time branches only after loading weights: checkpoints contain
    # the unfused Conv+BN parameters. RepGhost is the encoder and RepVGG blocks
    # are used by the decoder.
    down = getattr(model.net, 'down', None)
    if down is not None and hasattr(down, 'convert_to_deploy'):
        print("[deploy] reparameterizing RepGhost encoder")
        down.convert_to_deploy()
    elif down is not None:
        print(f"[deploy] encoder ({type(down).__name__}) has no convert_to_deploy; skipping")
    else:
        print("[deploy] model has no encoder .down (e.g. UNet_RepVGG_Video); skipping")
    repvgg_count = reparameterize_repvgg(model.net)
    print(f"[deploy] reparameterizing {repvgg_count} RepVGG decoder blocks")
    mobileone_count = reparameterize_mobileone(model.net)
    print(f"[deploy] reparameterizing {mobileone_count} MobileOne decoder blocks")
    n_params = sum(parameter.numel() for parameter in model.parameters())
    print(f"[model] arch={args.arch} variant={args.variant} params={n_params / 1e6:.2f}M")

    onnx_path = export_onnx(model, args)
    print(f"[export] done: {onnx_path}")
    if args.verify:
        verify(model, onnx_path, args)


if __name__ == "__main__":
    main()
