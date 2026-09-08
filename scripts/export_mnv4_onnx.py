#!/usr/bin/env python3
"""Export ``IFNet_Mobile_SkinRetouch_MobilenetV4`` to ONNX.

Default mode exports **flow only** (single input ``real_A`` -> ``flow``), matching
``export2onnx.py`` / ``inference.py``: the warp formula is applied outside the
ONNX graph on the device.

Examples
--------
  # flow-only (recommended for mobile deployment)
  python scripts/export_mnv4_onnx.py \\
      --ckpt checkpoints/retouchs_pix2pix_video_mnv4_20260707/latest_net_G.pth \\
      --output checkpoints/retouchs_pix2pix_video_mnv4_20260707/latest_net_G.onnx \\
      --height 544 --width 544

  # full IFNet: real_A + base_A -> merged + flow
  python scripts/export_mnv4_onnx.py --mode full --ckpt ... --output ...

  # dynamic H/W + torch/onnx numeric check
  python scripts/export_mnv4_onnx.py --ckpt ... --output ... --dynamic --verify
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

try:
    import onnx
    from onnxsim import simplify
except ImportError as e:
    raise SystemExit("Please install: pip install onnx onnxsim") from e

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.unet_deploy import IFNet_Mobile_SkinRetouch_MobilenetV4


class IFNet_Mobile_SkinRetouch_MobilenetV4_FlowONNX(nn.Module):
    """ONNX wrapper: single input -> flow field (no warp)."""

    def __init__(self, variant="conv_small", pretrained=False, pretrained_path=None):
        super().__init__()
        self.net = IFNet_Mobile_SkinRetouch_MobilenetV4(
            input_nc=3, deep_supervision=False, variant=variant,
            pretrained=pretrained, pretrained_path=pretrained_path,
        )

    def forward(self, real_A):
        return self.net.block_stu(real_A)


class IFNet_Mobile_SkinRetouch_MobilenetV4_FullONNX(nn.Module):
    """ONNX wrapper: real_A + base_A -> merged + flow (full IFNet)."""

    def __init__(self, variant="conv_small", pretrained=False, pretrained_path=None):
        super().__init__()
        self.net = IFNet_Mobile_SkinRetouch_MobilenetV4(
            input_nc=3, deep_supervision=False, variant=variant,
            pretrained=pretrained, pretrained_path=pretrained_path,
        )

    def forward(self, real_A, base_A):
        return self.net(real_A, base_A)


def _strip_module_prefix(state_dict: dict) -> dict:
    if not any(k.startswith("module.") for k in state_dict):
        return state_dict
    return {k[len("module."):]: v for k, v in state_dict.items()}


def load_generator_weights(model: nn.Module, ckpt_path: str, strict: bool = True) -> None:
    """Load a training checkpoint (``*_net_G.pth``) into the export wrapper."""
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = _strip_module_prefix(state)

    # Checkpoint keys are from IFNet_Mobile_SkinRetouch_MobilenetV4 (block_stu.*)
    if isinstance(model, (IFNet_Mobile_SkinRetouch_MobilenetV4_FlowONNX,
                          IFNet_Mobile_SkinRetouch_MobilenetV4_FullONNX)):
        target = model.net
    else:
        target = model

    missing, unexpected = target.load_state_dict(state, strict=strict)
    if missing:
        print(f"[load] missing keys ({len(missing)}): {missing[:8]}{'...' if len(missing) > 8 else ''}")
    if unexpected:
        print(f"[load] unexpected keys ({len(unexpected)}): {unexpected[:8]}{'...' if len(unexpected) > 8 else ''}")


def _convert_syncbn(module: nn.Module) -> nn.Module:
    """SyncBatchNorm -> BatchNorm2d for safer CPU/ONNX export."""
    for name, child in module.named_children():
        if isinstance(child, nn.SyncBatchNorm):
            bn = nn.BatchNorm2d(
                child.num_features, child.eps, child.momentum,
                affine=child.affine, track_running_stats=child.track_running_stats,
            )
            bn.load_state_dict(child.state_dict())
            setattr(module, name, bn)
        else:
            _convert_syncbn(child)
    return module


def export_onnx(
    model: nn.Module,
    output_path: str,
    height: int,
    width: int,
    mode: str = "flow",
    opset: int = 11,
    dynamic: bool = False,
    simplify_model: bool = True,
) -> str:
    model.eval()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)

    if mode == "flow":
        dummy = (torch.randn(1, 3, height, width),)
        input_names = ["real_A"]
        output_names = ["flow"]
    else:
        dummy = (torch.randn(1, 3, height, width), torch.rand(1, 3, height, width))
        input_names = ["real_A", "base_A"]
        output_names = ["merged", "flow"]

    dynamic_axes = None
    if dynamic:
        if mode == "flow":
            dynamic_axes = {
                "real_A": {0: "batch", 2: "height", 3: "width"},
                "flow": {0: "batch", 2: "height", 3: "width"},
            }
        else:
            dynamic_axes = {
                "real_A": {0: "batch", 2: "height", 3: "width"},
                "base_A": {0: "batch", 2: "height", 3: "width"},
                "merged": {0: "batch", 2: "height", 3: "width"},
                "flow": {0: "batch", 2: "height", 3: "width"},
            }

    print(f"[export] torch.onnx.export -> {output_path}")
    print(f"         mode={mode}  input={height}x{width}  opset={opset}  dynamic={dynamic}")
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            output_path,
            export_params=True,
            verbose=False,
            input_names=input_names,
            output_names=output_names,
            opset_version=opset,
            do_constant_folding=True,
            dynamic_axes=dynamic_axes,
        )

    out_path = output_path
    if simplify_model:
        simp_path = output_path.replace(".onnx", "_simple.onnx")
        print(f"[export] onnxsim simplify -> {simp_path}")
        onnx_model = onnx.load(output_path)
        model_simp, check = simplify(onnx_model)
        if not check:
            print("[export] WARNING: onnxsim check failed, keeping raw ONNX only")
        else:
            onnx.save(model_simp, simp_path)
            out_path = simp_path
    return out_path


def verify_torch_onnx(model: nn.Module, onnx_path: str, height: int, width: int, mode: str = "flow"):
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    real_A = torch.randn(1, 3, height, width)
    model.eval()
    with torch.no_grad():
        if mode == "flow":
            t_out = model(real_A).numpy()
            feed = {sess.get_inputs()[0].name: real_A.numpy()}
            o_out = sess.run(None, feed)[0]
            name = "flow"
        else:
            base_A = torch.rand(1, 3, height, width)
            t_merged, t_flow = model(real_A, base_A)
            feed = {
                sess.get_inputs()[0].name: real_A.numpy(),
                sess.get_inputs()[1].name: base_A.numpy(),
            }
            o_merged, o_flow = sess.run(None, feed)
            for name, t_out, o_out in (("merged", t_merged, o_merged), ("flow", t_flow, o_flow)):
                diff = np.abs(t_out.numpy() - o_out)
                ok = np.allclose(t_out.numpy(), o_out, rtol=1e-3, atol=1e-4)
                print(f"[verify] {name:6s} max_abs={diff.max():.3e} mean_abs={diff.mean():.3e} {'OK' if ok else 'DIFF'}")
            return

    diff = np.abs(t_out - o_out)
    ok = np.allclose(t_out, o_out, rtol=1e-3, atol=1e-4)
    print(f"[verify] {name:6s} max_abs={diff.max():.3e} mean_abs={diff.mean():.3e} {'OK' if ok else 'DIFF'}")


def main():
    parser = argparse.ArgumentParser(description="Export IFNet_Mobile_SkinRetouch_MobilenetV4 to ONNX")
    parser.add_argument("--ckpt", type=str, required=True,
                        help="path to *_net_G.pth training checkpoint")
    parser.add_argument("--output", type=str, default="",
                        help="output .onnx path (default: <ckpt>.onnx)")
    parser.add_argument("--mode", type=str, default="flow", choices=["flow", "full"],
                        help="flow: real_A->flow (default); full: real_A+base_A->merged+flow")
    parser.add_argument("--variant", type=str, default="conv_small",
                        help="MobileNetV4 encoder variant (must match training)")
    parser.add_argument("--height", type=int, default=544, help="dummy/export height")
    parser.add_argument("--width", type=int, default=544, help="dummy/export width")
    parser.add_argument("--opset", type=int, default=11)
    parser.add_argument("--dynamic", action="store_true",
                        help="export dynamic batch/height/width axes")
    parser.add_argument("--no-simplify", action="store_true", help="skip onnxsim")
    parser.add_argument("--skip-if-exists", action="store_true",
                        help="skip export when *_simple.onnx already exists")
    parser.add_argument("--verify", action="store_true",
                        help="run torch vs onnx numeric comparison after export")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    if not os.path.isfile(args.ckpt):
        raise FileNotFoundError(f"checkpoint not found: {args.ckpt}")

    output_path = args.output or os.path.splitext(args.ckpt)[0] + ".onnx"
    simple_path = output_path.replace(".onnx", "_simple.onnx")

    if args.skip_if_exists and os.path.isfile(simple_path):
        print(f"[export] reuse existing: {simple_path}")
        if args.verify:
            if args.mode == "flow":
                model = IFNet_Mobile_SkinRetouch_MobilenetV4_FlowONNX(variant=args.variant)
            else:
                model = IFNet_Mobile_SkinRetouch_MobilenetV4_FullONNX(variant=args.variant)
            load_generator_weights(model, args.ckpt, strict=True)
            model = _convert_syncbn(model)
            model.to(args.device).eval()
            verify_torch_onnx(model, simple_path, args.height, args.width, args.mode)
        return simple_path

    if args.mode == "flow":
        model = IFNet_Mobile_SkinRetouch_MobilenetV4_FlowONNX(variant=args.variant)
    else:
        model = IFNet_Mobile_SkinRetouch_MobilenetV4_FullONNX(variant=args.variant)

    load_generator_weights(model, args.ckpt, strict=True)
    model = _convert_syncbn(model)
    model.to(args.device).eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] variant={args.variant}  mode={args.mode}  params={n_params / 1e6:.2f}M")

    final_path = export_onnx(
        model,
        output_path=output_path,
        height=args.height,
        width=args.width,
        mode=args.mode,
        opset=args.opset,
        dynamic=args.dynamic,
        simplify_model=not args.no_simplify,
    )
    print(f"[export] done: {final_path}")

    if args.verify:
        verify_torch_onnx(model, final_path, args.height, args.width, args.mode)

    return final_path


if __name__ == "__main__":
    main()
