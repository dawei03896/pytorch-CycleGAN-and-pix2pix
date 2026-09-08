#!/usr/bin/env python3
"""Smoke-test ``UNet_SkinRetouch_RepGhost`` using a random input tensor.

Examples
--------
python scripts/test_unet_repghost.py
python scripts/test_unet_repghost.py --variant repghostnet_1_0x --height 256 --width 384
python scripts/test_unet_repghost.py --deep-supervision --device cuda
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a random-tensor forward pass through UNet_SkinRetouch_RepGhost."
    )
    parser.add_argument("--variant", default="repghostnet_0_5x",
                        help="Key from models.repghost._REPGHOST_VARIANTS")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--n-channels", type=int, default=3)
    parser.add_argument("--n-classes", type=int, default=3)
    parser.add_argument("--deep-supervision", action="store_true")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.height <= 0 or args.width <= 0 or args.batch_size <= 0:
        parser.error("height, width, and batch-size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but CUDA is not available.")

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    try:
        from models.repghost import _REPGHOST_VARIANTS
        from models.unet_deploy import UNet_SkinRetouch_RepGhost
    except ImportError as exc:
        raise SystemExit(f"Could not import model dependencies: {exc}") from exc

    if args.variant not in _REPGHOST_VARIANTS:
        parser.error(
            f"unknown variant {args.variant!r}; choose one of: "
            + ", ".join(_REPGHOST_VARIANTS)
        )

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model = UNet_SkinRetouch_RepGhost(
        n_channels=args.n_channels,
        n_classes=args.n_classes,
        variant=args.variant,
        deep_supervision=args.deep_supervision,
    ).to(device).eval()
    x = torch.randn(
        args.batch_size, args.n_channels, args.height, args.width, device=device
    )

    with torch.no_grad():
        outputs = model(x)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)

    expected_shape = (args.batch_size, args.n_classes, args.height, args.width)
    print(f"variant : {args.variant}")
    print(f"input   : {tuple(x.shape)}")
    for index, output in enumerate(outputs):
        print(f"output[{index}]: {tuple(output.shape)}")
        if tuple(output.shape) != expected_shape:
            raise RuntimeError(
                f"output[{index}] shape {tuple(output.shape)} != {expected_shape}"
            )
        if not torch.isfinite(output).all():
            raise RuntimeError(f"output[{index}] contains NaN or Inf")

    print("OK: random-tensor forward pass completed.")


if __name__ == "__main__":
    main()
