#!/usr/bin/env python3
"""Debug / smoke-test ``MobileNetV4Encoder`` with a random-noise tensor.

Prints:
  - module tree (stem + kept block stages)
  - per-layer parameter counts
  - feature-map shapes after stem and each block stage
  - optional side-by-side comparison of ``stem_stride=1`` vs ``stem_stride=2``

Examples
--------
  # default: conv_small, stem_stride=1, 544x544 noise on CPU
  python scripts/test_timm_mobilenetv4.py

  # half-res stem (original ImageNet layout)
  python scripts/test_timm_mobilenetv4.py --stem-stride 2

  # compare both strides + dump full module tree
  python scripts/test_timm_mobilenetv4.py --compare-strides --verbose

  # load local pretrained weights on GPU
  python scripts/test_timm_mobilenetv4.py --pretrained \\
      --pretrained-path /path/to/model.safetensors --device cuda
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import torch
import torch.nn as nn


def _load_module(repo_root: Path):
    module_path = repo_root / "models" / "timm_mobilenetv4.py"
    spec = importlib.util.spec_from_file_location("timm_mobilenetv4_local", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec from: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _fmt_params(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _scale_label(h_in: int, h_out: int) -> str:
    if h_out <= 0:
        return "?"
    ratio = h_in / h_out
    if abs(ratio - round(ratio)) < 1e-3:
        return f"/{int(round(ratio))}"
    return f"x{ratio:.2f}"


def print_structure(model: nn.Module, verbose: bool = False) -> None:
    """Print stem / block-stage layout and optional full named-module tree."""
    print("=" * 72)
    print("MobileNetV4Encoder structure")
    print("=" * 72)
    print(f"  timm_name   : {getattr(model, '_timm_name', '?')}")
    print(f"  depth       : {getattr(model, '_depth', '?')}")
    print(f"  stem_stride : {getattr(model, '_stem_stride', '?')}")
    print(f"  out_channels: {getattr(model, '_out_channels', '?')}")
    print(f"  in_channels : {getattr(model, '_in_channels', '?')}")
    print(f"  total params: {_fmt_params(_count_params(model))}")
    print()

    stem = model.conv_stem
    print(f"[stem] {stem}")
    print(f"       stride={getattr(stem, 'stride', None)}  "
          f"kernel={getattr(stem, 'kernel_size', None)}  "
          f"padding={getattr(stem, 'padding', None)}  "
          f"params={_fmt_params(_count_params(stem) + _count_params(model.bn1))}")
    print(f"[bn1]  {model.bn1}")
    print()

    print(f"[blocks] kept stages = {len(model.blocks)}  "
          f"(classification expansion block already stripped)")
    for i, stage in enumerate(model.blocks):
        n_layers = len(stage) if isinstance(stage, nn.Sequential) else 1
        print(f"  blocks[{i}]  type={type(stage).__name__}  "
              f"layers={n_layers}  params={_fmt_params(_count_params(stage))}")
        if verbose and isinstance(stage, nn.Sequential):
            for j, layer in enumerate(stage):
                print(f"    [{j}] {layer}")
    print()

    if verbose:
        print("-" * 72)
        print("full named_modules() tree")
        print("-" * 72)
        for name, mod in model.named_modules():
            if name == "":
                continue
            # skip leaf-less containers already printed above when too noisy
            print(f"  {name}: {type(mod).__name__}")
        print()


def run_forward(model: nn.Module, x: torch.Tensor, title: str) -> list:
    """Forward random noise and print per-stage feature shapes."""
    model.eval()
    with torch.no_grad():
        feats = model(x)

    h_in, w_in = x.shape[2], x.shape[3]
    print("=" * 72)
    print(title)
    print("=" * 72)
    print(f"  input : {tuple(x.shape)}  dtype={x.dtype}  device={x.device}")
    print(f"  #feats: {len(feats)}  (expect depth+1 = {getattr(model, '_depth', '?') + 1})")
    print()
    print(f"  {'idx':>3}  {'shape':<28}  {'scale':>6}  {'ch_ok':>5}  {'mean':>8}  {'std':>8}")
    expected_ch = getattr(model, "_out_channels", None)
    for i, feat in enumerate(feats):
        scale = _scale_label(h_in, feat.shape[2])
        ch = feat.shape[1]
        ch_ok = "-"
        if expected_ch is not None and i < len(expected_ch):
            ch_ok = "OK" if ch == expected_ch[i] else f"!={expected_ch[i]}"
        print(f"  {i:3d}  {str(tuple(feat.shape)):<28}  {scale:>6}  {ch_ok:>5}  "
              f"{feat.float().mean().item():8.4f}  {feat.float().std().item():8.4f}")
    print()
    return feats


def step_through_internals(model: nn.Module, x: torch.Tensor) -> None:
    """Manually replay forward, printing tensor shape after every internal op."""
    print("=" * 72)
    print("step-through forward (internal tensors)")
    print("=" * 72)
    print(f"  [0] input          {tuple(x.shape)}")

    with torch.no_grad():
        y = model.conv_stem(x)
        print(f"  [ ] conv_stem      {tuple(y.shape)}  stride={model.conv_stem.stride}")
        y = model.bn1(y)
        print(f"  [1] bn1(stem)      {tuple(y.shape)}")
        for i, stage in enumerate(model.blocks):
            y = stage(y)
            print(f"  [{i + 2}] blocks[{i}]     {tuple(y.shape)}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Debug MobileNetV4Encoder with a random-noise tensor.")
    parser.add_argument("--variant", type=str, default="conv_small",
                        help="conv_small_035 | conv_small_050 | conv_small | "
                             "conv_medium | conv_large | hybrid_medium | hybrid_large")
    parser.add_argument("--height", type=int, default=544)
    parser.add_argument("--width", type=int, default=544)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--depth", type=int, default=4,
                        help="feature depth (UNet uses 4: stem + 3 block stages)")
    parser.add_argument("--stem-stride", type=int, default=1, choices=[1, 2],
                        help="1 = full-res stem (current video UNet); 2 = ImageNet default")
    parser.add_argument("--pretrained", action="store_true",
                        help="load ImageNet pretrained weights")
    parser.add_argument("--pretrained-path", type=str, default="",
                        help="local .safetensors / .pth path (offline)")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true",
                        help="print every layer inside each block stage + named_modules")
    parser.add_argument("--compare-strides", action="store_true",
                        help="also build stem_stride=2 and print feature shapes side by side")
    parser.add_argument("--pdb", action="store_true",
                        help="drop into pdb after the forward pass")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    try:
        module = _load_module(repo_root)
    except ImportError as e:
        raise SystemExit(f"{e}\nInstall dependency first: pip install timm") from e

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but CUDA is not available.")
    device = torch.device(args.device)

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    pretrained_path = args.pretrained_path or None
    model = module.mobilenetv4(
        in_channels=3,
        variant=args.variant,
        pretrained=args.pretrained,
        depth=args.depth,
        pretrained_path=pretrained_path,
        stem_stride=args.stem_stride,
    ).to(device)

    print_structure(model, verbose=args.verbose)

    x = torch.randn(args.batch_size, 3, args.height, args.width, device=device)
    step_through_internals(model, x)
    feats = run_forward(
        model, x,
        title=f"forward features  (variant={args.variant}, stem_stride={args.stem_stride})",
    )

    if args.compare_strides:
        other = 2 if args.stem_stride == 1 else 1
        model2 = module.mobilenetv4(
            in_channels=3,
            variant=args.variant,
            pretrained=False,
            depth=args.depth,
            stem_stride=other,
        ).to(device)
        run_forward(
            model2, x,
            title=f"compare  (variant={args.variant}, stem_stride={other})",
        )

    if args.pdb:
        import pdb
        pdb.set_trace()

    print("OK: MobileNetV4Encoder forward completed.")
    return feats


if __name__ == "__main__":
    main()
