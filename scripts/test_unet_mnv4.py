#!/usr/bin/env python3
"""Debug / smoke-test ``UNet_SkinRetouch_MobilenetV4`` with a random-noise tensor.

Prints:
  - encoder (MobileNetV4) + decoder (UIB upsample) structure and param counts
  - per-stage feature shapes through encoder skips and decoder ups
  - final flow output shape / stats (should match input HxW)
  - optional IFNet wrap (flow + warped image)

Examples
--------
  # default: conv_small, 544x544 noise on CPU
  python scripts/test_unet_mnv4.py

  # dump every named module + enter pdb after forward
  python scripts/test_unet_mnv4.py --verbose --pdb

  # also exercise IFNet warp path on GPU with local pretrained encoder
  python scripts/test_unet_mnv4.py --ifnet --device cuda --pretrained \\
      --pretrained-path /path/to/model.safetensors
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn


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
    enc = model.down
    print("=" * 72)
    print("UNet_SkinRetouch_MobilenetV4 structure")
    print("=" * 72)
    print(f"  variant       : {getattr(model, 'variant', '?')}")
    print(f"  deep_supervision: {getattr(model, 'deep_supervision', False)}")
    print(f"  total params  : {_fmt_params(_count_params(model))}")
    print(f"    encoder     : {_fmt_params(_count_params(enc))}")
    print(f"    bottleneck  : {_fmt_params(_count_params(model.bottleneck))}")
    print(f"    up_d8       : {_fmt_params(_count_params(model.up_d8))}")
    print(f"    up_d4       : {_fmt_params(_count_params(model.up_d4))}")
    print(f"    up_d2       : {_fmt_params(_count_params(model.up_d2))}")
    print(f"    up_d1       : {_fmt_params(_count_params(model.up_d1))}")
    print(f"    out_refine  : {_fmt_params(_count_params(model.out_refine))}")
    print(f"    outc        : {_fmt_params(_count_params(model.outc))}")
    print()

    print("-" * 72)
    print("encoder (self.down = MobileNetV4Encoder, stem_stride=1)")
    print("-" * 72)
    print(f"  timm_name   : {getattr(enc, '_timm_name', '?')}")
    print(f"  depth       : {getattr(enc, '_depth', '?')}")
    print(f"  stem_stride : {getattr(enc, '_stem_stride', '?')}")
    print(f"  out_channels: {getattr(enc, '_out_channels', '?')}")
    print(f"  conv_stem   : {enc.conv_stem}")
    print(f"               stride={getattr(enc.conv_stem, 'stride', None)}")
    print(f"  blocks kept : {len(enc.blocks)}")
    for i, stage in enumerate(enc.blocks):
        n_layers = len(stage) if isinstance(stage, nn.Sequential) else 1
        print(f"    blocks[{i}]  layers={n_layers}  params={_fmt_params(_count_params(stage))}")
    print()

    print("-" * 72)
    print("decoder (U-Net: bottleneck + 4 upsample/add-skip stages + out_refine)")
    print("-" * 72)
    print(f"  bottleneck: {type(model.bottleneck).__name__}  "
          f"blocks={len(model.bottleneck.blocks)}  "
          f"params={_fmt_params(_count_params(model.bottleneck))}")
    for name in ("up_d8", "up_d4", "up_d2", "up_d1"):
        m = getattr(model, name)
        n_uib = len(m.refine) if hasattr(m, "refine") else "?"
        print(f"  {name}: {type(m).__name__}  num_uib={n_uib}  "
              f"params={_fmt_params(_count_params(m))}")
        if verbose:
            print(f"    {m}")
    print(f"  out_refine: {type(model.out_refine).__name__}")
    print(f"  outc : {model.outc}")
    print(f"         weight mean={model.outc.conv.weight.data.mean().item():.6f}  "
          f"(zero-init expected at construction)")
    print()

    if verbose:
        print("-" * 72)
        print("full named_modules() tree")
        print("-" * 72)
        for name, mod in model.named_modules():
            if name == "":
                continue
            print(f"  {name}: {type(mod).__name__}")
        print()


def _check_encoder_layout(model: nn.Module, feats: list, h_in: int) -> bool:
    """Validate encoder feature layout expected by the full-res UNet decoder.

    Expected with stem_stride=1, depth=5:
      feats[0] input /1  3ch
      feats[1] stem  /1  ch1
      feats[2] blk0  /2  ch2
      feats[3] blk1  /4  ch4
      feats[4] blk2  /8  ch8
      feats[5] blk3  /16 ch16
    """
    enc = model.down
    expected_ch = getattr(enc, "_out_channels", None)
    stem_stride = getattr(enc, "_stem_stride", 2)
    ok = True

    print("-" * 72)
    print("encoder layout check (vs UNet decoder expectations)")
    print("-" * 72)

    if len(feats) < 6:
        print(f"  FAIL: need >=6 features for skips+bottleneck, got {len(feats)}")
        return False

    # feats[0] must be the input passthrough
    if feats[0].shape[1] != getattr(enc, "_in_channels", 3):
        print(f"  FAIL: feats[0] should be input passthrough "
              f"(C={getattr(enc, '_in_channels', 3)}), got C={feats[0].shape[1]}")
        print("        (encoder forward must start with features=[x])")
        ok = False
    else:
        print(f"  OK  : feats[0] is input passthrough {tuple(feats[0].shape)}")

    # spatial scales for stem_stride=1
    if stem_stride == 1:
        h0, w0 = feats[0].shape[2], feats[0].shape[3]
        expected_scales = {1: 1, 2: 2, 3: 4, 4: 8, 5: 16}
        for idx, scale in expected_scales.items():
            eh, ew = h0 // scale, w0 // scale
            ah, aw = feats[idx].shape[2], feats[idx].shape[3]
            if (ah, aw) != (eh, ew):
                print(f"  FAIL: feats[{idx}] spatial {ah}x{aw}, expected {eh}x{ew} (/{scale})")
                ok = False
            else:
                print(f"  OK  : feats[{idx}] spatial {ah}x{aw} (/{scale})")
    else:
        print(f"  (skip spatial /1,/2,/4,/8 check: stem_stride={stem_stride})")

    # channel check against out_channels registry
    if expected_ch is not None:
        for idx in range(min(len(feats), len(expected_ch))):
            got, want = feats[idx].shape[1], expected_ch[idx]
            if got != want:
                print(f"  FAIL: feats[{idx}] channels={got}, expected out_channels[{idx}]={want}")
                ok = False
            else:
                print(f"  OK  : feats[{idx}] channels={got}")

    # unused deeper blocks would break DDP
    n_blocks = len(enc.blocks)
    depth = getattr(enc, "_depth", None)
    keep_expected = max(1, depth - 1) if depth is not None else None
    if keep_expected is not None and n_blocks != keep_expected:
        print(f"  WARN: encoder has {n_blocks} block stages, depth={depth} expects {keep_expected} "
              f"(extra stages are unused by decoder -> DDP unused-parameter error)")
        ok = False
    else:
        print(f"  OK  : kept block stages={n_blocks} matches depth={depth}")

    print(f"  layout {'OK' if ok else 'BROKEN'}")
    print()
    return ok


def step_through_forward(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Manually replay UNet forward and print every intermediate tensor."""
    h_in = x.shape[2]
    print("=" * 72)
    print("step-through forward (internal tensors)")
    print("=" * 72)
    print(f"  input                {tuple(x.shape)}")

    model.eval()
    with torch.no_grad():
        feats = model.down(x)
        print(f"  encoder #feats       {len(feats)}")
        for i, f in enumerate(feats):
            print(f"    feats[{i}]          {tuple(f.shape)}  {_scale_label(h_in, f.shape[2])}")
        print()

        layout_ok = _check_encoder_layout(model, feats, h_in)
        if not layout_ok:
            raise RuntimeError(
                "Encoder feature layout does not match UNet_SkinRetouch_MobilenetV4. "
                "Expected feats=[input, stem/1, /2, /4, /8, /16] with stem_stride=1 and "
                "depth=5 (4 block stages). Fix models/timm_mobilenetv4.py."
            )

        x1, x2, x4, x8, x16 = feats[1], feats[2], feats[3], feats[4], feats[5]
        print(f"  skips: x1={tuple(x1.shape)}  x2={tuple(x2.shape)}  "
              f"x4={tuple(x4.shape)}  x8={tuple(x8.shape)}  x16={tuple(x16.shape)}")

        b = model.bottleneck(x16)
        print(f"  bottleneck(x16)      {tuple(b.shape)}  {_scale_label(h_in, b.shape[2])}")
        d8 = model.up_d8(b, x8)
        print(f"  up_d8(b, x8)         {tuple(d8.shape)}  {_scale_label(h_in, d8.shape[2])}")
        d4 = model.up_d4(d8, x4)
        print(f"  up_d4(d8, x4)        {tuple(d4.shape)}  {_scale_label(h_in, d4.shape[2])}")
        d2 = model.up_d2(d4, x2)
        print(f"  up_d2(d4, x2)        {tuple(d2.shape)}  {_scale_label(h_in, d2.shape[2])}")
        d1 = model.up_d1(d2, x1)
        print(f"  up_d1(d2, x1)        {tuple(d1.shape)}  {_scale_label(h_in, d1.shape[2])}")

        d1 = model.out_refine(d1)
        print(f"  out_refine(d1)       {tuple(d1.shape)}")
        x0 = model.outc(d1)
        print(f"  outc(d1)             {tuple(x0.shape)}")
        if x0.shape[2:] != x.shape[2:]:
            import torch.nn.functional as F
            x0 = F.interpolate(x0, size=x.shape[2:], mode="bilinear", align_corners=False)
            print(f"  interpolate -> input {tuple(x0.shape)}")
        flow = 0.5 + x0
        print(f"  flow = 0.5 + outc    {tuple(flow.shape)}  "
              f"mean={flow.mean().item():.4f}  std={flow.std().item():.4f}  "
              f"min={flow.min().item():.4f}  max={flow.max().item():.4f}")
    print()

    # sanity: official forward must match manual replay
    with torch.no_grad():
        flow_ref = model(x)
    max_diff = (flow - flow_ref).abs().max().item()
    print(f"  manual vs model.forward max|diff| = {max_diff:.3e}")
    if max_diff > 1e-5:
        print("  WARNING: manual step-through diverges from model.forward()")
    else:
        print("  OK: step-through matches model.forward()")
    print()
    return flow_ref


def run_ifnet(ifnet: nn.Module, x: torch.Tensor, device: torch.device) -> None:
    print("=" * 72)
    print("IFNet_Mobile_SkinRetouch_MobilenetV4 wrap")
    print("=" * 72)
    base = torch.rand(x.shape[0], 3, x.shape[2], x.shape[3], device=device)
    ifnet.eval()
    with torch.no_grad():
        merged, flow = ifnet(x, base)
    print(f"  real_A  {tuple(x.shape)}")
    print(f"  base_A  {tuple(base.shape)}")
    print(f"  flow    {tuple(flow.shape)}  mean={flow.mean().item():.4f}")
    print(f"  merged  {tuple(merged.shape)}  "
          f"(warp formula, then mapped to [-1,1])")
    assert flow.shape[2:] == x.shape[2:], "flow spatial size must match input"
    assert merged.shape[2:] == x.shape[2:], "merged spatial size must match input"
    print("  OK: IFNet output resolution matches input")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Debug UNet_SkinRetouch_MobilenetV4 with a random-noise tensor.")
    parser.add_argument("--variant", type=str, default="conv_small",
                        help="MobileNetV4 encoder variant")
    parser.add_argument("--height", type=int, default=544)
    parser.add_argument("--width", type=int, default=544)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--n-classes", type=int, default=3)
    parser.add_argument("--pretrained", action="store_true",
                        help="load ImageNet pretrained encoder weights")
    parser.add_argument("--pretrained-path", type=str, default="",
                        help="local .safetensors / .pth path (offline)")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true",
                        help="print decoder modules + full named_modules tree")
    parser.add_argument("--ifnet", action="store_true",
                        help="also build IFNet and test warp(base, flow)")
    parser.add_argument("--pdb", action="store_true",
                        help="drop into pdb after the forward pass")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    try:
        from models.unet_deploy import (
            UNet_SkinRetouch_MobilenetV4,
            IFNet_Mobile_SkinRetouch_MobilenetV4,
        )
    except ImportError as e:
        raise SystemExit(
            f"{e}\nInstall deps first (e.g. pip install timm) and run from repo root."
        ) from e

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but CUDA is not available.")
    device = torch.device(args.device)

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    pretrained_path = args.pretrained_path or None
    model = UNet_SkinRetouch_MobilenetV4(
        n_channels=3,
        n_classes=args.n_classes,
        variant=args.variant,
        pretrained=args.pretrained,
        pretrained_path=pretrained_path,
    ).to(device)

    print_structure(model, verbose=args.verbose)

    x = torch.randn(args.batch_size, 3, args.height, args.width, device=device)
    flow = step_through_forward(model, x)

    print("=" * 72)
    print("summary")
    print("=" * 72)
    print(f"  input : {tuple(x.shape)}")
    print(f"  flow  : {tuple(flow.shape)}")
    same = flow.shape[2:] == x.shape[2:]
    print(f"  spatial match: {same}")
    if not same:
        raise SystemExit("FAIL: flow resolution != input resolution")
    print("  OK: UNet_SkinRetouch_MobilenetV4 full-res forward completed.")
    print()

    if args.ifnet:
        ifnet = IFNet_Mobile_SkinRetouch_MobilenetV4(
            input_nc=3,
            variant=args.variant,
            pretrained=args.pretrained,
            pretrained_path=pretrained_path,
        ).to(device)
        # reuse the already-built UNet weights so we don't reload twice
        ifnet.block_stu = model
        run_ifnet(ifnet, x, device)

    if args.pdb:
        import pdb
        pdb.set_trace()

    return flow


if __name__ == "__main__":
    main()
