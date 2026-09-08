"""
Deploy-mode skin retouch network reconstructed from skin_retouch_mobile_2026v1_1.onnx.

Architecture (reverse-engineered from ONNX):
  Encoder : MobileOne s0_75_skin_mid, inference_mode=True
            stage0 : Conv(3→32, 3x3)        480x384
            stage1 : 4 MobileOne blocks      240x192  ch 64
            stage2 : 6 MobileOne blocks      120x96   ch 128
            stage3 : 6 MobileOne blocks       60x48   ch 256
            stage4 : 8 MobileOne blocks       30x24   ch 256
  Decoder : UNet skip-connections
            up1 : concat(x5↑, x4) 512→128, 3× RepVGG-3x3
            up2 : concat(x4↑, x3) 256→64,  3× RepVGG-3x3
            up3 : concat(x3↑, x2) 128→32,  2× RepVGG-3x3
            up4 : concat(x2↑, x1)  64→32,  2× RepVGG-3x3
  Output  : Conv1x1(32→3)

In deploy mode every multi-branch block is reparameterised into a single Conv2d.
BN inside the 1x1 reduction heads was folded at ONNX-export time, so they are
represented here as plain Conv2d + PReLU (no BatchNorm).
"""

import sys
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from models.mobileone import mobileone


# ---------------------------------------------------------------------------
# Decoder blocks
# ---------------------------------------------------------------------------

class _UpBlockTriplet(nn.Module):
    """Upsample + concat + 1x1-PReLU + 3× (3x3-ReLU)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up    = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv0 = nn.Conv2d(in_ch, out_ch, 1, 1, 0)
        self.prelu0 = nn.PReLU(out_ch)
        self.conv1 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)

    def forward(self, x_deep: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x_deep)
        dy = x_skip.size(2) - x.size(2)
        dx = x_skip.size(3) - x.size(3)
        if dy or dx:
            x = F.pad(x, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))
        x = torch.cat([x_skip, x], dim=1)
        x = self.prelu0(self.conv0(x))
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        return x


class _UpBlockDouble(nn.Module):
    """Upsample + concat + 1x1-PReLU + 2× (3x3-ReLU)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up    = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv0 = nn.Conv2d(in_ch, out_ch, 1, 1, 0)
        self.prelu0 = nn.PReLU(out_ch)
        self.conv1 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)

    def forward(self, x_deep: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x_deep)
        dy = x_skip.size(2) - x.size(2)
        dx = x_skip.size(3) - x.size(3)
        if dy or dx:
            x = F.pad(x, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))
        x = torch.cat([x_skip, x], dim=1)
        x = self.prelu0(self.conv0(x))
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        return x


# ---------------------------------------------------------------------------
# Full UNet (block_stu wrapper preserves ONNX weight-name prefix)
# ---------------------------------------------------------------------------

class _UNetSkinRetouchDeploy(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.down = mobileone(in_channels=3, inference_mode=True, variant="s0_75_skin_mid")
        self.up1  = _UpBlockTriplet(512, 128)
        self.up2  = _UpBlockTriplet(256, 64)
        self.up3  = _UpBlockDouble(128, 32)
        self.up4  = _UpBlockDouble(64,  32)
        # Use sub-module named 'conv' to match ONNX weight key block_stu.outc.conv.*
        self.outc = _OutConv(32, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2, x3, x4, x5 = self.down(x)
        x = self.up1(x5, x4)
        x = self.up2(x,  x3)
        x = self.up3(x,  x2)
        x = self.up4(x,  x1)
        return self.outc(x)


class _OutConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class SkinRetouchMobileDeploy(nn.Module):
    """
    Deploy-mode skin retouch network (single input, single output).
    Input  : (B, 3, H, W)  normalised to [-1, 1]
    Output : (B, 3, H, W)  flow / retouch map
    """

    def __init__(self) -> None:
        super().__init__()
        self.block_stu = _UNetSkinRetouchDeploy()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block_stu(x)


# ---------------------------------------------------------------------------
# ONNX → PyTorch weight mapping
# ---------------------------------------------------------------------------

# Anonymous ONNX initialiser names for the 1x1 reduction convs & PReLUs.
# These names are fixed for this specific ONNX graph (verified manually).
_ANON_MAP = {
    # up1
    "onnx::Conv_458":  "block_stu.up1.conv0.weight",
    "onnx::Conv_459":  "block_stu.up1.conv0.bias",
    "onnx::PRelu_485": "block_stu.up1.prelu0.weight",
    # up2
    "onnx::Conv_461":  "block_stu.up2.conv0.weight",
    "onnx::Conv_462":  "block_stu.up2.conv0.bias",
    "onnx::PRelu_502": "block_stu.up2.prelu0.weight",
    # up3
    "onnx::Conv_464":  "block_stu.up3.conv0.weight",
    "onnx::Conv_465":  "block_stu.up3.conv0.bias",
    "onnx::PRelu_519": "block_stu.up3.prelu0.weight",
    # up4
    "onnx::Conv_467":  "block_stu.up4.conv0.weight",
    "onnx::Conv_468":  "block_stu.up4.conv0.bias",
    "onnx::PRelu_536": "block_stu.up4.prelu0.weight",
}


def load_from_onnx(onnx_path: str, device: str = "cpu") -> SkinRetouchMobileDeploy:
    """Build SkinRetouchMobileDeploy and fill its weights from an ONNX file."""
    try:
        import onnx
        from onnx import numpy_helper
    except ImportError:
        raise ImportError("pip install onnx")

    onnx_model = onnx.load(onnx_path)
    raw = {init.name: torch.from_numpy(numpy_helper.to_array(init).copy())
           for init in onnx_model.graph.initializer}

    state = {}

    for onnx_name, tensor in raw.items():
        # ── MobileOne encoder  (direct match) ─────────────────────────────
        if onnx_name.startswith("block_stu.down."):
            state[onnx_name] = tensor

        # ── RepVGG decoder conv1/2/3 (strip .rbr_reparam) ─────────────────
        elif ".rbr_reparam." in onnx_name:
            model_key = onnx_name.replace(".rbr_reparam", "")
            state[model_key] = tensor

        # ── Output conv ───────────────────────────────────────────────────
        elif onnx_name.startswith("block_stu.outc."):
            state[onnx_name] = tensor

        # ── Anonymous 1x1 reduction weights ───────────────────────────────
        elif onnx_name in _ANON_MAP:
            model_key = _ANON_MAP[onnx_name]
            t = tensor
            if "prelu" in model_key:
                # ONNX PReLU weight is (C, 1, 1); PyTorch PReLU stores (C,)
                t = t.squeeze()
            state[model_key] = t

    model = SkinRetouchMobileDeploy()
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing:
        raise RuntimeError(f"Missing keys: {missing}")
    if unexpected:
        raise RuntimeError(f"Unexpected keys: {unexpected}")

    model.to(device).eval()
    return model


# ---------------------------------------------------------------------------
# Numerical verification (ONNX vs PyTorch)
# ---------------------------------------------------------------------------

def verify_against_onnx(model: SkinRetouchMobileDeploy,
                         onnx_path: str,
                         device: str = "cpu",
                         atol: float = 5e-4) -> None:
    try:
        import onnxruntime as ort
        import numpy as np
    except ImportError:
        print("[verify] onnxruntime not installed, skipping numerical check.")
        return

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    x = torch.randn(1, 3, 480, 384)
    ort_out = sess.run(None, {inp_name: x.numpy()})[0]

    model.eval()
    with torch.no_grad():
        pt_out = model(x.to(device)).cpu().numpy()

    max_diff = float(np.abs(pt_out - ort_out).max())
    mean_diff = float(np.abs(pt_out - ort_out).mean())
    ok = max_diff < atol
    print(f"[verify] max_diff={max_diff:.6f}  mean_diff={mean_diff:.6f}  "
          f"({'PASS' if ok else 'FAIL (> atol)'})")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ONNX_PATH = "/mnt/data/liudawei/ckpt/skin_retouch_mobile_2026v1_1.onnx"
    SAVE_PTH  = "/mnt/data/liudawei/ckpt/skin_retouch_mobile_deploy.pth"
    DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device : {DEVICE}")
    print(f"Loading weights from : {ONNX_PATH}")

    model = load_from_onnx(ONNX_PATH, device=DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params : {n_params:,}")

    verify_against_onnx(model, ONNX_PATH, device=DEVICE)

    torch.save({
        "model_class": "SkinRetouchMobileDeploy",
        "state_dict":  model.cpu().state_dict(),
        "source_onnx": ONNX_PATH,
    }, SAVE_PTH)
    print(f"Saved  : {SAVE_PTH}")

    # Quick smoke test
    model.to(DEVICE).eval()
    x = torch.randn(1, 3, 480, 384).to(DEVICE)
    with torch.no_grad():
        y = model(x)
    print(f"Input  : {tuple(x.shape)}")
    print(f"Output : {tuple(y.shape)}")
