"""Verify that an ONNX model's output matches the original PyTorch model."""

import argparse
import importlib
import sys
import numpy as np
import onnxruntime as ort
import torch


def load_pytorch_model(model_path, model_cls, device="cpu"):
    """Load a PyTorch model from a state_dict checkpoint.

    Args:
        model_path: Path to the .pth state_dict file.
        model_cls: A callable that returns an uninitialized model instance.
        device: Device to load the model onto.
    Returns:
        The loaded model in eval mode.
    """
    model = model_cls()
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model


def run_pytorch(model, dummy_input):
    with torch.no_grad():
        output = model(dummy_input)
    if isinstance(output, (tuple, list)):
        return [o.cpu().numpy() for o in output]
    return [output.cpu().numpy()]


def run_onnx(onnx_path, dummy_input_np):
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session = ort.InferenceSession(onnx_path, providers=providers)
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: dummy_input_np})
    return outputs


def compare(pt_outputs, onnx_outputs, atol=1e-5, rtol=1e-5):
    """Compare PyTorch and ONNX outputs element-wise."""
    all_close = True
    for i, (pt_out, onnx_out) in enumerate(zip(pt_outputs, onnx_outputs)):
        max_abs_diff = np.max(np.abs(pt_out - onnx_out))
        max_rel_diff = np.max(np.abs(pt_out - onnx_out) / (np.abs(pt_out) + 1e-8))
        close = np.allclose(pt_out, onnx_out, atol=atol, rtol=rtol)

        print(f"Output [{i}]  shape={pt_out.shape}  dtype={pt_out.dtype}")
        print(f"  max absolute diff : {max_abs_diff:.8e}")
        print(f"  max relative diff : {max_rel_diff:.8e}")
        print(f"  allclose(atol={atol}, rtol={rtol}): {close}")

        if not close:
            all_close = False

    return all_close


def main():
    parser = argparse.ArgumentParser(description="Verify ONNX model against PyTorch model")
    parser.add_argument("--pth", required=True, help="Path to PyTorch state_dict (.pth)")
    parser.add_argument("--onnx", required=True, help="Path to ONNX model (.onnx)")
    parser.add_argument("--model_module", required=True,
                        help="Python module path containing the model class, e.g. models.unet_deploy")
    parser.add_argument("--model_class", required=True,
                        help="Class name of the model, e.g. UnetDeploy")
    parser.add_argument("--input_shape", type=int, nargs="+", default=[1, 3, 256, 256],
                        help="Input tensor shape (default: 1 3 256 256)")
    parser.add_argument("--atol", type=float, default=1e-5, help="Absolute tolerance")
    parser.add_argument("--rtol", type=float, default=1e-5, help="Relative tolerance")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--sys_path", type=str, default=None,
                        help="Directory to add to sys.path for module import")
    args = parser.parse_args()

    if args.sys_path:
        sys.path.insert(0, args.sys_path)

    module = importlib.import_module(args.model_module)
    model_cls = getattr(module, args.model_class)

    print(f"Loading PyTorch model from {args.pth} ...")
    model = load_pytorch_model(args.pth, model_cls, device=args.device)

    dummy_input = torch.randn(*args.input_shape, device=args.device)
    dummy_input_np = dummy_input.cpu().numpy()

    print("Running PyTorch inference ...")
    pt_outputs = run_pytorch(model, dummy_input)

    print(f"Running ONNX inference from {args.onnx} ...")
    onnx_outputs = run_onnx(args.onnx, dummy_input_np)

    print("-" * 60)
    ok = compare(pt_outputs, onnx_outputs, atol=args.atol, rtol=args.rtol)
    print("-" * 60)
    if ok:
        print("PASSED: ONNX output matches PyTorch output.")
    else:
        print("FAILED: Outputs differ beyond tolerance.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
