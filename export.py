import torch
import torch.onnx
from model import TrajectoryPredictor

# ─────────────────────────────────────────────
# WHAT THIS FILE DOES
# Converts your trained best_model.pt into two formats:
#
# 1. ONNX (.onnx)  — universal format any framework can read
# 2. TorchScript   — optimised Python-free format (backup option)
#
# Run this on your LAPTOP, not the Nano
# Then copy the .onnx file to the Nano
# ─────────────────────────────────────────────

CONFIG = {
    "model_path"  : "best_model.pt",
    "onnx_path"   : "edgetraj.onnx",
    "script_path" : "edgetraj_scripted.pt",
    "hidden_dim"  : 128,
    "num_layers"  : 2,
    "obs_len"     : 8,
}


def export_onnx(model, onnx_path, obs_len):
    # Create a dummy input — same shape as real data (1, 8, 2)
    # batch size of 1 because Nano runs one prediction at a time
    dummy_input = torch.randn(1, obs_len, 2)

    print(f"Exporting to ONNX: {onnx_path}")

    torch.onnx.export(
        model,                          # the trained model
        dummy_input,                    # example input for tracing
        onnx_path,                      # output file path
        export_params=True,             # include trained weights
        opset_version=13,               # ONNX version — 18+ needed for PyTorch 2.x
        do_constant_folding=True,       # optimise constant operations
        input_names=["observed"],       # name the input tensor
        output_names=["predicted"],     # name the output tensor
        dynamic_axes={
            "observed"  : {0: "batch_size"},   # allow variable batch size
            "predicted" : {0: "batch_size"},
        }
    )
    print(f"ONNX export complete: {onnx_path}")


def export_torchscript(model, script_path, obs_len):
    # TorchScript = another way to run PyTorch without Python
    # Useful as backup if ONNX/TensorRT gives issues on Nano
    # Using trace instead of script because the autoregressive
    # decoder loop causes type conflicts with torch.jit.script
    print(f"Exporting TorchScript: {script_path}")
    dummy_input = torch.randn(1, obs_len, 2)
    traced = torch.jit.trace(model, dummy_input)
    traced.save(script_path)
    print(f"TorchScript export complete: {script_path}")


def verify_onnx(onnx_path, obs_len):
    # Quick check that the ONNX file is valid and runs correctly
    try:
        import onnxruntime as ort
        import numpy as np

        session = ort.InferenceSession(onnx_path)
        dummy = np.random.randn(1, obs_len, 2).astype(np.float32)
        output = session.run(["predicted"], {"observed": dummy})

        print(f"ONNX verification passed!")
        print(f"  Input shape:  {dummy.shape}")
        print(f"  Output shape: {output[0].shape}")   # should be (1, 12, 2)
        return True

    except ImportError:
        print("onnxruntime not installed — skipping verification")
        print("Install with: pip install onnxruntime")
        return False


def main():
    # ── Load trained model ────────────────────────────────────
    device = torch.device("cpu")   # export always on CPU

    model = TrajectoryPredictor(
        input_dim  = 2,
        hidden_dim = CONFIG["hidden_dim"],
        num_layers = CONFIG["num_layers"],
        output_dim = 2,
        pred_len   = 12,
    )

    model.load_state_dict(torch.load(CONFIG["model_path"], map_location=device, weights_only=True))
    model.eval()   # IMPORTANT — must be in eval mode before export

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model loaded: {total_params:,} parameters")

    # ── Export to ONNX ────────────────────────────────────────
    export_onnx(model, CONFIG["onnx_path"], CONFIG["obs_len"])

    # ── Export to TorchScript (backup) ────────────────────────
    export_torchscript(model, CONFIG["script_path"], CONFIG["obs_len"])

    # ── Verify ONNX output ────────────────────────────────────
    verify_onnx(CONFIG["onnx_path"], CONFIG["obs_len"])

    print(f"\nFiles ready to copy to Jetson Nano:")
    print(f"  {CONFIG['onnx_path']}     ← main file for TensorRT")
    print(f"  {CONFIG['script_path']}   ← backup if TensorRT fails")
    print(f"\nCopy command:")
    print(f"  scp {CONFIG['onnx_path']} nano@<NANO_IP>:~/edgetraj/")


if __name__ == "__main__":
    main()
