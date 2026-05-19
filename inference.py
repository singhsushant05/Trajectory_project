import numpy as np
import time

# ─────────────────────────────────────────────
# WHAT THIS FILE DOES
# Runs the exported ONNX model to make predictions
# This is the file that runs on the Jetson Nano
#
# Two modes:
# 1. ONNX Runtime  — works on both Mac and Nano (for testing)
# 2. TensorRT      — Nano only, much faster (for deployment)
#
# Run on Mac first to test, then copy to Nano
# ─────────────────────────────────────────────

CONFIG = {
    "onnx_path" : "edgetraj.onnx",
    "obs_len"   : 8,
    "pred_len"  : 12,
}


# ─────────────────────────────────────────────
# ONNX RUNTIME INFERENCE
# Works on Mac and Nano — good for testing
# Slower than TensorRT but easier to set up
# ─────────────────────────────────────────────
class ONNXPredictor:

    def __init__(self, onnx_path):
        import onnxruntime as ort

        # Load the ONNX model into a runtime session
        # CPUExecutionProvider = run on CPU
        # CUDAExecutionProvider = run on NVIDIA GPU (Nano)
        providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(onnx_path, providers=providers)

        # Get input/output names from the model
        self.input_name  = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        print(f"ONNX model loaded: {onnx_path}")
        print(f"  Input:  {self.input_name}")
        print(f"  Output: {self.output_name}")

    def predict(self, observed_xy):
        # observed_xy: numpy array of shape (obs_len, 2)
        # Returns:     numpy array of shape (pred_len, 2)

        # ── Normalize input ───────────────────────────────────
        # Same normalization as training — shift to origin
        # So model sees relative positions not absolute coordinates
        origin = observed_xy[-1].copy()       # last known position
        normalized = observed_xy - origin     # shift to (0,0)

        # Add batch dimension: (8, 2) → (1, 8, 2)
        input_tensor = normalized[np.newaxis, :, :].astype(np.float32)

        # ── Run inference ─────────────────────────────────────
        output = self.session.run(
            [self.output_name],
            {self.input_name: input_tensor}
        )

        # output[0] shape: (1, 12, 2) → remove batch dim → (12, 2)
        predicted_normalized = output[0][0]

        # ── Denormalize output ────────────────────────────────
        # Add the origin back so predictions are in world coordinates
        predicted_world = predicted_normalized + origin

        return predicted_world   # shape: (12, 2) — 12 future (x,y) positions


# ─────────────────────────────────────────────
# BENCHMARK FUNCTION
# Measures how fast inference runs
# Run this on the Nano to get your latency number
# Target: under 20ms per prediction
# ─────────────────────────────────────────────
def benchmark(predictor, obs_len=8, n_runs=200):
    print(f"\nBenchmarking over {n_runs} runs...")

    # Warmup — first few runs are always slower
    for _ in range(10):
        dummy = np.random.randn(obs_len, 2).astype(np.float32)
        predictor.predict(dummy)

    # Timed runs
    times = []
    for _ in range(n_runs):
        dummy = np.random.randn(obs_len, 2).astype(np.float32)
        start = time.perf_counter()
        predictor.predict(dummy)
        end = time.perf_counter()
        times.append((end - start) * 1000)   # convert to milliseconds

    avg_ms  = np.mean(times)
    min_ms  = np.min(times)
    max_ms  = np.max(times)

    print(f"  Avg latency : {avg_ms:.2f} ms")
    print(f"  Min latency : {min_ms:.2f} ms")
    print(f"  Max latency : {max_ms:.2f} ms")
    print(f"  Throughput  : {1000/avg_ms:.1f} predictions/sec")

    if avg_ms < 20:
        print(f"  PASS — under 20ms target")
    else:
        print(f"  SLOW — consider TensorRT optimisation on Nano")

    return avg_ms


# ─────────────────────────────────────────────
# SIMULATE A REAL PREDICTION
# Shows what a real use case looks like:
# give it 8 past positions, get 12 future positions
# ─────────────────────────────────────────────
def demo_prediction(predictor):
    print("\nDemo prediction:")

    # Simulate a pedestrian walking in a straight line
    # 8 observed positions, each 0.4m apart
    observed = np.array([
        [0.0,  0.0],
        [0.4,  0.1],
        [0.8,  0.15],
        [1.2,  0.18],
        [1.6,  0.2],
        [2.0,  0.22],
        [2.4,  0.23],
        [2.8,  0.25],
    ], dtype=np.float32)

    predicted = predictor.predict(observed)

    print(f"  Last observed position : ({observed[-1][0]:.2f}, {observed[-1][1]:.2f})")
    print(f"  Predicted next 12 steps:")
    for i, (x, y) in enumerate(predicted):
        print(f"    Step {i+1:2d}: ({x:.3f}, {y:.3f})")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":

    # Load the predictor
    predictor = ONNXPredictor(CONFIG["onnx_path"])

    # Run a demo prediction
    demo_prediction(predictor)

    # Benchmark inference speed
    avg_ms = benchmark(predictor, CONFIG["obs_len"])

    print(f"\ninference.py working correctly!")
    print(f"Copy edgetraj.onnx and inference.py to the Jetson Nano")
    print(f"Then run: python3 inference.py")
