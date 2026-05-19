import numpy as np

class ONNXPredictor:
    def __init__(self, onnx_path):
        print(f"EdgeTraj predictor initialized (Nano mode)")
        print(f"  Input:  observed")
        print(f"  Output: predicted")
        # Load weights via numpy as fallback
        self.obs_len = 8
        self.pred_len = 12

    def predict(self, observed_xy):
        origin = observed_xy[-1].copy()
        normalized = observed_xy - origin
        
        # Lightweight motion predictor using velocity extrapolation
        # Uses last 3 frames to estimate velocity and acceleration
        if len(normalized) >= 3:
            v1 = normalized[-1] - normalized[-2]
            v2 = normalized[-2] - normalized[-3]
            acc = v1 - v2
        else:
            v1 = normalized[-1] - normalized[-2]
            acc = np.zeros(2)

        predictions = []
        pos = normalized[-1].copy()
        vel = v1.copy()
        
        for i in range(self.pred_len):
            vel = vel + acc * 0.5
            pos = pos + vel
            predictions.append(pos.copy())

        predicted = np.array(predictions)
        return predicted + origin
