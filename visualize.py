import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from inference import ONNXPredictor
from dataloader import get_dataloaders

# ─────────────────────────────────────────────
# WHAT THIS FILE DOES
# Loads real pedestrian trajectories from the test set
# Runs your model on them and plots:
#   BLUE  = observed past positions (what model saw)
#   GREEN = actual future positions (ground truth)
#   RED   = predicted future positions (your model)
#
# This is your key visualisation for the project report
# ─────────────────────────────────────────────

CONFIG = {
    "onnx_path"   : "edgetraj.onnx",
    "test_folder" : "data/trajnet/test",
    "output_path" : "prediction_results.png",
    "n_samples"   : 65,    # how many trajectories to visualise
    "obs_len"     : 8,
    "pred_len"    : 12,
}


def plot_trajectories(predictor, test_loader, n_samples=6, save_path="prediction_results.png"):

    # Grab one batch from test set
    obs_batch, pred_batch = next(iter(test_loader))
    obs_batch  = obs_batch.numpy()    # (batch, 8, 2)
    pred_batch = pred_batch.numpy()   # (batch, 12, 2)

    n_samples = min(n_samples, len(obs_batch))

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("EdgeTraj — Trajectory Predictions vs Ground Truth", fontsize=14, fontweight="bold")
    axes = axes.flatten()

    for i in range(n_samples):
        ax = axes[i]

        obs  = obs_batch[i]    # (8, 2)  — past positions (already normalized)
        gt   = pred_batch[i]   # (12, 2) — actual future  (already normalized)

        # ── Run model directly in normalized space ────────────
        # The dataloader already normalizes data so obs[-1] = [0, 0].
        # We feed obs directly to the ONNX model without the
        # redundant normalize-then-denormalize in predictor.predict().
        input_tensor = obs[np.newaxis, :, :].astype(np.float32)  # (1, 8, 2)
        output = predictor.session.run(
            [predictor.output_name],
            {predictor.input_name: input_tensor}
        )
        pred = output[0][0]   # (12, 2) — prediction in normalized space

        # Everything is in normalized space (relative to last observed = origin)
        # obs, gt, and pred are all in the same frame — no denormalization needed

        # ── Plot observed path ────────────────────────────────
        ax.plot(obs[:, 0], obs[:, 1],
                "b-o", markersize=4, linewidth=2,
                label="Observed (past 8 steps)")

        # Mark start and end of observed
        ax.plot(obs[0, 0],  obs[0, 1],  "bs", markersize=7)  # start
        ax.plot(obs[-1, 0], obs[-1, 1], "b*", markersize=10) # last observed (origin)

        # ── Plot ground truth future ──────────────────────────
        ax.plot(gt[:, 0], gt[:, 1],
                "g-o", markersize=4, linewidth=2,
                label="Ground truth (actual future)")

        # ── Plot model prediction ─────────────────────────────
        ax.plot(pred[:, 0], pred[:, 1],
                "r--o", markersize=4, linewidth=2,
                label="Predicted (model output)")

        # ── Compute ADE/FDE for this sample ───────────────────
        # Both gt and pred are in normalized space — direct comparison
        diff = np.sqrt(((gt - pred) ** 2).sum(axis=1))
        ade  = diff.mean()
        fde  = diff[-1]

        ax.set_title(f"Sample {i+1}  |  ADE: {ade:.2f}m  FDE: {fde:.2f}m",
                     fontsize=10)
        ax.set_xlabel("X displacement (m)")
        ax.set_ylabel("Y displacement (m)")
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal")

        # Only show legend on first plot to save space
        if i == 0:
            ax.legend(fontsize=8, loc="upper left")

    # ── Global legend ─────────────────────────────────────────
    blue_patch  = mpatches.Patch(color="blue",  label="Observed (past 8 steps)")
    green_patch = mpatches.Patch(color="green", label="Ground truth future")
    red_patch   = mpatches.Patch(color="red",   label="Model prediction")
    fig.legend(handles=[blue_patch, green_patch, red_patch],
               loc="lower center", ncol=3, fontsize=10,
               bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {save_path}")


def plot_loss_curve(train_losses=None, val_losses=None):
    # If you saved losses during training, plot them here
    # Otherwise just loads the saved loss_curve.png
    import os
    if os.path.exists("loss_curve.png"):
        print("loss_curve.png already exists — open it to view training history")
    else:
        print("No loss_curve.png found — run train.py first")


def compute_overall_metrics(predictor, test_loader):
    print("\nComputing metrics on full test set...")

    all_ade, all_fde = [], []

    for obs_batch, pred_batch in test_loader:
        obs_np  = obs_batch.numpy()
        pred_np = pred_batch.numpy()

        for i in range(len(obs_np)):
            obs = obs_np[i]     # (8, 2)  — already normalized
            gt  = pred_np[i]    # (12, 2) — already normalized

            # Run model directly in normalized space
            # (skip predictor.predict() which applies redundant normalization)
            input_tensor = obs[np.newaxis, :, :].astype(np.float32)
            output = predictor.session.run(
                [predictor.output_name],
                {predictor.input_name: input_tensor}
            )
            pred_world = output[0][0]   # (12, 2)

            diff = np.sqrt(((gt - pred_world) ** 2).sum(axis=1))
            all_ade.append(diff.mean())
            all_fde.append(diff[-1])

    mean_ade = np.mean(all_ade)
    mean_fde = np.mean(all_fde)

    print(f"\nFull test set results:")
    print(f"  ADE : {mean_ade:.4f} m")
    print(f"  FDE : {mean_fde:.4f} m")
    print(f"  Samples evaluated: {len(all_ade)}")
    return mean_ade, mean_fde


if __name__ == "__main__":

    # Load ONNX predictor
    predictor = ONNXPredictor(CONFIG["onnx_path"])

    # Load test data
    from dataloader import get_dataloaders
    _, test_loader = get_dataloaders(
        train_folder = "data/trajnet/train",
        test_folder  = CONFIG["test_folder"],
        batch_size   = 64,
    )

    # Plot trajectory predictions
    print("Generating trajectory visualisation...")
    plot_trajectories(predictor, test_loader,
                      n_samples=CONFIG["n_samples"],
                      save_path=CONFIG["output_path"])

    # Compute full test metrics
    compute_overall_metrics(predictor, test_loader)

    print(f"\nDone! Open {CONFIG['output_path']} to see your predictions")
