import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from dataloader import get_dataloaders
from model import TrajectoryPredictor


# ─────────────────────────────────────────────
# CONFIGURATION
# All settings in one place — change these as needed
# ─────────────────────────────────────────────
CONFIG = {
    # Paths — update these to match your folder structure
    "train_folder" : "data/trajnet/train",
    "test_folder"  : "data/trajnet/test",
    "save_path"    : "best_model.pt",        # where to save best weights
    "plot_path"    : "loss_curve.png",        # where to save loss graph

    # Training settings
    "epochs"       : 120,
    "batch_size"   : 64,
    "learning_rate": 0.0008,
    "val_split"    : 0.2,       # 20% of training data for validation

    # Sequence settings — must match dataloader and model
    "obs_len"      : 8,
    "pred_len"     : 12,

    # Model architecture
    "hidden_dim"   : 128,       # was 64, now bigger for velocity features
    "num_layers"   : 2,         # was 1, dropout needs >= 2 layers
    "dropout"      : 0.2,       # inter-layer dropout in LSTM
}


# ─────────────────────────────────────────────
# TRAINING FUNCTION
# Runs one full pass through ALL training batches
# Returns the average loss for this epoch
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()           # puts model in training mode (enables dropout etc.)
    total_loss = 0.0

    for obs_batch, pred_batch in loader:

        # Move data to the same device as the model (CPU or GPU)
        obs_batch  = obs_batch.to(device)   # shape: (batch, 8, 2)
        pred_batch = pred_batch.to(device)  # shape: (batch, 12, 2)

        # ── Forward pass ──────────────────────────────────────
        # Feed observed positions into model
        # Get predicted future positions back
        predictions = model(obs_batch)      # shape: (batch, 12, 2)

        # ── Loss calculation ──────────────────────────────────
        # MSE loss = mean squared difference between
        # predicted (x,y) and actual (x,y) at every future step
        # Lower = model predicted closer to where pedestrian actually went
        loss = criterion(predictions, pred_batch)

        # ── Backward pass ─────────────────────────────────────
        optimizer.zero_grad()   # clear gradients from last step
        loss.backward()         # compute new gradients via backprop

        # Gradient clipping — prevents exploding gradients in LSTMs
        # If gradients get too large, clip them to max norm of 1.0
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()        # update model weights using gradients

        total_loss += loss.item()

    # Return average loss per batch for this epoch
    return total_loss / len(loader)


# ─────────────────────────────────────────────
# EVALUATION FUNCTION
# Runs one pass through the VALIDATION set — no weight updates
# Returns average loss on validation data
# ─────────────────────────────────────────────
def evaluate(model, loader, criterion, device):
    model.eval()            # puts model in eval mode (disables dropout etc.)
    total_loss = 0.0

    with torch.no_grad():   # no_grad = don't track gradients (saves memory)
        for obs_batch, pred_batch in loader:
            obs_batch  = obs_batch.to(device)
            pred_batch = pred_batch.to(device)

            predictions = model(obs_batch)
            loss = criterion(predictions, pred_batch)
            total_loss += loss.item()

    return total_loss / len(loader)


# ─────────────────────────────────────────────
# ADE / FDE METRICS
# These are the standard metrics for trajectory prediction
#
# ADE = Average Displacement Error
#       Average distance between predicted and actual position
#       at EVERY future timestep
#       → "how wrong was the model on average throughout the path?"
#
# FDE = Final Displacement Error
#       Distance between predicted and actual position
#       at the LAST future timestep only (step 12)
#       → "how wrong was the model at the end of the prediction?"
#
# Both are in metres — lower is better
# Good models on ETH/UCY get ADE ~0.4–0.6m, FDE ~0.8–1.2m
# ─────────────────────────────────────────────
def compute_ade_fde(model, loader, device):
    model.eval()
    total_ade = 0.0
    total_fde = 0.0
    num_samples = 0

    with torch.no_grad():
        for obs_batch, pred_batch in loader:
            obs_batch  = obs_batch.to(device)
            pred_batch = pred_batch.to(device)

            predictions = model(obs_batch)  # (batch, 12, 2)

            # Euclidean distance at each timestep
            # pred_batch - predictions → (batch, 12, 2)
            # .pow(2).sum(-1) → (batch, 12)  sum over x,y dimensions
            # .sqrt()         → (batch, 12)  actual distance in metres
            diff = (pred_batch - predictions).pow(2).sum(-1).sqrt()

            # ADE = mean distance across ALL 12 timesteps
            total_ade += diff.mean(dim=1).sum().item()

            # FDE = distance at the FINAL timestep (index -1)
            total_fde += diff[:, -1].sum().item()

            num_samples += obs_batch.size(0)

    ade = total_ade / num_samples
    fde = total_fde / num_samples
    return ade, fde


# ─────────────────────────────────────────────
# PLOT LOSS CURVE
# Saves a graph of training vs validation loss over epochs
# Helps you see if model is overfitting or still learning
# ─────────────────────────────────────────────
def plot_losses(train_losses, val_losses, save_path):
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train loss", color="#534AB7")
    plt.plot(val_losses,   label="Val loss",   color="#1D9E75")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training vs Validation Loss — EdgeTraj")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"  Loss curve saved to: {save_path}")


# ─────────────────────────────────────────────
# MAIN TRAINING LOOP
# ─────────────────────────────────────────────
def main():

    # ── Device setup ──────────────────────────────────────────
    # Use GPU if available, otherwise CPU
    # On Mac with Apple Silicon: "mps" is the GPU
    # On a machine with NVIDIA GPU: "cuda"
    # Otherwise: "cpu"
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")   # Apple Silicon GPU
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    # ── Load data ─────────────────────────────────────────────
    # NOTE: TrajNet++ test files do NOT contain ground truth
    # predictions (they are withheld for the benchmark challenge).
    # So we create a train/val split from the training data only.
    print("\nLoading data...")
    train_loader, val_loader = get_dataloaders(
        train_folder = CONFIG["train_folder"],
        test_folder  = CONFIG["test_folder"],
        batch_size   = CONFIG["batch_size"],
        obs_len      = CONFIG["obs_len"],
        pred_len     = CONFIG["pred_len"],
        val_split    = CONFIG["val_split"],
    )

    # ── Build model ───────────────────────────────────────────
    model = TrajectoryPredictor(
        input_dim  = 2,
        hidden_dim = CONFIG["hidden_dim"],
        num_layers = CONFIG["num_layers"],
        output_dim = 2,
        pred_len   = CONFIG["pred_len"],
        dropout    = CONFIG["dropout"],
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel ready — {total_params:,} trainable parameters")

    # ── Loss function and optimiser ───────────────────────────
    # MSELoss = mean squared error between predicted and actual positions
    criterion = nn.MSELoss()

    # Adam optimiser — standard choice, adapts learning rate automatically
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])

    # Learning rate scheduler — reduces LR by 50% if val loss
    # stops improving for 7 epochs (helps squeeze out better results)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=7
    )

    # ── Training loop ─────────────────────────────────────────
    print(f"\nStarting training for {CONFIG['epochs']} epochs...\n")

    train_losses = []
    val_losses   = []
    best_val_loss = float("inf")   # track best model so far
    patience_counter = 0
    early_stop_patience = 15       # stop if no improvement for 15 epochs

    for epoch in range(1, CONFIG["epochs"] + 1):

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss   = evaluate(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Step the scheduler using validation loss
        scheduler.step(val_loss)

        # Current learning rate
        current_lr = optimizer.param_groups[0]["lr"]

        # Save model if this is the best validation loss seen so far
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), CONFIG["save_path"])
            saved_marker = " ← saved"
            patience_counter = 0
        else:
            saved_marker = ""
            patience_counter += 1

        # Print progress every epoch
        print(
            f"Epoch {epoch:3d}/{CONFIG['epochs']} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"LR: {current_lr:.6f}"
            f"{saved_marker}"
        )

        # Early stopping
        if patience_counter >= early_stop_patience:
            print(f"\nEarly stopping — no improvement for {early_stop_patience} epochs")
            break

    # ── Final evaluation ──────────────────────────────────────
    print("\nLoading best saved model for final evaluation...")
    model.load_state_dict(torch.load(CONFIG["save_path"], map_location=device))

    ade, fde = compute_ade_fde(model, val_loader, device)
    print(f"\nFinal Metrics (on validation set):")
    print(f"  ADE : {ade:.4f} m  (avg error across all 12 predicted steps)")
    print(f"  FDE : {fde:.4f} m  (error at the final predicted step)")

    # ── Save loss plot ─────────────────────────────────────────
    plot_losses(train_losses, val_losses, CONFIG["plot_path"])

    print(f"\nTraining complete!")
    print(f"  Best model saved to : {CONFIG['save_path']}")
    print(f"  Loss curve saved to : {CONFIG['plot_path']}")


if __name__ == "__main__":
    main()
