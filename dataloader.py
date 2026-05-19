import json
import os
from collections import Counter
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def read_ndjson(filepath):
    trajectories = {}
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            if "track" not in data:
                continue
            track = data["track"]
            ped_id = track["p"]
            trajectories.setdefault(ped_id, []).append([track["f"], track["x"], track["y"]])
    for ped_id in trajectories:
        trajectories[ped_id].sort(key=lambda row: row[0])
    return trajectories


def _split_into_contiguous_segments(frames, xy):
    """Split a pedestrian's trajectory into contiguous segments.

    TrajNet++ data may have frame jumps (scene breaks) within
    a single pedestrian's trajectory. We split at those breaks
    so each segment has a uniform frame step.

    A 'jump' is detected when the frame diff differs from the
    most common (mode) diff for that pedestrian.
    """
    if len(frames) < 2:
        return [xy]

    diffs = [frames[i + 1] - frames[i] for i in range(len(frames) - 1)]

    # Find the mode (most common) frame diff — this is the "normal" step
    mode_diff = Counter(diffs).most_common(1)[0][0]

    segments = []
    seg_start = 0

    for i, d in enumerate(diffs):
        if d != mode_diff:
            # End current segment at position i (inclusive)
            seg_xy = xy[seg_start : i + 1]
            if len(seg_xy) >= 2:
                segments.append(seg_xy)
            seg_start = i + 1

    # Last segment
    seg_xy = xy[seg_start:]
    if len(seg_xy) >= 2:
        segments.append(seg_xy)

    return segments


def make_windows(trajectories, obs_len=8, pred_len=12):
    """Create sliding windows from trajectories.

    Key design decisions:
    - Splits trajectories at frame jumps (scene breaks) so each
      window only contains temporally contiguous positions
    - Normalises positions relative to the last observed position
      so the model predicts relative displacements from "here"
    """
    obs_seqs, pred_seqs = [], []
    window_size = obs_len + pred_len

    for ped_id, positions in trajectories.items():
        frames = [r[0] for r in positions]
        xy = np.array([[r[1], r[2]] for r in positions], dtype=np.float32)

        # Split at frame jumps to get contiguous segments
        segments = _split_into_contiguous_segments(frames, xy)

        for seg_xy in segments:
            if len(seg_xy) < window_size:
                continue

            for start in range(len(seg_xy) - window_size + 1):
                window = seg_xy[start : start + window_size].copy()

                # Normalise: subtract the last observed position
                # so the model predicts relative displacements from "here"
                origin = window[obs_len - 1].copy()
                window = window - origin

                obs_seqs.append(window[:obs_len])
                pred_seqs.append(window[obs_len:])

    return obs_seqs, pred_seqs


def load_folder(folder_path, obs_len=8, pred_len=12, max_synth_ratio=2.0):
    """Load trajectory data from a folder.

    Args:
        folder_path: path to the data folder
        obs_len: number of observed timesteps
        pred_len: number of predicted timesteps
        max_synth_ratio: maximum ratio of synthetic to real data.
            If synthetic data exceeds this ratio, it will be downsampled.
            Set to None to disable balancing.
    """
    real_obs, real_pred = [], []
    synth_obs, synth_pred = [], []

    # Curated list of ETH/UCY benchmark + synthetic datasets
    # The CFF files are excluded because they are massive and
    # not part of the standard trajectory prediction benchmark.
    use_files = [
        "biwi_eth", "biwi_hotel",
        "crowds_zara01", "crowds_zara02", "crowds_zara03",
        "crowds_students001", "crowds_students003",
        "crowds_uni_examples",
        "wildtrack", "lcas",
        "orca_synth",
    ]

    synth_names = ["orca_synth"]

    for root, dirs, files in os.walk(folder_path):
        for filename in sorted(files):
            if not filename.endswith(".ndjson"):
                continue
            if not any(name in filename for name in use_files):
                continue
            filepath = os.path.join(root, filename)
            print(f"  Loading: {filename}")
            trajectories = read_ndjson(filepath)
            obs, pred = make_windows(trajectories, obs_len, pred_len)

            is_synth = any(name in filename for name in synth_names)
            if is_synth:
                synth_obs.extend(obs)
                synth_pred.extend(pred)
            else:
                real_obs.extend(obs)
                real_pred.extend(pred)

    print(f"  Real windows: {len(real_obs)}")
    print(f"  Synth windows: {len(synth_obs)}")

    # ── Balance synthetic vs real data ──────────────────────
    # If synthetic data overwhelms real data, the model only
    # learns synthetic motion patterns. Cap synthetic to
    # max_synth_ratio * real_count.
    if max_synth_ratio is not None and len(real_obs) > 0 and len(synth_obs) > 0:
        max_synth = int(len(real_obs) * max_synth_ratio)
        if len(synth_obs) > max_synth:
            print(f"  Downsampling synth: {len(synth_obs)} → {max_synth}")
            rng = np.random.RandomState(42)
            idx = rng.choice(len(synth_obs), max_synth, replace=False)
            synth_obs = [synth_obs[i] for i in idx]
            synth_pred = [synth_pred[i] for i in idx]

    all_obs = real_obs + synth_obs
    all_pred = real_pred + synth_pred
    print(f"  Total windows: {len(all_obs)}")
    return all_obs, all_pred

class TrajectoryDataset(Dataset):
    def __init__(self, obs_seqs, pred_seqs, augment=False):
        self.obs  = torch.tensor(np.array(obs_seqs),  dtype=torch.float32)
        self.pred = torch.tensor(np.array(pred_seqs), dtype=torch.float32)
        self.augment = augment

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, idx):
        obs  = self.obs[idx].clone()    # (8, 2)
        pred = self.pred[idx].clone()   # (12, 2)

        if self.augment:
            # Concatenate obs + pred for consistent augmentation
            # shape: (20, 2)
            full = torch.cat([obs, pred], dim=0)

            # ── Random rotation ─────────────────────────────────
            # Rotate trajectory by a random angle (0-360°)
            # Teaches model that direction of motion doesn't matter
            theta = torch.rand(1).item() * 2 * 3.14159265
            cos_t = torch.cos(torch.tensor(theta))
            sin_t = torch.sin(torch.tensor(theta))
            rot = torch.tensor([[cos_t, -sin_t],
                                [sin_t,  cos_t]])
            full = full @ rot.T

            # ── Random scaling ──────────────────────────────────
            # Scale trajectory by 0.8x – 1.2x
            # Teaches model to handle different walking speeds
            scale = 0.8 + torch.rand(1).item() * 0.4
            full = full * scale

            # ── Random flip ─────────────────────────────────────
            # Flip x-axis with 50% probability
            # Teaches model to handle left/right symmetry
            if torch.rand(1).item() > 0.5:
                full[:, 0] = -full[:, 0]

            obs  = full[:8]
            pred = full[8:]

        return obs, pred


def get_dataloaders(train_folder, test_folder, batch_size=64, obs_len=8, pred_len=12,
                    val_split=0.2, max_synth_ratio=2.0):
    """Load data and create train/validation dataloaders.

    IMPORTANT: The TrajNet++ test files do NOT contain ground truth
    predictions (they are withheld for the benchmark challenge).
    Therefore we create train/val splits from the TRAINING data only.

    Args:
        train_folder: path to training data
        test_folder: path to test data (used for additional training data,
                     but only the observed portions)
        batch_size: batch size for dataloaders
        obs_len: number of observed timesteps
        pred_len: number of predicted timesteps
        val_split: fraction of data to use for validation
        max_synth_ratio: maximum ratio of synthetic to real data
                         (to prevent synthetic data from dominating)
    """
    print("Loading training data...")
    all_obs, all_pred = load_folder(train_folder, obs_len, pred_len)

    if len(all_obs) == 0:
        raise ValueError("No training windows created! Check your data paths.")

    # ── Shuffle and split into train/validation ──────────────
    all_obs = np.array(all_obs)
    all_pred = np.array(all_pred)

    n = len(all_obs)
    indices = np.random.RandomState(42).permutation(n)
    val_size = int(n * val_split)

    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    train_obs = all_obs[train_idx]
    train_pred = all_pred[train_idx]
    val_obs = all_obs[val_idx]
    val_pred = all_pred[val_idx]

    print(f"  Train samples: {len(train_obs)}")
    print(f"  Val samples:   {len(val_obs)}")

    train_dataset = TrajectoryDataset(train_obs, train_pred, augment=True)
    val_dataset   = TrajectoryDataset(val_obs, val_pred, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


if __name__ == "__main__":
    TRAIN_FOLDER = "data/trajnet/train"
    TEST_FOLDER  = "data/trajnet/test"
    train_loader, val_loader = get_dataloaders(TRAIN_FOLDER, TEST_FOLDER)
    obs_batch, pred_batch = next(iter(train_loader))
    print(f"obs shape:  {obs_batch.shape}")
    print(f"pred shape: {pred_batch.shape}")
    print("dataloader.py is working correctly!")
