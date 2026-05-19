import torch
import torch.nn as nn


# ─────────────────────────────────────────────
# HOW THE MODEL WORKS (big picture)
#
# Input:  8 (x,y) positions  → "where has this pedestrian been?"
# Output: 12 (x,y) positions → "where will this pedestrian go?"
#
# The model now uses VELOCITY FEATURES:
# At each timestep it sees (x, y, dx, dy) where
# dx, dy are the displacement from the previous step
# This tells the model both WHERE and HOW FAST
#
# Two LSTMs chained together:
#
#   ENCODER LSTM
#   Reads the 8 past positions one step at a time
#   Builds up a "memory" of the motion pattern
#   Produces a hidden state = compressed summary of past motion
#
#   DECODER LSTM
#   Takes that hidden state as its starting memory
#   Predicts one future position at a time, 12 times
#   Each predicted position is fed back in as the next input
#   (this is called "autoregressive" decoding)
#
#  past positions          hidden state         future predictions
#  [p1,p2,...,p8]  →  [ENCODER]  →  h  →  [DECODER]  →  [f1,f2,...,f12]
# ─────────────────────────────────────────────


class TrajectoryPredictor(nn.Module):

    def __init__(self, input_dim=2, hidden_dim=128, num_layers=2, output_dim=2, pred_len=12, dropout=0.2):
        super(TrajectoryPredictor, self).__init__()

        # input_dim  = 2 because each position is just (x, y)
        #              but internally we compute velocity features → 4 dims
        # hidden_dim = size of the LSTM's internal memory vector
        #              128 gives enough capacity for diverse motion patterns
        # num_layers = how many LSTMs stacked on top of each other
        #              2 layers allow inter-layer dropout to actually work
        # output_dim = 2 because we predict (x, y) at each future step
        # pred_len   = 12 future steps to predict

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pred_len   = pred_len
        self.input_dim  = input_dim

        # ── INPUT EMBEDDING ──────────────────────────────────────
        # Takes (x, y, dx, dy) = 4 features per timestep
        # Projects them to a richer representation for the LSTM
        # velocity features help the model understand speed & direction
        embed_input = input_dim * 2   # position (x,y) + velocity (dx,dy) = 4
        self.input_embedding = nn.Sequential(
            nn.Linear(embed_input, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )

        # ── ENCODER LSTM ─────────────────────────────────────────
        # Reads the embedded past positions sequentially
        # After seeing all 8 steps, its hidden state (h, c) holds
        # a compressed summary of the pedestrian's motion so far
        # batch_first=True means input shape is (batch, seq, features)
        # dropout is applied between stacked layers (needs num_layers >= 2)
        self.encoder = nn.LSTM(
            input_size=64,              # matches embedding output
            hidden_size=hidden_dim,     # size of the memory vector
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # ── DECODER LSTM ─────────────────────────────────────────
        # Starts from the encoder's final hidden state
        # At each step it takes the last predicted position
        # and outputs the next predicted position
        # Runs pred_len (12) times to produce the full future path
        self.decoder = nn.LSTM(
            input_size=64,              # same embedding applied to decoder inputs
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # ── OUTPUT PROJECTION ────────────────────────────────────
        # Takes the decoder's hidden output (hidden_dim numbers)
        # and projects it down to 2 numbers (x, y)
        # This is the actual predicted position at each future step
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )


    def _add_velocity(self, positions):
        """Compute velocity features from positions.

        Given positions (batch, seq, 2), compute:
        - dx, dy at each step (displacement from previous position)
        - First step velocity is set to zero

        Returns: (batch, seq, 4) with (x, y, dx, dy) per step
        """
        # positions shape: (batch, seq, 2)
        # velocity = difference between consecutive positions
        velocity = torch.zeros_like(positions)
        velocity[:, 1:, :] = positions[:, 1:, :] - positions[:, :-1, :]
        # velocity[:, 0, :] remains zero — no previous step for first position

        # Concatenate position + velocity: (batch, seq, 2) + (batch, seq, 2) → (batch, seq, 4)
        return torch.cat([positions, velocity], dim=-1)


    def forward(self, obs_seq):
        # ── obs_seq shape: (batch_size, obs_len, 2) ──────────────
        # Example: (64, 8, 2) for a batch of 64 trajectories
        #          each with 8 past positions, each position = (x,y)

        batch_size = obs_seq.size(0)

        # STEP A — Add velocity features
        # (batch, 8, 2) → (batch, 8, 4) with (x, y, dx, dy)
        obs_with_vel = self._add_velocity(obs_seq)

        # STEP B — Embed the observed positions + velocities
        # (batch, 8, 4) → (batch, 8, 64)
        obs_embedded = self.input_embedding(obs_with_vel)

        # STEP C — Run encoder over all 8 embedded positions
        # encoder_out : (batch, 8, hidden_dim) — output at every step
        # hidden      : tuple of (h_n, c_n), each (num_layers, batch, hidden_dim)
        # We only care about 'hidden' — the final memory after step 8
        _, hidden = self.encoder(obs_embedded)

        # STEP D — Prepare decoder's first input
        # The decoder starts by receiving the LAST observed position
        # with its velocity (computed from the last two observed positions)
        # Shape: (batch, 1, 2) — the "1" means one timestep
        last_pos = obs_seq[:, -1:, :]        # (batch, 1, 2)
        last_vel = obs_seq[:, -1:, :] - obs_seq[:, -2:-1, :]  # (batch, 1, 2)
        decoder_input_raw = torch.cat([last_pos, last_vel], dim=-1)  # (batch, 1, 4)

        # STEP E — Decode 12 future positions one step at a time
        predictions = []
        prev_pos = obs_seq[:, -1:, :]  # track previous position for velocity

        for _ in range(self.pred_len):

            # Embed the current decoder input: (batch, 1, 4) → (batch, 1, 64)
            dec_embedded = self.input_embedding(decoder_input_raw)

            # Run one decoder step
            # dec_out shape: (batch, 1, hidden_dim)
            # hidden is updated each step — carries memory forward
            dec_out, hidden = self.decoder(dec_embedded, hidden)

            # Project hidden output → predicted (x, y)
            # dec_out[:, 0, :] picks the single timestep → (batch, hidden_dim)
            # after linear: (batch, 2)
            next_pos = self.output_layer(dec_out[:, 0, :])

            predictions.append(next_pos)

            # Compute velocity for next decoder input
            next_pos_unsqueezed = next_pos.unsqueeze(1)  # (batch, 1, 2)
            next_vel = next_pos_unsqueezed - prev_pos     # (batch, 1, 2)
            decoder_input_raw = torch.cat([next_pos_unsqueezed, next_vel], dim=-1)  # (batch, 1, 4)
            prev_pos = next_pos_unsqueezed

        # STEP F — Stack all 12 predictions into one tensor
        # predictions is a list of 12 tensors, each (batch, 2)
        # after stack: (batch, 12, 2)
        predictions = torch.stack(predictions, dim=1)

        return predictions  # shape: (batch, pred_len, 2)


# ─────────────────────────────────────────────
# QUICK TEST — run this file directly to verify model works
# python model.py
# ─────────────────────────────────────────────
if __name__ == "__main__":

    # Create the model
    model = TrajectoryPredictor(
        input_dim=2,
        hidden_dim=128,
        num_layers=2,
        output_dim=2,
        pred_len=12
    )

    # Count total trainable parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model created successfully")
    print(f"Total trainable parameters: {total_params:,}")

    # Create a fake batch to test the forward pass
    # Simulates 64 pedestrians each with 8 past (x,y) positions
    dummy_input = torch.randn(64, 8, 2)

    # Run a forward pass
    output = model(dummy_input)

    print(f"\nForward pass test:")
    print(f"  Input shape:  {dummy_input.shape}")   # (64, 8, 2)
    print(f"  Output shape: {output.shape}")         # (64, 12, 2)

    # Confirm output shape is exactly right
    assert output.shape == (64, 12, 2), "Shape mismatch — something is wrong"
    print("\nmodel.py is working correctly!")
