"""
phase2_lstm_encoder.py
======================
Phase 2: 2-Layer LSTM Sentiment Encoder

Architecture:
    Input  : (ws_z, ma_z) per hour → shape [batch, seq_len=24, 2]
    LSTM_1 : input_size=2,  hidden_size=64, num_layers=1, dropout=0.1
    LSTM_2 : input_size=64, hidden_size=64, num_layers=1, dropout=0.1
    Proj   : Linear(64 → latent_dim=16)       ← latent vector per step
    Head   : Linear(16 → 1)                   ← training-only prediction head

Self-supervised pretraining objective:
    Predict next-hour ws_z (MSE loss).
    After training, the Head is discarded. The Encoder (LSTM + Proj) is saved.

Inference:
    Sliding 24H window over full timeline.
    Outputs one 16-dim latent vector per hour per currency.

Output:
    pipeline_output/lstm_weights/lstm_encoder_{CURRENCY}.pt
    pipeline_output/lstm_latents/lstm_latents_{CURRENCY}.parquet
        Columns: latent_0 .. latent_7, ws_z, ma_z

Usage:
    python phase2_lstm_encoder.py
    python phase2_lstm_encoder.py --currencies EUR USD AUD JPY
    python phase2_lstm_encoder.py --epochs 20 --batch-size 512 --latent-dim 8
"""

import argparse
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

# Suppress PyTorch dropout warning for single-layer LSTM
warnings.filterwarnings(
    "ignore",
    message="dropout option adds dropout after all but last recurrent layer",
    category=UserWarning,
)

# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BASE_DIR    = Path(__file__).parent
INPUT_DIR   = BASE_DIR / "pipeline_output" / "gdelt_15min"    # Phase 1 output
FF_DIR      = BASE_DIR / "pipeline_output" / "ff_events"   # Phase 0 output
WEIGHTS_DIR = BASE_DIR / "pipeline_output" / "lstm_weights"
LATENT_DIR  = BASE_DIR / "pipeline_output" / "lstm_latents"
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ALL_CURRENCIES = ["EUR", "USD", "AUD", "JPY"]


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────
class SentimentWindowDataset(Dataset):
    """
    Sliding-window dataset for self-supervised LSTM pretraining.

    For each time step t:
        X : (combined_z, ma_z) for hours [t-seq_len : t]   → shape (seq_len, 2)
        y : combined_z at hour t                            → scalar

    combined_z = ws_z (GDELT) + sf_z (FF macro surprise) — unified sentiment.
    Both ws_z and sf_z are Expanding_Z_Score normalized in Phases 1 & 0
    respectively, so they share the same scale and are safely additive.
    """

    def __init__(self, df: pd.DataFrame, seq_len: int = 24):
        self.seq_len = seq_len
        # Use combined_z and ma_z as primary input signal
        vals = df[["combined_z", "ma_z"]].values.astype(np.float32)
        self.data = torch.from_numpy(vals)
        self.n    = len(self.data) - seq_len

    def __len__(self) -> int:
        return max(0, self.n)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.data[idx : idx + self.seq_len]           # (seq_len, 2)
        y = x                                             # Autoencoder target: reconstruct x
        return x, y


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────
class LSTMSentimentEncoder(nn.Module):
    """
    2-layer stacked LSTM → 16-dim latent projection.

    Architecture:
        LSTM_1 : input=2,  hidden=64, dropout=0 (single layer — dropout not applicable)
        Dropout : p=dropout applied BETWEEN layers (correct placement)
        LSTM_2 : input=64, hidden=64, dropout=0
        Proj   : Linear(64 → latent_dim)
        Head   : Linear(latent_dim → 1)  ← removed after training

    Note: PyTorch LSTM dropout only applies to outputs of intermediate layers
    when num_layers > 1. Using separate LSTM modules with an explicit nn.Dropout
    between them achieves the same regularization effect correctly.
    """

    def __init__(
        self,
        input_size:  int = 2,
        hidden_size: int = 64,
        latent_dim:  int = 16,
        dropout:     float = 0.1,
    ):
        super().__init__()
        self.lstm1 = nn.LSTM(
            input_size, hidden_size,
            num_layers=1, batch_first=True, dropout=0.0,  # dropout=0: no warning
        )
        self.inter_dropout = nn.Dropout(p=dropout)  # applied between LSTM layers
        self.lstm2 = nn.LSTM(
            hidden_size, hidden_size,
            num_layers=1, batch_first=True, dropout=0.0,
        )
        self.proj = nn.Linear(hidden_size, latent_dim)
        self.seq_len = 24 # Default sequence length
        # Autoencoder decoder: reconstruct (seq_len, 2)
        self.decoder = nn.Linear(latent_dim, self.seq_len * input_size)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward through both LSTM layers and project to latent space.
        Dropout is applied between LSTM_1 and LSTM_2 outputs.

        Args:
            x : (batch, seq_len, 2)
        Returns:
            latent : (batch, latent_dim)
        """
        out1, _ = self.lstm1(x)                    # (batch, seq_len, 64)
        out1_d  = self.inter_dropout(out1)         # inter-layer dropout
        out2, _ = self.lstm2(out1_d)               # (batch, seq_len, 64)
        h_last  = out2[:, -1, :]                   # (batch, 64) — last time step
        latent  = self.proj(h_last)                # (batch, latent_dim)
        return latent

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass for training: encode → decode to reconstruct input.

        Args:
            x : (batch, seq_len, 2)
        Returns:
            pred : (batch, seq_len, 2)
        """
        latent = self.encode(x)
        decoded = self.decoder(latent)             # (batch, seq_len * 2)
        return decoded.view(x.size(0), x.size(1), x.size(2))


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _load_and_merge_ff(df_gdelt: pd.DataFrame, currency: str) -> pd.DataFrame:
    """
    Merge Forex Factory surprise (sf_z) from Phase 0 into the GDELT 1H DataFrame.

    Combined Sentiment Score:
        combined_z = ws_z + sf_z

    Rationale:
        - ws_z (GDELT)  : continuous news sentiment, z-scored, every hour
        - sf_z (FF)     : discrete macro surprise shock, z-scored, sparse (~1-2/week)
        - Both are on the SAME Expanding_Z_Score scale → additive combination valid
        - When no FF event: sf_z = 0  → combined_z = ws_z  (no change)
        - When FF surprise: sf_z ≠ 0  → combined_z amplifies/dampens GDELT signal

    Returns df with new column 'combined_z'. If FF file not found, combined_z = ws_z.
    """
    df = df_gdelt.copy()
    # Bug 2 fix: clip ws_z/ma_z — GDELT latent parquet had ma_z min=-100M
    # (validate_normalization.py: JPY LSTM latent ma_z mean=-11388, std=1067156)
    df["ws_z"] = df["ws_z"].clip(-10.0, 10.0)
    df["ma_z"] = df["ma_z"].clip(-10.0, 10.0)

    ff_path = FF_DIR / f"ff_surprise_1h_{currency}.parquet"

    if ff_path.exists():
        ff = pd.read_parquet(ff_path)[["sf_z"]]
        if ff.index.tz is None:
            ff.index = ff.index.tz_localize("UTC")
        # Align on common index (inner — only hours present in GDELT data)
        df = df.join(ff, how="left")
        df["sf_z"] = df["sf_z"].fillna(0.0)
        # Bug 1 fix: clip sf_z — z-score can blow up with skewed FF distribution
        # (validate_normalization.py: JPY sf_z min=-146, max=+88)
        df["sf_z"] = df["sf_z"].clip(-5.0, 5.0)
        # Bug 3 fix: clip combined_z — AUD had max=268 → root cause of loss=8.7
        df["combined_z"] = (df["ws_z"] + df["sf_z"]).clip(-10.0, 10.0)
        log.info(f"  Merged FF sf_z → combined_z = clip(ws_z+sf_z,-10,10)  "
                 f"| non-zero FF hours: {(df['sf_z'] != 0).sum()}")
    else:
        log.warning(f"  FF file not found for {currency}: {ff_path} — combined_z = ws_z")
        df["sf_z"]      = 0.0
        df["combined_z"] = df["ws_z"]

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────
def train_encoder(
    df: pd.DataFrame,
    currency: str,
    seq_len:    int   = 24,
    epochs:     int   = 20,
    batch_size: int   = 512,
    lr:         float = 3e-4,
    latent_dim: int   = 16,
    patience:   int   = 10,    # Early stopping patience
) -> LSTMSentimentEncoder:
    """
    Self-supervised pretraining for one currency's LSTM encoder with Early Stopping.
    """
    dataset    = SentimentWindowDataset(df, seq_len=seq_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    model     = LSTMSentimentEncoder(latent_dim=latent_dim).to(DEVICE)
    model.seq_len = seq_len # Set dynamic sequence length for decoder
    model.decoder = nn.Linear(latent_dim, seq_len * 2).to(DEVICE)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.HuberLoss(delta=1.0)

    best_loss = float("inf")
    best_state = None
    patience_counter = 0

    log.info(f"    [{currency}] Training starts (patience={patience})")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches  = 0
        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)
            optimizer.zero_grad()
            pred = model(x_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches  += 1
        
        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)

        # Early Stopping check
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 5 == 0 or epoch == 1:
            log.info(f"    [{currency}] Epoch {epoch:3d}/{epochs} | loss={avg_loss:.6f} | best={best_loss:.6f}")

        if patience_counter >= patience:
            log.info(f"    [{currency}] Early stopping at epoch {epoch} (best_loss={best_loss:.6f})")
            break

    if best_state:
        model.load_state_dict(best_state)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def run_inference(
    df: pd.DataFrame,
    model: LSTMSentimentEncoder,
    seq_len:    int = 24,
    batch_size: int = 512,
    latent_dim: int = 8,
) -> pd.DataFrame:
    """
    Produce one latent vector per hour using sliding-window inference.

    Input to LSTM: [combined_z, ma_z] — unified GDELT+FF sentiment + attention.

    The first seq_len rows have no history and receive a zero latent vector.
    Output latent[t] was encoded using only hours [t-24 .. t-1] — no look-ahead.

    Returns:
        DataFrame with columns [latent_0..15, combined_z, ws_z, ma_z, sf_z]
        Same DatetimeIndex as input df.
    """
    model.eval()
    # Use combined_z as primary signal (GDELT + FF merged)
    vals = torch.tensor(df[["combined_z", "ma_z"]].values, dtype=torch.float32)
    n    = len(vals)

    latents = np.zeros((n, latent_dim), dtype=np.float32)

    starts = list(range(0, n - seq_len, 1))
    for batch_start in range(0, len(starts), batch_size):
        batch_idx = starts[batch_start : batch_start + batch_size]
        batch_x   = torch.stack([vals[i : i + seq_len] for i in batch_idx]).to(DEVICE)
        encoded   = model.encode(batch_x).cpu().numpy()
        for j, i in enumerate(batch_idx):
            latents[i + seq_len - 1] = encoded[j]

    # Standard Scaling for latent variables
    scaler = StandardScaler()
    latents = scaler.fit_transform(latents)

    latent_cols = [f"latent_{i}" for i in range(latent_dim)]
    result = pd.DataFrame(latents, index=df.index, columns=latent_cols)
    # Carry through all score columns for Phase 3 reference
    result["combined_z"] = df["combined_z"].values  # GDELT + FF unified
    result["ws_z"]       = df["ws_z"].values         # GDELT only
    result["ma_z"]       = df["ma_z"].values         # Market attention
    result["sf_z"]       = df["sf_z"].values         # FF only
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────
def run(
    currencies: list[str],
    seq_len:    int   = 24,
    epochs:     int   = 20,
    batch_size: int   = 512,
    latent_dim: int   = 8,
    lr:         float = 3e-4,
) -> None:
    """Train LSTM encoder and run inference for each currency.

    For each currency:
        1. Load GDELT 1H parquet (ws_z, ma_z)
        2. Merge FF surprise sf_z (Phase 0)
        3. Compute combined_z = ws_z + sf_z
        4. Train LSTM Autoencoder on [combined_z, ma_z]
        5. Run sliding-window inference → latent per hour
        6. Scale latents using StandardScaler
        7. Save latent parquet (latent_0..7, combined_z, ws_z, ma_z, sf_z)
    """
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    LATENT_DIR.mkdir(parents=True, exist_ok=True)

    for currency in currencies:
        in_path = INPUT_DIR / f"gdelt_15min_{currency}.parquet"
        if not in_path.exists():
            log.warning(f"  [{currency}] Input not found: {in_path} — skipping")
            continue

        log.info(f"\n{'─'*55}")
        log.info(f"  Currency: {currency}")
        log.info(f"{'─'*55}")

        # 1. Load GDELT 1H data
        df_gdelt = pd.read_parquet(in_path)
        log.info(f"  Loaded {len(df_gdelt):,} 1H rows | "
                 f"{df_gdelt.index[0].date()} → {df_gdelt.index[-1].date()}")

        # 2+3. Merge FF sf_z → compute combined_z = ws_z + sf_z
        df = _load_and_merge_ff(df_gdelt, currency)
        log.info(f"  LSTM input: [combined_z=(ws_z+sf_z), ma_z] | "
                 f"target: next combined_z")

        # 4. Train
        log.info(f"  Training LSTM encoder (epochs={epochs}, lr={lr}) ...")
        model = train_encoder(
            df, currency,
            seq_len=seq_len, epochs=epochs,
            batch_size=batch_size, lr=lr, latent_dim=latent_dim,
        )

        # 5. Save weights
        w_path = WEIGHTS_DIR / f"lstm_encoder_{currency}.pt"
        torch.save(model.state_dict(), w_path)
        log.info(f"  Saved weights → {w_path}")

        # 6. Inference → latent parquet
        log.info(f"  Running sliding-window inference ...")
        latent_df = run_inference(df, model, seq_len=seq_len,
                                  batch_size=batch_size, latent_dim=latent_dim)
        l_path = LATENT_DIR / f"lstm_latents_{currency}.parquet"
        latent_df.to_parquet(l_path)
        log.info(f"  Saved latents → {l_path}  shape={latent_df.shape}")


def main():
    parser = argparse.ArgumentParser(description="Phase 2: LSTM Sentiment Encoder")
    parser.add_argument("--currencies", nargs="+", default=ALL_CURRENCIES)
    parser.add_argument("--seq-len",    type=int,   default=24,   help="Context window in hours")
    parser.add_argument("--epochs",     type=int,   default=20,   help="Training epochs")
    parser.add_argument("--batch-size", type=int,   default=512)
    parser.add_argument("--latent-dim", type=int,   default=8,    help="Latent vector size")
    parser.add_argument("--lr",         type=float, default=3e-4, help="Learning rate")
    args = parser.parse_args()

    log.info("=" * 55)
    log.info("  Phase 2: LSTM Sentiment Encoder")
    log.info("=" * 55)
    log.info(f"  Device      : {DEVICE}")
    log.info(f"  Currencies  : {args.currencies}")
    log.info(f"  Seq len     : {args.seq_len}H")
    log.info(f"  Latent dim  : {args.latent_dim}")
    log.info(f"  Epochs      : {args.epochs}")

    run(
        currencies=args.currencies,
        seq_len=args.seq_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        latent_dim=args.latent_dim,
        lr=args.lr,
    )
    log.info("\nPhase 2 complete → Run: python phase3_relational_mapper.py")


if __name__ == "__main__":
    main()
