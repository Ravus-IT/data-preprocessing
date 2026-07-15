"""
phase3_4_builder.py
===================
Phase 3 + Phase 4 Combined: Relational Mapper + TFT Dataset Builder

Replaces running phase3_relational_mapper.py + phase4_tft_builder.py separately.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HOW 1H NEWS + 5M PRICE ARE COMBINED (Temporal Alignment)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  GDELT/FF data is 1H aggregated. Price candles are 5M. They must align:

  Step 1: Upsample 1H → 5M (forward fill, limit=12 × 5M = 60min)
    - 09:00 news → fills 09:05, 09:10, ..., 10:00 candles
    - After 60min: stale data zeroed (limit=12 prevents indefinite propagation)

  Step 2: merge_asof(backward, tolerance=15min)
    - Each 5M price candle gets the MOST RECENT news data available
    - Price candle at 08:35 ← matches news up to 08:20 (backward)
    - Candles with no news within 15min tolerance → fill with 0

  Step 3: T-1 Firewall (shift=1 candle)
    - ALL news/latent columns shifted 1 × 5M period
    - Model at 08:35 sees news from ≤ 08:30 only (anti-look-ahead)

  Changing to 15M or 30M:
    - Set TIMEFRAME = "15M" (or "30M")
    - Set FFILL_LIMIT = 4  (4×15M=60min) or 2 (2×30M=60min)
    - Update MERGE_TOLERANCE = pd.Timedelta("15min") as needed
    - Price CSV must exist: {PAIR}_{TIMEFRAME}_Final_ML.csv

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Output:
    pipeline_output/tft_data/train.parquet
    pipeline_output/tft_data/val.parquet
    pipeline_output/tft_data/test.parquet
    pipeline_output/tft_data/feature_config.json
    pipeline_output/tft_data/{PAIR}_enriched.parquet  (intermediate, kept for debug)

Usage:
    python phase3_4_builder.py
    python phase3_4_builder.py --pairs EURUSD AUDUSD USDJPY
    python phase3_4_builder.py --timeframe 15M          # change to 15M
    python phase3_4_builder.py --train-months 24 --val-days 21
"""

import argparse
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore", category=FutureWarning)

# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BASE_DIR   = Path(__file__).parent
LATENT_DIR = BASE_DIR / "pipeline_output" / "lstm_latents"
FF_DIR     = BASE_DIR / "pipeline_output" / "ff_events"
OUTPUT_DIR = BASE_DIR / "pipeline_output" / "tft_data"
LATENT_DIM = 8

# ─────────────────────────────────────────────────────────────────────────────
# ⚙️  Timeframe Configuration
# ─────────────────────────────────────────────────────────────────────────────
TIMEFRAME_CONFIG = {
    "5M" : {"freq": "5min",  "ffill_limit": 12, "encoder_length": 144},  # 12H
    "15M": {"freq": "15min", "ffill_limit":  4, "encoder_length":  48},  # 12H
    "30M": {"freq": "30min", "ffill_limit":  2, "encoder_length":  24},  # 12H
    "1H" : {"freq": "1h",    "ffill_limit":  1, "encoder_length":  12},  # 12H
}

# Pair → (base currency, quote currency)
PAIR_MAP = {
    "EURUSD": {"base": "EUR", "quote": "USD"},
    "AUDUSD": {"base": "AUD", "quote": "USD"},
    "USDJPY": {"base": "USD", "quote": "JPY"},
}
ALL_CURRENCIES = ["EUR", "USD", "AUD", "JPY"]

# FF columns merged per role
FF_COLS_PER_ROLE = ["sf_z", "Impact_Score_sum", "has_high_impact", "event_count"]

MERGE_TOLERANCE = pd.Timedelta("15min")
TARGET_SCALE    = 10_000   # fractional return → pip-scale

# Phase 4 date split defaults (backward from reference date)
DEFAULT_REF_DATE     = "2024-12-31"
DEFAULT_TRAIN_MONTHS = 24
DEFAULT_TEST_MONTHS  = 2

# TFT Known-future features (calendar — computable without price)
KNOWN_FUTURE_COLS = {
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "is_asian", "is_london", "is_new_york", "is_session_overlap",
}

# Columns to exclude from TFT input (absolute price levels, raw OHLC)
EXCLUDE_COLS = {
    "Open", "High", "Low", "Close",
    "target_upper", "target_lower",
    "ema_20_5M", "ema_50_5M", "ema_20_15M", "ema_50_15M",
    "ema_20_30M", "ema_50_30M", "ema_20_1H", "ema_50_1H",
    "atr_14_5M", "atr_14_15M", "atr_14_30M", "atr_14_1H",
    "range_5M", "range_15M", "range_30M", "range_1H",
}


# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 Logic: Relational Mapper + Temporal Alignment
# ─────────────────────────────────────────────────────────────────────────────

def _upsample_to_target(latent_1h: pd.DataFrame, freq: str, ffill_limit: int) -> pd.DataFrame:
    """
    Upsample 1H LSTM latents to target timeframe via forward fill.

    ffill_limit caps stale propagation:
        5M  → limit=12  (12×5M  = 60min = 1H)
        15M → limit=4   (4×15M  = 60min = 1H)
        30M → limit=2   (2×30M  = 60min = 1H)

    This ensures stale news older than 1 hour is never propagated.
    """
    idx_target = pd.date_range(
        start=latent_1h.index[0],
        end=latent_1h.index[-1],
        freq=freq,
        tz="UTC",
    )
    reindexed = latent_1h.reindex(latent_1h.index.union(idx_target))
    reindexed = reindexed.sort_index().ffill(limit=ffill_limit)
    return reindexed.reindex(idx_target)


def _rename_latent_cols(df: pd.DataFrame, role: str) -> pd.DataFrame:
    """Add base_ / quote_ prefix to latent columns."""
    return df.rename(columns={c: f"{role}_{c}" for c in df.columns})


def _load_latent(currency: str) -> pd.DataFrame | None:
    path = LATENT_DIR / f"lstm_latents_{currency}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df


def _load_ff_1h(currency: str) -> pd.DataFrame | None:
    path = FF_DIR / f"ff_surprise_1h_{currency}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df


def _load_price(pair: str, timeframe: str, price_dir: Path) -> pd.DataFrame | None:
    path = price_dir / pair / f"{pair}_{timeframe}.csv"
    if not path.exists():
        fallback_path = price_dir / pair / f"{pair}_{timeframe}.csv"
        if fallback_path.exists():
            path = fallback_path
        else:
            log.error(f"  Price file not found: {path} or {fallback_path}")
            return None
    log.info(f"  Loading price data: {path.name} ...")
    df = pd.read_csv(path, index_col="DateTime_UTC", parse_dates=["DateTime_UTC"])
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    df.sort_index(inplace=True)
    return df


def _apply_t1_firewall(df: pd.DataFrame, news_cols: list[str]) -> pd.DataFrame:
    """
    Shift all news/latent columns by 1 candle period.
    At time T, model sees only news available at T-1.
    Prevents look-ahead bias from same-candle news.
    """
    cols = [c for c in news_cols if c in df.columns]
    df[cols] = df[cols].shift(1).fillna(0.0)
    return df


def enrich_pair(
    pair: str,
    timeframe: str = "5M",
    freq: str = "5min",
    ffill_limit: int = 12,
    all_currencies: list[str] | None = None,
    price_dir: Path | None = None,
) -> pd.DataFrame | None:
    """
    Phase 3 core: Temporal alignment of 1H news → target timeframe price candles.

    Steps:
        1. Load base/quote LSTM latents (16-dim each)
        2. Load FF surprise scalars (sf_z, Impact_Score_sum, etc.)
        3. Upsample 1H → target timeframe via ffill(limit=ffill_limit)
        4. merge_asof(backward, tolerance=15min) with price candles
        5. T-1 firewall: shift all news/latent cols by 1 candle
    """
    if pair not in PAIR_MAP:
        log.error(f"  Pair '{pair}' not in PAIR_MAP")
        return None

    base_ccy  = PAIR_MAP[pair]["base"]
    quote_ccy = PAIR_MAP[pair]["quote"]
    log.info(f"\n  Pair: {pair} | base={base_ccy}  quote={quote_ccy}")

    # ── 1. Load LSTM latents ──────────────────────────────────────────────────
    log.info(f"  Upsampling LSTM latents 1H → {timeframe} ...")

    base_lat  = _load_latent(base_ccy)
    quote_lat = _load_latent(quote_ccy)

    if base_lat is None or quote_lat is None:
        log.error(f"  Missing latents for {base_ccy} or {quote_ccy}")
        return None

    # Latent columns + sentiment scalars
    latent_cols = [f"latent_{i}" for i in range(LATENT_DIM)]
    scalar_cols = ["combined_z", "ma_z", "ws_z", "sf_z"]
    cols_to_use = latent_cols + [c for c in scalar_cols if c in base_lat.columns]

    base_5m  = _upsample_to_target(_rename_latent_cols(base_lat[cols_to_use],  "base"),  freq, ffill_limit)
    quote_5m = _upsample_to_target(_rename_latent_cols(quote_lat[cols_to_use], "quote"), freq, ffill_limit)
    news_tf  = pd.concat([base_5m, quote_5m], axis=1).sort_index()

    # ── 2. Merge extra FF metrics (Impact_Score, etc.) ────────────────────────
    def _merge_extra_ff(current_df: pd.DataFrame, ff_1h: pd.DataFrame | None, role: str) -> pd.DataFrame:
        if ff_1h is None:
            return current_df
        ff_tf = _upsample_to_target(ff_1h, freq, ffill_limit)
        if "sf_z" in ff_tf.columns:
            ff_tf = ff_tf.drop(columns=["sf_z"])  # already in latent as {role}_sf_z
        if ff_tf.empty:
            return current_df
        ff_tf = ff_tf.rename(columns={c: f"{role}_{c}" for c in ff_tf.columns})
        return current_df.join(ff_tf, how="left")

    base_ff_1h  = _load_ff_1h(base_ccy)
    quote_ff_1h = _load_ff_1h(quote_ccy)
    news_tf = _merge_extra_ff(news_tf, base_ff_1h,  "base")
    news_tf = _merge_extra_ff(news_tf, quote_ff_1h, "quote")

    # ── 3. Load price & merge_asof ────────────────────────────────────────────
    price_df = _load_price(pair, timeframe, price_dir)
    if price_df is None:
        return None
    log.info(f"  Price rows: {len(price_df):,} | {price_df.index[0].date()} → {price_df.index[-1].date()}")

    # Build news columns list for T-1 firewall
    news_cols = (
        [c for c in news_tf.columns]
    )

    log.info(f"  merge_asof (backward, tolerance=15min) ...")
    price_reset = price_df.reset_index()
    news_reset  = news_tf.reset_index().rename(columns={"index": "DateTime_UTC"})
    news_reset  = news_reset.sort_values("DateTime_UTC")

    merged = pd.merge_asof(
        price_reset.sort_values("DateTime_UTC"),
        news_reset,
        on="DateTime_UTC",
        direction="backward",
        tolerance=MERGE_TOLERANCE,
    )
    merged = merged.set_index("DateTime_UTC")

    # Fill candles with no news within tolerance → 0
    merged[news_cols] = merged[[c for c in news_cols if c in merged.columns]].fillna(0.0)

    # ── 4. T-1 Firewall ───────────────────────────────────────────────────────
    log.info(f"  Applying T-1 firewall (shift=1) on {len(news_cols)} columns ...")
    merged = _apply_t1_firewall(merged, news_cols)

    # ── 5. Sentiment-Volatility Interaction ───────────────────────────────────
    atr_col = f"atr_14_{timeframe}"
    if atr_col in merged.columns:
        log.info(f"  Creating Interaction Features with {atr_col} ...")
        for i in range(LATENT_DIM):
            if f"base_latent_{i}" in merged.columns:
                merged[f"base_latent_{i}_x_atr"] = merged[f"base_latent_{i}"] * merged[atr_col]
            if f"quote_latent_{i}" in merged.columns:
                merged[f"quote_latent_{i}_x_atr"] = merged[f"quote_latent_{i}"] * merged[atr_col]

    log.info(f"  Enriched shape: {merged.shape}")
    return merged


# ─────────────────────────────────────────────────────────────────────────────
# Phase 4 Logic: TFT Dataset Builder
# ─────────────────────────────────────────────────────────────────────────────

def _classify_features(df: pd.DataFrame) -> dict:
    """Auto-classify columns into TFT known/unknown/static."""
    meta = {
        "group_id", "pair", "timeframe", "time_idx",
        "target_upper_pip", "target_lower_pip", "target_upper", "target_lower",
        "target_upper_norm", "target_lower_norm",
    } | EXCLUDE_COLS

    known, unknown = [], []
    for col in df.columns:
        if col in meta or col in {"pair", "timeframe", "group_id"}:
            continue
        if col in KNOWN_FUTURE_COLS:
            known.append(col)
        else:
            unknown.append(col)

    return {
        "time_varying_known_reals":   sorted(known),
        "time_varying_unknown_reals": sorted(unknown),
        "static_categoricals":        ["pair", "timeframe"],
        "target":                     ["target_upper_pip", "target_lower_pip"],
    }


def _prepare_df(df: pd.DataFrame, pair: str, timeframe: str) -> pd.DataFrame:
    """Add group metadata, compute pip-scale target_range, clean data."""
    df = df.copy()

    # Calculate Multi-Targets if missing (e.g. from raw resampled_fx data)
    if "target_upper" not in df.columns or "target_lower" not in df.columns:
        log.info(f"  [{pair}] Calculating target_upper and target_lower on the fly ...")
        # Shift -1 to predict NEXT candle's movement relative to CURRENT close
        df["target_upper"] = df["High"].shift(-1) - df["Close"]
        df["target_lower"] = df["Close"] - df["Low"].shift(-1)
        
        # Drop the last row which will have NaN targets due to shift(-1)
        df.dropna(subset=["target_upper", "target_lower"], inplace=True)

    # Target: fractional return → pip scale
    df["target_upper_pip"] = df["target_upper"] * TARGET_SCALE
    df["target_lower_pip"] = df["target_lower"] * TARGET_SCALE
    df["group_id"]     = f"{pair}_{timeframe}"
    df["pair"]         = pair
    df["timeframe"]    = timeframe

    # Clean
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0.0, inplace=True)

    # Clip target outliers
    for t_col in ["target_upper_pip", "target_lower_pip"]:
        p005 = df[t_col].quantile(0.005)
        p995 = df[t_col].quantile(0.995)
        df[t_col] = df[t_col].clip(p005, p995)

    # Filter invalid targets
    before = len(df)
    df = df.dropna(subset=["target_upper_pip", "target_lower_pip"]).copy()
    if before - len(df) > 0:
        log.info(f"    [{pair}] Filtered {before-len(df):,} zero/invalid target rows")

    df["time_idx"] = np.arange(len(df), dtype=np.int32)
    return df


def _split_dates(ref_date: str, train_months: int, test_months: int, train_start_date: str = ""):
    ref       = pd.to_datetime(ref_date).tz_localize("UTC")
    
    if train_start_date:
        # Forward calculation from explicitly provided train_start
        history_start = pd.to_datetime(train_start_date, dayfirst=False).tz_localize("UTC")
        val_end = history_start + pd.DateOffset(months=train_months) - pd.Timedelta(seconds=1)
        test_start = history_start + pd.DateOffset(months=train_months)
        test_end = test_start + pd.DateOffset(months=test_months) - pd.Timedelta(seconds=1)
    else:
        # Backward calculation from reference date
        test_end = ref
        test_start = test_end - pd.DateOffset(months=test_months)
        val_end    = test_start - pd.Timedelta(seconds=1)
        history_start = test_start - pd.DateOffset(months=train_months)

    total_history_days = (val_end - history_start).days
    
    # Validation is 20% of the total history period
    val_days   = int(total_history_days * 0.2)
    val_start  = val_end - pd.Timedelta(days=val_days)
    
    # Training is the remaining 80%
    train_end  = val_start  - pd.Timedelta(seconds=1)
    
    return (
        history_start.strftime("%Y-%m-%d"),
        train_end.strftime("%Y-%m-%d"),
        val_start.strftime("%Y-%m-%d"),
        val_end.strftime("%Y-%m-%d"),
        test_start.strftime("%Y-%m-%d"),
        test_end.strftime("%Y-%m-%d"),
    )


def _scale_features(
    df_train: pd.DataFrame,
    df_val:   pd.DataFrame,
    df_test:  pd.DataFrame,
    feature_cols: list[str],
) -> tuple:
    cols = [c for c in feature_cols if c in df_train.columns]
    if not cols:
        return df_train, df_val, df_test

    scaler = RobustScaler()
    df_train, df_val, df_test = df_train.copy(), df_val.copy(), df_test.copy()
    df_train[cols] = scaler.fit_transform(df_train[cols])
    df_val[cols]   = scaler.transform(df_val[cols])
    df_test[cols]  = scaler.transform(df_test[cols])
    log.info(f"    RobustScaler applied to {len(cols)} feature columns")
    return df_train, df_val, df_test


# ─────────────────────────────────────────────────────────────────────────────
# Main Runner
# ─────────────────────────────────────────────────────────────────────────────

def run(
    pairs:        list[str],
    timeframe:    str   = "5M",
    train_start:  str   = "",
    train_end:    str   = "",
    val_start:    str   = "",
    val_end:      str   = "",
    test_start:   str   = "",
    test_end:     str   = "",
    encoder_length: int = 144,
    save_enriched: bool = True,
    price_dir:    str   = "",
) -> None:

    tf_cfg     = TIMEFRAME_CONFIG.get(timeframe, TIMEFRAME_CONFIG["5M"])
    freq       = tf_cfg["freq"]
    ffill_lim  = tf_cfg["ffill_limit"]
    enc_length = encoder_length or tf_cfg["encoder_length"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    available = [
        c for c in ALL_CURRENCIES
        if (LATENT_DIR / f"lstm_latents_{c}.parquet").exists()
    ]
    log.info(f"  Available currency latents: {available}")
    log.info(f"  Timeframe : {timeframe}  (freq={freq}, ffill_limit={ffill_lim})")

    all_train, all_val, all_test = [], [], []
    feature_config: dict = {}

    price_dir_path = Path(price_dir) if price_dir else BASE_DIR.parent / "ml_final_ready_all"

    for pair in pairs:
        # ── Phase 3: Enrich ───────────────────────────────────────────────────
        enriched = enrich_pair(pair, timeframe, freq, ffill_lim, available, price_dir_path)
        if enriched is None:
            log.warning(f"  Skipping {pair}")
            continue

        if save_enriched:
            enr_path = OUTPUT_DIR / f"{pair}_enriched.parquet"
            enriched.to_parquet(enr_path)
            log.info(f"  Saved enriched → {enr_path}")

        # ── Phase 4: Prepare ──────────────────────────────────────────────────
        df = _prepare_df(enriched, pair, timeframe)

        train = df[(df.index >= train_start) & (df.index <= train_end)]
        val   = df[(df.index >= val_start) & (df.index <= val_end)]
        test  = df[(df.index >= test_start) & (df.index <= test_end)]
        log.info(f"    [{pair}] train={len(train):,}  val={len(val):,}  test={len(test):,}")

        if not feature_config:
            feature_config = _classify_features(df)
            log.info(
                f"    Feature schema: "
                f"{len(feature_config['time_varying_known_reals'])} known | "
                f"{len(feature_config['time_varying_unknown_reals'])} unknown"
            )

        all_feat_cols = (
            feature_config["time_varying_known_reals"] +
            feature_config["time_varying_unknown_reals"]
        )
        train, val, test = _scale_features(train, val, test, all_feat_cols)

        for split_df in [train, val, test]:
            split_df["time_idx"] = np.arange(len(split_df), dtype=np.int32)

        all_train.append(train)
        all_val.append(val)
        all_test.append(test)

    if not all_train:
        log.error("No data produced!")
        return

    df_train = pd.concat(all_train)
    df_val   = pd.concat(all_val)
    df_test  = pd.concat(all_test)

    log.info(f"\n  Combined train : {len(df_train):,} rows")
    log.info(f"  Combined val   : {len(df_val):,} rows")
    log.info(f"  Combined test  : {len(df_test):,} rows")
    log.info(f"  Groups         : {df_train['group_id'].nunique()}")

    df_train.reset_index().to_parquet(OUTPUT_DIR / "train.parquet", index=False)
    df_val.reset_index().to_parquet(OUTPUT_DIR   / "val.parquet",   index=False)
    df_test.reset_index().to_parquet(OUTPUT_DIR  / "test.parquet",  index=False)
    log.info(f"  Saved → {OUTPUT_DIR}/train | val | test .parquet")

    feature_config.update({
        "max_encoder_length":    enc_length,
        "max_prediction_length": 1,
        "pairs":                 pairs,
        "timeframe":             timeframe,
        "target_scale":          TARGET_SCALE,
        "quantiles":             [0.1, 0.5, 0.9],
        "train_start":           train_start,
        "train_end":             train_end,
        "val_start":             val_start,
        "val_end":               val_end,
        "test_start":            test_start,
        "test_end":              test_end,
        "ffill_limit":           ffill_lim,
        "groups":                df_train["group_id"].unique().tolist(),
    })
    cfg_path = OUTPUT_DIR / "feature_config.json"
    with open(cfg_path, "w") as f:
        json.dump(feature_config, f, indent=2)
    log.info(f"  Saved → {cfg_path}")

    log.info("\n  ─── Suggested TFT Config ──────────────────────────")
    log.info(f"  hidden_size          = 128")
    log.info(f"  attention_head_size  = 4")
    log.info(f"  dropout              = 0.15")
    log.info(f"  learning_rate        = 3e-4")
    log.info(f"  max_encoder_length   = {enc_length}")
    log.info(f"  QuantileLoss([0.1, 0.5, 0.9])")
    log.info(f"  ───────────────────────────────────────────────────")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Phase 3+4: Relational Mapper + TFT Builder")
    parser.add_argument("--pairs",         nargs="+", default=list(PAIR_MAP.keys()))
    parser.add_argument("--timeframe",     type=str,  default="5M",
                        choices=["5M", "15M", "30M", "1H"],
                        help="Target timeframe (default: 5M)")
    parser.add_argument("--reference-date", type=str, default=DEFAULT_REF_DATE)
    parser.add_argument("--train-start",   type=str,  default="", help="Explicit start date for training (e.g., '2018-01-01'). Overrides --train-months.")
    parser.add_argument("--train-months",  type=int,  default=DEFAULT_TRAIN_MONTHS)
    parser.add_argument("--test-months",   type=int,  default=DEFAULT_TEST_MONTHS)
    parser.add_argument("--encoder-length", type=int, default=0,
                        help="Override encoder length (0 = auto from timeframe)")
    parser.add_argument("--no-save-enriched", action="store_true",
                        help="Skip saving intermediate enriched parquets")
    parser.add_argument("--price-dir", type=str, default="resampled_fx",
                        help="Path to resampled_fx directory (default: resampled_fx)")
    args = parser.parse_args()

    train_start, train_end, val_start, val_end, test_start, test_end = _split_dates(
        args.reference_date, args.train_months, args.test_months, args.train_start
    )

    log.info("=" * 65)
    log.info("  Phase 3+4: Relational Mapper + TFT Dataset Builder")
    log.info("=" * 65)
    log.info(f"  Pairs      : {args.pairs}")
    log.info(f"  Timeframe  : {args.timeframe}")
    log.info(f"  Train  : {train_start} → {train_end} (80%)")
    log.info(f"  Val    : {val_start} → {val_end} (20%)")
    log.info(f"  Test   : {test_start} → {test_end}")
    log.info(f"")
    log.info(f"  Temporal Alignment Strategy:")
    log.info(f"    1H LSTM latents → {args.timeframe} via ffill(limit={TIMEFRAME_CONFIG[args.timeframe]['ffill_limit']})")
    log.info(f"    merge_asof(backward, tolerance=15min)")
    log.info(f"    T-1 firewall: shift all news cols by 1 candle")

    run(
        pairs          = args.pairs,
        timeframe      = args.timeframe,
        train_start    = train_start,
        train_end      = train_end,
        val_start      = val_start,
        val_end        = val_end,
        test_start     = test_start,
        test_end       = test_end,
        encoder_length = args.encoder_length,
        save_enriched  = not args.no_save_enriched,
        price_dir      = args.price_dir,
    )

    log.info("\nDone → Run: python train_tft.py")


if __name__ == "__main__":
    main()

