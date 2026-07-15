"""
phase1_gdelt_aggregator.py
==========================
Phase 1 of the Multi-Timeframe Hybrid FX Prediction Pipeline.

Reads raw GDELT BigQuery CSV exports from:
    gdeltdataset/GDELT_{YYYY}/bq-results-*.csv

Inline Cleaning (no pre-cleaned file required):
    - NaN fill : GoldsteinScale / AvgTone → 0.0 | total_mentions → 1.0
    - Clip     : AvgTone ∈ [-10, 10], GoldsteinScale ∈ [-10, 10], total_mentions ∈ [1, 1000]

Weighted Momentum Synthesis (per-event):
    True_Sentiment = AvgTone × GoldsteinScale × total_mentions

1H / 15min / 5min Currency Aggregation:
    Weighted_Momentum = Sum(True_Sentiment) / Sum(total_mentions)
    Market_Attention  = Sum(total_mentions)

Anti-leakage Normalization (applied AFTER full-timeline concat):
    ws_z = Expanding_Z_Score(Weighted_Momentum, shift=1)
    ma_z = Expanding_Z_Score(Market_Attention,  shift=1)

Publication Firewall Note:
    GDELT event_time_utc is the *occurrence* time, not the ~15-min delayed
    publication time. The T-1 shift applied in Phase 3 (merge_asof) ensures
    the model never receives news that hasn't been published yet.

Currency → GDELT Actor Country Code mapping:
    EUR : DEU, FRA, EUN, ITA, ESP, BEL, NLD, AUT, FIN, IRL, PRT, GRC
    USD : USA
    AUD : AUS
    JPY : JPN

Output:
    pipeline_output/gdelt_{TIMEFRAME}/gdelt_{TIMEFRAME}_{CURRENCY}.parquet
    Columns: Weighted_Momentum, Market_Attention, True_Sentiment_Sum, ws_z, ma_z

Usage:
    python phase1_gdelt_aggregator.py
    python phase1_gdelt_aggregator.py --years 2023 2024
    python phase1_gdelt_aggregator.py --years 2019 2020 2021 2022 2023 2024
"""

import argparse
import gc
import glob
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Suppress pandas FutureWarnings from resample alias changes
warnings.filterwarnings("ignore", category=FutureWarning, module="pandas")

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
INPUT_DIR  = BASE_DIR / "gdeltcleaned"

# Default timeframe: e.g. "15min", "1h", "5min", etc.
TIMEFRAME  = "15min"

OUTPUT_DIR = BASE_DIR / "pipeline_output" / f"gdelt_{TIMEFRAME}"

# Currency → set of GDELT Actor Country Codes (ISO 3-letter)
CURRENCY_CODE_MAP: dict[str, set[str]] = {
    "EUR": {"DEU", "FRA", "EUN", "ITA", "ESP", "BEL", "NLD", "AUT", "FIN", "IRL", "PRT", "GRC"},
    "USD": {"USA"},
    "AUD": {"AUS"},
    "JPY": {"JPN"},
    # XAUUSD Base = GLOBAL risk sentiment (computed in Phase 3 as mean of all latents)
}

# Only load columns we need to save memory on multi-GB BQ exports
USECOLS = [
    "event_time_utc",
    "GoldsteinScale",
    "AvgTone",
    "total_mentions",
    "Actor1CountryCode",
    "Actor2CountryCode",
]

CHUNK_SIZE = 150_000  # rows per chunk — tune to available RAM

# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _build_code_to_currency() -> dict[str, str]:
    """Invert CURRENCY_CODE_MAP for O(1) lookup: actor_code → currency."""
    inv: dict[str, str] = {}
    for currency, codes in CURRENCY_CODE_MAP.items():
        for code in codes:
            inv[code] = currency
    return inv


CODE_TO_CURRENCY: dict[str, str] = _build_code_to_currency()


def _parse_event_time(series: pd.Series) -> pd.Series:
    """
    Parse event_time_utc — BigQuery exports include a trailing ' UTC' suffix.
    Returns a timezone-aware UTC DatetimeIndex-compatible Series.
    """
    cleaned = series.astype(str).str.replace(" UTC", "", regex=False)
    return pd.to_datetime(cleaned, utc=True, errors="coerce")


def _clean_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """
    Inline cleaning for a single 150K-row chunk:
      1. Parse timestamps; drop rows with unparseable times
      2. NaN imputation: GoldsteinScale/AvgTone → 0.0, total_mentions → 1.0
      3. Clip to valid ranges
      4. Compute True_Sentiment = AvgTone × GoldsteinScale × total_mentions
    """
    chunk = chunk.copy()

    # --- Timestamp ---
    chunk["event_time_utc"] = _parse_event_time(chunk["event_time_utc"])
    chunk.dropna(subset=["event_time_utc"], inplace=True)
    if chunk.empty:
        return chunk

    # --- NaN fill per specification ---
    chunk["GoldsteinScale"] = chunk["GoldsteinScale"].fillna(0.0).astype(float)
    chunk["AvgTone"]        = chunk["AvgTone"].fillna(0.0).astype(float)
    chunk["total_mentions"] = chunk["total_mentions"].fillna(1.0).astype(float)

    # --- Clip to valid ranges ---
    chunk["AvgTone"]        = chunk["AvgTone"].clip(-10.0, 10.0)
    chunk["GoldsteinScale"] = chunk["GoldsteinScale"].clip(-10.0, 10.0)
    chunk["total_mentions"] = chunk["total_mentions"].clip(1.0, 1000.0)

    # --- Weighted Momentum Synthesis ---
    # True_Sentiment = AvgTone × GoldsteinScale × total_mentions
    chunk["True_Sentiment"] = (
        chunk["AvgTone"] * chunk["GoldsteinScale"] * chunk["total_mentions"]
    )
    return chunk


def _assign_currencies(chunk: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized currency assignment — replaces slow row-by-row apply().

    An event qualifies for a currency if EITHER Actor1 OR Actor2 country
    code maps to it. One event can count toward multiple currencies.

    Strategy:
        1. Map Actor1 → c1 currency using dict.map()   (O(n) vectorized)
        2. Map Actor2 → c2 currency using dict.map()   (O(n) vectorized)
        3. Build separate DataFrames for c1-matches and c2-matches
        4. Concat + drop_duplicates on (event_time_utc, currency)
           so same event only counts once per currency even if both
           Actor1 and Actor2 map to it.

    Returns a long-form DataFrame with a 'currency' column.
    ~50-100× faster than apply() on large GDELT chunks.
    """
    keep_cols = ["event_time_utc", "True_Sentiment", "total_mentions"]

    # Vectorized map: actor code → currency (NaN if not in map)
    c1 = chunk["Actor1CountryCode"].map(CODE_TO_CURRENCY)
    c2 = chunk["Actor2CountryCode"].map(CODE_TO_CURRENCY)

    frames = []

    # Rows where Actor1 maps to a target currency
    mask1 = c1.notna()
    if mask1.any():
        f1 = chunk.loc[mask1, keep_cols].copy()
        f1["currency"] = c1[mask1].values
        frames.append(f1)

    # Rows where Actor2 maps to a target currency
    mask2 = c2.notna()
    if mask2.any():
        f2 = chunk.loc[mask2, keep_cols].copy()
        f2["currency"] = c2[mask2].values
        frames.append(f2)

    if not frames:
        return pd.DataFrame(columns=keep_cols + ["currency"])

    result = pd.concat(frames, ignore_index=True)

    # Deduplicate: same event_time_utc + same currency from both actors
    result.drop_duplicates(
        subset=["event_time_utc", "True_Sentiment", "total_mentions", "currency"],
        inplace=True,
    )
    return result


def _aggregate_timeframe(df_long: pd.DataFrame, timeframe: str) -> dict[str, pd.DataFrame]:
    """
    Resample long-form (event × currency) DataFrame to target timeframe buckets.
    Sums the True_Sentiment and total_mentions numerators separately so they
    can be safely re-aggregated when chunk DataFrames are later merged.

    Returns: dict { currency → DataFrame(True_Sentiment_Sum, total_mentions_Sum) }
    """
    df_long = df_long.set_index("event_time_utc").sort_index()
    results: dict[str, pd.DataFrame] = {}

    for currency, grp in df_long.groupby("currency"):
        resampled_df = grp.resample(timeframe).agg(
            True_Sentiment_Sum=("True_Sentiment", "sum"),
            total_mentions_Sum=("total_mentions", "sum"),
        )
        results[str(currency)] = resampled_df

    return results


def _expanding_z_score(series: pd.Series) -> pd.Series:
    """
    Anti-look-ahead Expanding Z-Score.
    At time t, uses only data from [0 .. t-1] via shift(1).
    This is the critical leakage prevention mechanism.
    """
    mean_ = series.expanding().mean().shift(1)
    std_  = series.expanding().std().shift(1).clip(lower=1e-8)
    z     = (series - mean_) / std_
    return z.fillna(0.0)


def _finalize_currency(frames: list[pd.DataFrame], timeframe: str) -> pd.DataFrame:
    """
    Merge chunk-level aggregations, re-aggregate at target timeframe level,
    compute Weighted_Momentum, then apply Expanding_Z_Score.
    """
    combined = pd.concat(frames).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]

    # Re-sum the raw numerators to handle chunk-boundary overlaps
    resampled = combined.resample(timeframe).sum()

    denom = resampled["total_mentions_Sum"].replace(0, np.nan)
    resampled["Weighted_Momentum"] = (resampled["True_Sentiment_Sum"] / denom).fillna(0.0)
    resampled["Market_Attention"]  = resampled["total_mentions_Sum"]

    # Anti-leakage normalization across full timeline
    resampled["ws_z"] = _expanding_z_score(resampled["Weighted_Momentum"])
    resampled["ma_z"] = _expanding_z_score(resampled["Market_Attention"])

    return resampled[["Weighted_Momentum", "Market_Attention", "True_Sentiment_Sum", "ws_z", "ma_z"]]


# ─────────────────────────────────────────────────────────────────────────────
# Main Processing
# ─────────────────────────────────────────────────────────────────────────────
def process_year(year: int, timeframe: str) -> dict[str, list[pd.DataFrame]]:
    """
    Stream all BQ CSV files for a given year in 150K-row chunks.
    Returns accumulated raw timeframe sums per currency (not yet finalized).
    """
    year_dir = INPUT_DIR / f"{year}"
    files    = sorted(glob.glob(str(year_dir / "*.csv")))

    if not files:
        log.warning(f"  No CSV files found in {year_dir}")
        return {}

    log.info(f"  Year {year}: {len(files)} file(s)")
    accumulator: dict[str, list[pd.DataFrame]] = {c: [] for c in CURRENCY_CODE_MAP}

    for fpath in files:
        log.info(f"    ↳ {Path(fpath).name}")
        chunk_iter = pd.read_csv(
            fpath,
            usecols=USECOLS,
            dtype={
                "GoldsteinScale":    "float32",
                "AvgTone":           "float32",
                "total_mentions":    "float32",
                "Actor1CountryCode": "object",
                "Actor2CountryCode": "object",
            },
            chunksize=CHUNK_SIZE,
        )

        for chunk in chunk_iter:
            chunk = _clean_chunk(chunk)
            if chunk.empty:
                continue

            chunk = _assign_currencies(chunk)
            if chunk.empty:
                continue

            resampled_by_currency = _aggregate_timeframe(chunk, timeframe)
            for currency, hdf in resampled_by_currency.items():
                if currency in accumulator:
                    accumulator[currency].append(hdf)

        gc.collect()

    return accumulator


def run(years: list[int], timeframe: str) -> dict[str, pd.DataFrame]:
    """
    Process all requested years and return finalized per-currency DataFrames.
    Expanding_Z_Score is computed across the full multi-year timeline so
    normalization is consistent and never crosses year boundaries.
    """
    all_frames: dict[str, list[pd.DataFrame]] = {c: [] for c in CURRENCY_CODE_MAP}

    for year in sorted(years):
        log.info(f"\n{'─'*60}")
        log.info(f"  GDELT Year: {year}")
        log.info(f"{'─'*60}")
        year_acc = process_year(year, timeframe)
        for currency, frames in year_acc.items():
            all_frames[currency].extend(frames)

    results: dict[str, pd.DataFrame] = {}
    for currency, frames in all_frames.items():
        if not frames:
            log.warning(f"  No data for {currency}")
            continue
        df = _finalize_currency(frames, timeframe)
        results[currency] = df
        log.info(
            f"  ✓ {currency}: {len(df):,} {timeframe} rows | "
            f"{df.index[0].date()} → {df.index[-1].date()}"
        )

    return results


def save(results: dict[str, pd.DataFrame], output_dir: Path, timeframe: str) -> None:
    """Write per-currency parquet files to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for currency, df in results.items():
        out = output_dir / f"gdelt_{timeframe}_{currency}.parquet"
        df.to_parquet(out)
        log.info(f"  Saved → {out}  ({len(df):,} rows)")


def main():
    parser = argparse.ArgumentParser(description="Phase 1: GDELT Sentiment Aggregator")
    parser.add_argument(
        "--years", nargs="+", type=int,
        default=[2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025],
        help="Years to process (e.g. --years 2023 2024)",
    )
    parser.add_argument(
        "--timeframe", type=str, default=TIMEFRAME,
        help="Aggregation timeframe (e.g., 15min, 1h, 5min) (default: 15min)",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory (default: pipeline_output/gdelt_<timeframe>/)",
    )
    args = parser.parse_args()

    timeframe = args.timeframe
    output_dir = Path(args.output_dir) if args.output_dir else BASE_DIR / "pipeline_output" / f"gdelt_{timeframe}"

    log.info("=" * 60)
    log.info(f"  Phase 1: GDELT {timeframe} Sentiment Aggregator")
    log.info("=" * 60)
    log.info(f"  Years     : {args.years}")
    log.info(f"  Timeframe : {timeframe}")
    log.info(f"  Input dir : {INPUT_DIR}")
    log.info(f"  Output    : {output_dir}")
    log.info(f"  Formula   : True_Sentiment = AvgTone × GoldsteinScale × total_mentions")
    log.info(f"  NaN fill  : GoldsteinScale/AvgTone→0, total_mentions→1")
    log.info(f"  Bias guard: Expanding_Z_Score with shift(1)")

    results = run(args.years, timeframe)
    if not results:
        log.error("No data produced. Check INPUT_DIR path and year arguments.")
        return

    save(results, output_dir, timeframe)
    log.info("\nPhase 1 complete → Run: python phase2_lstm_encoder.py")


if __name__ == "__main__":
    main()
