"""
phase0_ff_processor.py
======================
Phase 0 (Pre-pipeline): Forex Factory Economic Calendar Processor

Reads ForexFactory{YYYY}.xlsx files and produces a clean, UTC-aligned
parquet with Surprise_Factor and Expanding_Z_Score normalization per
currency — ready to be merged into the Phase 3 enriched price data.

Input Format (raw xlsx):
    Col 0 : Date       — "MonJan 1" format, NaN propagated → forward-fill
    Col 1 : Time       — "HH:MM:SS" or "All Day" string
    Col 2 : Currency   — e.g. "USD", "EUR", "AUD", "JPY"
    Col 3 : Impact     — icon-based (NaN in xlsx) → NOT USED
    Col 4 : Event Name — free text e.g. "NFP", "CPI m/m"
    Col 7 : Actual     — float or mixed string ("15.3K", "1.2%")
    Col 8 : Forecast   — same mixed format
    Col 9 : Previous   — same mixed format

Processing Steps:
    1. Forward-fill Date column; parse to UTC datetime
    2. Filter to target currencies: EUR, USD, AUD, JPY
    3. Filter to events with Actual (real release) only
    4. Parse Actual / Forecast / Previous → float via unit normalization
       (K → ×1000, M → ×1,000,000, % strip, etc.)
    5. Compute Surprise_Factor = Actual - Forecast (NaN if no forecast)
    6. Compute Impact_Score = |Surprise_Factor| (absolute surprise magnitude)
    7. Compute has_high_impact flag based on known high-impact event keywords
    8. Expanding_Z_Score(shift=1) on Surprise_Factor per currency → sf_z
    9. Output: per-currency UTC 1H-aligned event records

Output:
    pipeline_output/ff_events/ff_events_all.parquet
        Columns: datetime_utc (index), currency, event_name,
                 Actual, Forecast, Previous, Surprise_Factor,
                 Impact_Score, has_high_impact, sf_z

    pipeline_output/ff_events/ff_surprise_1h_{CURRENCY}.parquet
        Columns: Surprise_Factor_max, Impact_Score_sum, has_high_impact,
                 event_count, sf_z (per 1H bucket, per currency)

Usage:
    python phase0_ff_processor.py
    python phase0_ff_processor.py --years 2019 2020 2021 2022 2023 2024
    python phase0_ff_processor.py --years 2024 --ff-dir ./ForexFactory
"""

import argparse
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BASE_DIR   = Path(__file__).parent
FF_DIR     = BASE_DIR / "cleaned_forex"   # forex_factory_{YYYY}.csv
OUTPUT_DIR = BASE_DIR / "pipeline_output" / "ff_events"

# Pre-clip Surprise_Factor before z-score (raw data has extreme outliers: ±1e12)
# Any |SF| > 1e6 is clearly a data artifact (parsing bug, unit mismatch, etc.)
SF_CLIP_THRESHOLD = 1e6

# Target currencies for our pairs (EUR/USD/AUD/JPY)
TARGET_CURRENCIES = {"EUR", "USD", "AUD", "JPY"}

# High-impact event keywords (used to set has_high_impact flag)
# These events are known market movers regardless of Impact column availability
HIGH_IMPACT_KEYWORDS = [
    "nfp", "non-farm", "cpi", "gdp", "fomc", "fed", "interest rate",
    "employment change", "unemployment", "retail sales", "pmi",
    "rba", "boj", "ecb", "boe", "rbnz", "inflation", "pce",
    "payroll", "trade balance", "current account", "ism",
    "consumer confidence", "durable goods", "aud", "jpy",
]

# Month name map for parsing "MonJan 1" → "Jan 1"
DAY_PREFIX_RE = re.compile(r"^(Mon|Tue|Wed|Thu|Fri|Sat|Sun)", re.IGNORECASE)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _parse_value(val) -> float | None:
    """
    Parse mixed Forex Factory Actual/Forecast/Previous values to float.

    Handles:
        "15.3K"   → 15300.0
        "1.2M"    → 1200000.0
        "-0.5%"   → -0.5          (keep as %)
        "0.043"   → 0.043
        "<0.1%"   → 0.1
        "15.3K"   → 15300.0
        NaN       → None
    """
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).strip().replace(",", "")
    # Remove comparison operators
    s = re.sub(r"^[<>≤≥~±]", "", s).strip()
    # Remove % sign (keep numeric value)
    s = s.replace("%", "").strip()
    # Handle K / M / B suffixes
    multiplier = 1.0
    if s.endswith("B") or s.endswith("b"):
        multiplier = 1e9
        s = s[:-1]
    elif s.endswith("M") or s.endswith("m"):
        multiplier = 1e6
        s = s[:-1]
    elif s.endswith("K") or s.endswith("k"):
        multiplier = 1e3
        s = s[:-1]
    try:
        return float(s) * multiplier
    except ValueError:
        return None


def _parse_date_cell(raw_date: str, year: int) -> pd.Timestamp | None:
    """
    Parse Forex Factory date cell like "MonJan 1" → Timestamp(year-01-01 UTC).
    The year is not in the cell so we inject it from the file name.
    """
    raw_date = str(raw_date).strip()
    # Remove leading day-of-week prefix (Mon/Tue/etc.)
    cleaned = DAY_PREFIX_RE.sub("", raw_date).strip()
    try:
        ts = pd.to_datetime(f"{cleaned} {year}", format="%b %d %Y", utc=True)
        return ts
    except Exception:
        return None


def _parse_time(time_val, date_ts: pd.Timestamp) -> pd.Timestamp:
    """
    Combine a parsed date with a time string "HH:MM:SS" or "All Day".
    "All Day" events → assigned to 00:00 UTC of that date.
    """
    if pd.isna(time_val) or str(time_val).strip().lower() in {"all day", "nan", ""}:
        return date_ts  # 00:00 UTC
    time_str = str(time_val).strip()
    try:
        h, m, s = (int(x) for x in time_str.split(":")[:3])
        return date_ts + pd.Timedelta(hours=h, minutes=m, seconds=s)
    except Exception:
        return date_ts


def _is_high_impact(event_name: str) -> int:
    """Return 1 if event name matches a known high-impact keyword."""
    name_lower = str(event_name).lower()
    return int(any(kw in name_lower for kw in HIGH_IMPACT_KEYWORDS))


def _expanding_z_score(series: pd.Series) -> pd.Series:
    """Anti-leakage Expanding Z-Score with shift(1)."""
    mean_ = series.expanding().mean().shift(1)
    std_  = series.expanding().std().shift(1).clip(lower=1e-8)
    return ((series - mean_) / std_).fillna(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# File Processing
# ─────────────────────────────────────────────────────────────────────────────
def _load_one_file(path: Path) -> pd.DataFrame:
    """
    Load and clean a single cleaned_forex/forex_factory_{YYYY}.csv file.

    CSV columns (pre-cleaned):
        DateTime_UTC, Currency, Impact, Event, Actual, Forecast,
        Previous, is_all_day, is_tentative, Surprise_Factor

    Returns a clean DataFrame with columns:
        datetime_utc, currency, event_name,
        Surprise_Factor, Impact_Score, has_high_impact

    Clipping:
        Surprise_Factor is clipped to [-1e6, +1e6] before aggregation.
        Raw data contains extreme artifacts (e.g. -1.53T, +1.43T) caused
        by unit mismatches (NZD Natural Gas: -26B parsed as -26,000,000,000).
        These corrupt Expanding_Z_Score and must be removed at source.
    """
    raw = pd.read_csv(path, parse_dates=["DateTime_UTC"])

    # Standardize column names
    raw = raw.rename(columns={
        "DateTime_UTC": "datetime_utc",
        "Currency":     "currency",
        "Event":        "event_name",
    })

    # Ensure UTC timezone
    if raw["datetime_utc"].dt.tz is None:
        raw["datetime_utc"] = raw["datetime_utc"].dt.tz_localize("UTC")
    else:
        raw["datetime_utc"] = raw["datetime_utc"].dt.tz_convert("UTC")

    # Filter: target currencies only
    raw = raw[raw["currency"].isin(TARGET_CURRENCIES)].copy()
    raw = raw[raw["event_name"].notna()].copy()

    # Surprise_Factor is already computed — just clean it
    raw["Surprise_Factor"] = pd.to_numeric(raw["Surprise_Factor"], errors="coerce").fillna(0.0)

    # ── Pre-clip: remove extreme artifacts before z-score ────────────────────
    # Observed: min=-1.53T, max=+1.43T (unit parsing artifacts in raw CSV)
    n_extreme = (raw["Surprise_Factor"].abs() > SF_CLIP_THRESHOLD).sum()
    if n_extreme > 0:
        log.warning(
            f"    {path.name}: {n_extreme} rows |SF|>{SF_CLIP_THRESHOLD:.0e} — clipping"
        )
    raw["Surprise_Factor"] = raw["Surprise_Factor"].clip(-SF_CLIP_THRESHOLD, SF_CLIP_THRESHOLD)

    # Impact Score = |Surprise_Factor| (after clipping)
    raw["Impact_Score"]    = raw["Surprise_Factor"].abs()
    raw["has_high_impact"] = raw["event_name"].apply(_is_high_impact)

    # Rows with zero Surprise_Factor are valid (e.g. Bank Holidays, tentative)
    # — keep all rows for complete 1H bucket coverage
    result = raw[["datetime_utc", "currency", "event_name",
                  "Surprise_Factor", "Impact_Score", "has_high_impact"]].copy()

    log.info(
        f"    {path.name}: {len(result):,} events "
        f"| currencies: {result['currency'].value_counts().to_dict()}"
    )
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 1H Aggregation per Currency
# ─────────────────────────────────────────────────────────────────────────────
def _aggregate_1h_per_currency(df_all: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Aggregate Forex Factory events to 1H buckets per currency.

    Per 1H bucket:
        Surprise_Factor_max : max absolute surprise in that hour
        Surprise_Factor_sum : sum of all surprises (directional)
        Impact_Score_sum    : sum of |surprise| values
        has_high_impact     : 1 if any event in bucket is high-impact
        event_count         : number of events released this hour
        sf_z                : Expanding_Z_Score of Surprise_Factor_sum (shift=1)

    This aggregation preserves the time of RELEASE, so the T-1 merge_asof
    in Phase 3 correctly assigns each event to the next available candle.
    """
    df_all = df_all.set_index("datetime_utc").sort_index()
    results: dict[str, pd.DataFrame] = {}

    for currency, grp in df_all.groupby("currency"):
        hourly = grp.resample("1H").agg(
            Surprise_Factor_max=("Surprise_Factor", lambda x: x.abs().max()),
            Surprise_Factor_sum=("Surprise_Factor", "sum"),
            Impact_Score_sum=("Impact_Score", "sum"),
            has_high_impact=("has_high_impact", "max"),
            event_count=("event_name", "count"),
        ).fillna(0.0)

        # Anti-leakage normalization of Surprise_Factor
        hourly["sf_z"] = _expanding_z_score(hourly["Surprise_Factor_sum"])

        results[str(currency)] = hourly
        log.info(
            f"  ✓ {currency}: {len(hourly):,} 1H buckets "
            f"| {hourly.index[0].date()} → {hourly.index[-1].date()}"
        )

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Main Pipeline
# ─────────────────────────────────────────────────────────────────────────────
def run(years: list[int], ff_dir: Path) -> dict[str, pd.DataFrame]:
    """
    Process all cleaned_forex/forex_factory_{YYYY}.csv files for the requested years.

    Returns:
        Dict { currency → 1H aggregated DataFrame }
    """
    all_events: list[pd.DataFrame] = []

    for year in sorted(years):
        path = ff_dir / f"forex_factory_{year}.csv"
        if not path.exists():
            log.warning(f"  File not found: {path} — skipping")
            continue
        log.info(f"\n{'─'*55}")
        log.info(f"  Forex Factory Year: {year}")
        log.info(f"{'─'*55}")
        df = _load_one_file(path)
        if not df.empty:
            all_events.append(df)

    if not all_events:
        log.error("No Forex Factory data loaded! Check cleaned_forex/ directory.")
        return {}

    df_all = pd.concat(all_events).sort_values("datetime_utc").reset_index(drop=True)
    log.info(f"\n  Total events (all years): {len(df_all):,}")
    log.info(f"  Date range: {df_all['datetime_utc'].min().date()} → {df_all['datetime_utc'].max().date()}")

    return _aggregate_1h_per_currency(df_all)


def save(
    raw_all: list[pd.DataFrame],
    hourly: dict[str, pd.DataFrame],
    output_dir: Path,
) -> None:
    """Save raw events parquet and per-currency 1H parquets."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save combined raw events
    if raw_all:
        df_raw = pd.concat(raw_all).sort_values("datetime_utc").reset_index(drop=True)
        raw_path = output_dir / "ff_events_all.parquet"
        df_raw.to_parquet(raw_path, index=False)
        log.info(f"  Saved raw events → {raw_path}  ({len(df_raw):,} rows)")

    # Save per-currency 1H parquets
    for currency, df in hourly.items():
        out = output_dir / f"ff_surprise_1h_{currency}.parquet"
        df.to_parquet(out)
        log.info(f"  Saved → {out}  ({len(df):,} rows)")


def main():
    parser = argparse.ArgumentParser(description="Phase 0: Forex Factory Event Processor (CSV mode)")
    parser.add_argument(
        "--years", nargs="+", type=int,
        default=[2019, 2020, 2021, 2022, 2023, 2024],
        help="Years to process (e.g. --years 2022 2023 2024)",
    )
    parser.add_argument(
        "--ff-dir", type=str, default=str(FF_DIR),
        help="Directory containing forex_factory_{YYYY}.csv files (default: cleaned_forex/)",
    )
    parser.add_argument(
        "--output-dir", type=str, default=str(OUTPUT_DIR),
    )
    args = parser.parse_args()

    ff_dir     = Path(args.ff_dir)
    output_dir = Path(args.output_dir)

    log.info("=" * 55)
    log.info("  Phase 0: Forex Factory Event Processor (CSV)")
    log.info("=" * 55)
    log.info(f"  Input dir   : {ff_dir}")
    log.info(f"  Years       : {args.years}")
    log.info(f"  Currencies  : {sorted(TARGET_CURRENCIES)}")
    log.info(f"  SF clip     : ±{SF_CLIP_THRESHOLD:.0e}  (removes artifacts like ±1T)")
    log.info(f"  Normalizer  : Expanding_Z_Score(shift=1) per currency")

    all_events: list[pd.DataFrame] = []
    for year in sorted(args.years):
        path = ff_dir / f"forex_factory_{year}.csv"
        if path.exists():
            df = _load_one_file(path)
            if not df.empty:
                all_events.append(df)

    if not all_events:
        log.error(f"No CSV data loaded from {ff_dir}")
        log.error("Expected: forex_factory_2022.csv, forex_factory_2023.csv, ...")
        return

    df_all = pd.concat(all_events).sort_values("datetime_utc").reset_index(drop=True)
    hourly = _aggregate_1h_per_currency(df_all)

    save(all_events, hourly, output_dir)
    log.info("\nPhase 0 complete → Run: python run_pipeline.py --only-phases 1 2")


if __name__ == "__main__":
    main()
