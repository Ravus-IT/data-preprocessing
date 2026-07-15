source /home/elio/my_workspace/envs/ravuslawenv/bin/activate

# ═══════════════════════════════════════════════════════
#  Pipeline Run Order (must run in sequence)
# ═══════════════════════════════════════════════════════

# Phase 0: Forex Factory (DONE - ff_events/*.parquet ready)
python run_pipeline.py --only-phases 0

# Phase 1: GDELT 1H Aggregator (DONE - gdelt_1h/*.parquet ready)
p# 2. Run GDELT aggregation (Examples):
# Run with 15min (default):
python phase1_gdelt_aggregator.py
python phase1_gdelt_aggregator.py --years 2023 2024
# Run with 5min:
python phase1_gdelt_aggregator.py --timeframe 5min --years 2023 2024
# Run with 1h:
python phase1_gdelt_aggregator.py --timeframe 1h --years 2023 2024

# Phase 2: LSTM Sentiment Encoder  <-- NEXT STEP
# Requires: pipeline_output/gdelt_1h/*.parquet (Phase 1)
# Output  : pipeline_output/lstm_latents/*.parquet
#           pipeline_output/lstm_weights/*.pt
python run_pipeline.py --only-phases 2                    # full (20 epochs)
python run_pipeline.py --only-phases 2 --epochs 5         # quick test

# Phase 4: TFT Dataset Builder
python phase3_4_builder.py --price-dir resampled_fx --train-months 108 --train-start 2015-01-01 --test-months 12 --pairs EURUSD

# ═══════════════════════════════════════════════════════
#  Full Production Run (all phases)
# ═══════════════════════════════════════════════════════
python run_pipeline.py --years 2019 2020 2021 2022 2023 2024 \
    --pairs EURUSD AUDUSD USDJPY --epochs 30

# Re-run Phase 3+4 only (skip 0,1,2 if already computed)
python run_pipeline.py --skip-phases 0 1 2 --pairs EURUSD AUDUSD USDJPY

# ═══════════════════════════════════════════════════════
#  Check output files
# ═══════════════════════════════════════════════════════
# find pipeline_output -name "*.parquet" | sort