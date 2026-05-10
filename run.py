"""
run.py - Main pipeline script for the MLOps batch job.
Reads OHLCV stock data, computes rolling mean on close price,
generates a binary signal, and saves metrics + logs.
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

# ──────────────LOGGING SETUP────────────────────────────────
def setup_logging(log_file):
    # create a logger with a name so we can reuse it anywhere
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    # format: timestamp | level | message
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # write everything to the log file
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # also print INFO and above to terminal so we can see whats happening
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger


# ──────────────────WRITE METRICS JSON────────────────────────────
def write_metrics(output_path, payload):
    # always write metrics even if something fails - required by the spec
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)

# 1.──────────────────────LOAD AND VALIDATE CONFIG────────────────────────
def load_config(config_path, logger):
    cfg_file = Path(config_path)

    # checking the file actually exists first
    if not cfg_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(cfg_file, "r") as f:
        config = yaml.safe_load(f)

    # yaml.safe_load returns None if the file is empty
    if not isinstance(config, dict):
        raise ValueError("Config file is empty or not valid YAML.")

    # making sure all required keys are there
    required = ["seed", "window", "version"]
    missing = [k for k in required if k not in config]
    if missing:
        raise ValueError(f"Config is missing these fields: {missing}")

    # basic type checks - seed and window must be ints, version must be string
    if not isinstance(config["seed"], int):
        raise ValueError(f"'seed' must be an integer, got: {type(config['seed'])}")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got: {config['window']}")
    if not isinstance(config["version"], str):
        raise ValueError(f"'version' must be a string, got: {type(config['version'])}")

    logger.info(f"Config loaded — seed={config['seed']}, window={config['window']}, version={config['version']}")
    return config


# 2. ────────────────── LOAD AND VALIDATE DATASET ────────────────────────────
def load_dataset(input_path, logger):
    input_file = Path(input_path)

    # file must exist
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # file must not be completely empty
    if input_file.stat().st_size == 0:
        raise ValueError(f"Input file is empty: {input_path}")

    # trying read it as csv - catch any parse errors
    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        raise ValueError(f"Could not parse CSV file: {e}")

    # checking if file is empty/ 0 rows
    if df.empty:
        raise ValueError("Dataset has no rows after loading.")

    # we only need 'close' column for calculations
    if "close" not in df.columns:
        raise ValueError(f"'close' column not found. Got columns: {list(df.columns)}")
    
    # making sure close column isnt all nulls
    if df["close"].isnull().all():
        raise ValueError("'close' column has only null values, cant compute anything.")

    logger.info(f"Dataset loaded — {len(df)} rows, columns: {list(df.columns)}")
    return df


# 3.───────────────── COMPUTE ROLLING MEAN ─────────────────────────────
def compute_rolling_mean(df, window, logger):
    # rolling mean on the close price using the window from config
    # min_periods=window means we only compute when we have enough rows
    # so the first (window-1) rows will be NaN - we exclude those from signal
    rolling_mean = df["close"].rolling(window=window, min_periods=window).mean()

    nan_count = rolling_mean.isna().sum()
    logger.info(f"Rolling mean computed — window={window}, NaN rows (excluded from signal)={nan_count}")

    return rolling_mean

# ──────────────GENERATE BINARY SIGNAL────────────────────────────────
def compute_signal(df, rolling_mean, logger):
    # signal = 1 if close is above rolling mean, else 0
    # rows where rolling mean is NaN stay as NaN (excluded)
    signal = pd.Series(np.nan, index=df.index)

    valid_mask = rolling_mean.notna()
    signal[valid_mask] = (df.loc[valid_mask, "close"] > rolling_mean[valid_mask]).astype(int)

    valid_count = valid_mask.sum()
    ones = int(signal[valid_mask].sum())
    zeros = int(valid_count - ones)

    logger.info(f"Signal generated — valid rows={valid_count}, signal=1 count={ones}, signal=0 count={zeros}")
    return signal


# ───────────────ARGUMENT PARSING───────────────────────────────
def parse_args():
    # no hardcoded paths - everything comes from CLI arguments
    parser = argparse.ArgumentParser(description="MLOps Batch Pipeline — Rolling Mean Signal")
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path to output metrics JSON file")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path to log file")
    return parser.parse_args()


# ─────────────────MAIN─────────────────────────────
def main():
    args = parse_args()
    start_time = time.time()

    logger = setup_logging(args.log_file)
    logger.info("=" * 60)
    logger.info("MLOps Pipeline Job Started")
    logger.info(f"Input:   {args.input}")
    logger.info(f"Config:  {args.config}")
    logger.info(f"Output:  {args.output}")
    logger.info(f"Log:     {args.log_file}")
    logger.info("=" * 60)

    # we track version separately so we can include it in error output too
    version = "unknown"

    try:
        #step 1: config
        logger.info("Step 1/4 — Loading and validating config...")
        config = load_config(args.config, logger)
        version = config["version"]

        #seting the random seed so results are reproducible
        np.random.seed(config["seed"])
        logger.info(f"Random seed set: {config['seed']}")

        #step 2: dataset
        logger.info("Step 2/4 — Loading and validating dataset...")
        df = load_dataset(args.input, logger)

        #step 3: rolling mean
        logger.info("Step 3/4 — Computing rolling mean...")
        rolling_mean = compute_rolling_mean(df, config["window"], logger)

        #step 4: signal
        logger.info("Step 4/4 — Generating binary signal...")
        signal = compute_signal(df, rolling_mean, logger)

        #calculating final metrics using only valid/non-NaN rows
        valid_mask = rolling_mean.notna()
        rows_processed = int(valid_mask.sum())
        signal_rate = float(signal[valid_mask].mean())
        latency_ms = int((time.time() - start_time) * 1000)

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": config["seed"],
            "status": "success"
        }

        write_metrics(args.output, metrics)

        #log the summary so its easy to spot in the log file
        logger.info("-" * 60)
        logger.info("Metrics Summary:")
        logger.info(f"  rows_processed : {rows_processed}")
        logger.info(f"  signal_rate    : {signal_rate:.4f}")
        logger.info(f"  latency_ms     : {latency_ms}")
        logger.info(f"  seed           : {config['seed']}")
        logger.info(f"  status         : success")
        logger.info("-" * 60)
        logger.info("Job completed successfully.")
        logger.info("=" * 60)

        # printing final json to stdout (required for docker run output)
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as e:
        # something went wrong - still write metrics.json with error info
        latency_ms = int((time.time() - start_time) * 1000)
        error_message = str(e)

        logger.error(f"Pipeline failed: {error_message}")
        logger.info("=" * 60)

        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": error_message
        }

        try:
            write_metrics(args.output, error_metrics)
            logger.error(f"Error metrics written to {args.output}")
        except Exception as write_err:
            logger.error(f"Could not write error metrics: {write_err}")

        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()