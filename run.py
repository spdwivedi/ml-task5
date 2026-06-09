import argparse
import io
import json
import logging
import os
import sys
import time
import traceback
import numpy as np
import pandas as pd
import yaml

def parse_arguments():
    """Parses command line arguments dynamically."""
    parser = argparse.ArgumentParser(description="MLOps Batch Processing Pipeline")
    parser.add_code = False  # Avoid conflict with builtins
    parser.add_argument("--input", required=True, help="Path to input data.csv")
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    parser.add_argument("--output", required=True, help="Path to output metrics.json")
    parser.add_argument("--log-file", required=True, help="Path to output run.log")
    return parser.parse_args()

def setup_logging(log_file_path):
    """Configures the logging framework to write to a specific file."""
    logging.basicConfig(
        filename=log_file_path,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

def write_error_metrics(output_path, version, error_message):
    """Writes the mandated machine-readable error JSON structure to disk."""
    error_payload = {
        "version": version,
        "status": "error",
        "error_message": str(error_message)
    }
    with open(output_path, "w") as f:
        json.dump(error_payload, f, indent=2)
    # Also print to stdout as requested by the Docker spec
    print(json.dumps(error_payload, indent=2))

def main():
    start_time = time.perf_counter()
    args = parse_arguments()
    setup_logging(args.log_file)
    
    # Track version fallbacks in case configuration loading itself fails
    pipeline_version = "unknown"
    
    logging.info("Job started.")
    
    try:
        # ==========================================
        # STEP 1: LOAD & VALIDATE CONFIG
        # ==========================================
        logging.info(f"Loading config from: {args.config}")
        if not os.path.exists(args.config):
            raise FileNotFoundError(f"Config file not found at {args.config}")
            
        with open(args.config, "r") as f:
            try:
                config = yaml.safe_load(f)
            except yaml.YAMLError as ye:
                raise ValueError(f"Invalid YAML formatting: {ye}")

        # Validate fields
        required_fields = ["seed", "window", "version"]
        for field in required_fields:
            if field not in config:
                raise KeyError(f"Missing required config field: '{field}'")
        
        pipeline_version = str(config["version"])
        seed = int(config["seed"])
        window = int(config["window"])
        
        logging.info(f"Config loaded + validated. Version: {pipeline_version}, Seed: {seed}, Window: {window}")
        
        # Enforce determinism
        np.random.seed(seed)
        logging.info(f"Deterministic random seed set to {seed}")

        # ==========================================
        # STEP 2: LOAD & VALIDATE DATASET
        # ==========================================
        logging.info(f"Loading dataset from: {args.input}")
        
        # 1. Physical file checks
        if not os.path.exists(args.input):
            raise FileNotFoundError(f"Input data file not found at: {args.input}")
            
        if os.path.getsize(args.input) == 0:
            raise ValueError("Input data file is completely empty (0 bytes).")
            
        # 2. Parse CSV safely while clearing line-wrapped quotes dynamically
        try:
            with open(args.input, "r", encoding="utf-8") as f:
                # Read lines, strip leading/trailing whitespace, and remove literal surrounding double quotes
                cleaned_lines = [line.strip().strip('"') for line in f if line.strip()]
            
            # Reconstruct the cleaned CSV text string in memory
            cleaned_csv_data = "\n".join(cleaned_lines)
            
            # Feed the clean text stream directly into pandas
            df = pd.read_csv(io.StringIO(cleaned_csv_data))
        except Exception as ce:
            raise ValueError(f"Invalid CSV structure or parsing failure: {ce}")
            
        if df.empty:
            raise ValueError("Input dataset parsed successfully but contains 0 rows.")
            
        # Clean up column names by stripping accidental hidden spaces
        df.columns = df.columns.str.strip()
        
        # 3. Structural column checks
        if "close" not in df.columns:
            found_cols = df.columns.tolist()
            logging.error(f"Column validation failed. Columns found in file: {found_cols}")
            raise KeyError(
                f"Critical column missing: Dataset does not contain a 'close' column. "
                f"Columns detected by parser: {found_cols}"
            )
            
        # 4. Data integrity formatting
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        if df["close"].isnull().all():
            raise ValueError("The 'close' column contains no valid numerical data points.")
            
        rows_processed = len(df)
        logging.info(f"Dataset successfully validated. Rows loaded: {rows_processed}")

        # ==========================================
        # STEP 3 & 4: PROCESSING (ROLLING MEAN & SIGNAL)
        # ==========================================
        logging.info(f"Calculating rolling mean with window size = {window}")
        df["rolling_mean"] = df["close"].rolling(window=window).mean()
        
        logging.info("Generating vectorized execution signals (close > rolling_mean)")
        df["signal"] = (df["close"] > df["rolling_mean"]).astype(int)
        
        # Handle the edge case: Exclude initial NaN buffer windows from metric aggregation
        valid_signals = df["signal"].iloc[window - 1 :]
        
        if valid_signals.empty:
            signal_rate = 0.0
            logging.warning("No valid signal window records available for computation.")
        else:
            signal_rate = round(float(valid_signals.mean()), 4)
            
        logging.info(f"Processing complete. Derived Signal Rate: {signal_rate}")

        # ==========================================
        # STEP 5: SUCCESS METRICS EXPORT
        # ==========================================
        # Halt timing exactly as operational logic finishes
        execution_latency = int((time.perf_counter() - start_time) * 1000)
        
        success_payload = {
            "version": pipeline_version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": execution_latency,
            "seed": seed,
            "status": "success"
        }
        
        # Write JSON to the specified dynamic path
        with open(args.output, "w") as f:
            json.dump(success_payload, f, indent=2)
            
        # Print directly to stdout for Docker capture workflows
        print(json.dumps(success_payload, indent=2))
        
        logging.info(f"Job completed successfully. System status saved to {args.output}")
        sys.exit(0)

    except Exception as e:
        # Capture full execution traceback for debugging
        error_msg = str(e)
        logging.error(f"Execution failed: {error_msg}")
        logging.error(traceback.format_exc())
        
        # Safe structural fallback write
        write_error_metrics(args.output, pipeline_version, error_msg)
        sys.exit(1)

if __name__ == "__main__":
    main()