# Minimal MLOps Trading Signal Batch Pipeline

A robust, deterministic batch-processing pipeline built in Python to compute rolling financial indicator data and generate execution signal telemetry. Designed with full observability, error containment frameworks, and containerized deployment parity.

---

## Local Development Setup

### 1. Installation
Ensure you have Python 3.9+ installed locally. Install the pipeline dependencies using `pip`:
```bash
pip install -r requirements.txt
```

### 2. Execution Run
Execute the processing engine dynamically by passing the required command-line interfaces:
```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

---

## Containerized Deployment (Docker)

To evaluate the pipeline inside an isolated environment, use the standard building commands:

### 1. Build the Docker Image
```bash
docker build -t mlops-task .
```

### 2. Run the Container Asset
```bash
docker run --rm mlops-task
```

---

## Example Expected Output (`metrics.json`)

On a successful production run, the engine outputs the following structured machine-readable payload:

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 55,
  "seed": 42,
  "status": "success"
}
```