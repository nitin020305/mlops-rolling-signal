# MLOps Batch Pipeline — Rolling Mean Signal

A simple batch pipeline that loads OHLCV stock data, computes a rolling mean on the `close` price, generates a binary trading signal, and outputs structured metrics + logs.

---

## Project Structure

```
mlops-task/
├── run.py            # main pipeline script
├── config.yaml       # job config (seed, window, version)
├── data.csv          # input OHLCV dataset (10,000 rows)
├── requirements.txt  # python dependencies
├── Dockerfile        # docker build config
├── README.md         # this file
├── metrics.json      # sample output from a successful run
└── run.log           # sample log from a successful run
```

---

## Local Run Instructions

### Requirements
- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the pipeline

```bash
python run.py \
  --input data.csv \
  --config config.yaml \
  --output metrics.json \
  --log-file run.log
```

After running, check:
- `metrics.json` — structured metrics output
- `run.log` — step-by-step execution log

---

## Docker Build & Run

### Build

```bash
docker build -t mlops-task .
```

### Run

```bash
docker run --rm mlops-task
```

The container runs the full pipeline, prints `metrics.json` to stdout, and exits with code `0` on success or non-zero on failure.

---

## Configuration (`config.yaml`)

| Field     | Type   | Description                      |
|-----------|--------|----------------------------------|
| `seed`    | int    | Random seed for reproducibility  |
| `window`  | int    | Rolling mean window size         |
| `version` | string | Pipeline version tag             |

```yaml
seed: 42
window: 5
version: "v1"
```

---

## Signal Logic

- Compute rolling mean on `close` using the configured `window`
- First `window - 1` rows produce NaN and are excluded from signal computation
- `signal = 1` if `close > rolling_mean`, else `signal = 0`
- `signal_rate = mean(signal)` over all valid rows

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 28,
  "seed": 42,
  "status": "success"
}
```

> Note: `rows_processed` is 9996 (not 10000) because the first 4 rows (`window - 1`) are excluded since their rolling mean is NaN.

---

## Error Output

If the pipeline fails for any reason, `metrics.json` will contain:

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

Metrics are always written — even on failure.

---

## Validation Handled

- Missing input file
- Empty CSV file
- Invalid CSV format
- Missing `close` column
- Missing or malformed config fields
- Invalid field types in config