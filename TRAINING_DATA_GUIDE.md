# TRAINING YOUR GNN WITH REAL DATA

Complete workflow for going from synthetic/Jaeger data to production-quality training datasets.

---

## QUICK START (Using Your Existing Jaeger Data)

### Step 1: Export Traces from Jaeger to CSV
```bash
python export_traces.py
```

**Output:** `traces_dataset.csv` (all spans from Jaeger)

**What it does:**
- Queries Jaeger API for all services
- Extracts: service name, span duration, errors, trace ID
- Stores in CSV format for pandas processing

### Step 2: Clean & Filter Data
```bash
python preprocess_traces.py
```

**Outputs:**
- `train_dataset.csv` - 80% of cleaned data (use for training)
- `test_dataset.csv` - 20% of cleaned data (use for validation)

**What it does:**
- Removes invalid/corrupted records
- Removes outliers (durations > 10 seconds)
- Detects anomalous traces (error rate 3x baseline)
- Splits into train/test (no data leakage)
- Auto-augments if dataset < 1000 rows

### Step 3: Train GNN on Your Data
```bash
python train_gnn_from_csv.py train_dataset.csv
```

**Outputs:**
- `trained_gnn_model.pt` - Model weights + metadata
- `trained_gnn_model_baseline.pkl` - Normal baseline statistics

**What it does:**
- Loads CSV traces
- Extracts per-service features (latency, error rate, span count)
- Trains 100 epochs with Adam optimizer
- Tests on GPU if available

---

## GENERATE REALISTIC SYNTHETIC DATA

If you want MORE diverse training data, generate realistic patterns:

```python
from DATASETS_GUIDE import generate_realistic_traces
from preprocess_traces import create_train_test_split

# Generate 10,000 realistic traces with patterns
df = generate_realistic_traces(num_traces=10000, output_file="synthetic_realistic.csv")

# Split into train/test
train_df, test_df = create_train_test_split(df, train_ratio=0.8)

# Train
python train_gnn_from_csv.py synthetic_realistic.csv
```

**Generated patterns:**
- Time-of-day variations (busier during 9-17)
- Service dependency cascades (if payment fails, order fails)
- Anomaly spikes (5% of traces have 2x+ latency)
- Realistic error rates (0.5-5% typically)
- Gradual degradation patterns

---

## USE PUBLIC DATASETS

### Option A: Alibaba Microservices Dataset

1. **Download from GitHub:**
   ```bash
   git clone https://github.com/alibaba/clusterdata.git
   cd clusterdata/microservice
   # Follow their README for dataset format
   ```

2. **Convert to Jaeger format:**
   ```python
   import json
   import pandas as pd
   
   # Load Alibaba data
   with open("alibaba_traces.json") as f:
       alibaba_data = json.load(f)
   
   # Convert to our CSV format
   rows = []
   for trace in alibaba_data['traces']:
       for service, metrics in trace['services'].items():
           rows.append({
               'trace_id': trace['trace_id'],
               'service': service,
               'duration_ms': metrics['latency'],
               'has_error': metrics['error'],
               'span_name': f"{service}/execute"
           })
   
   df = pd.DataFrame(rows)
   df.to_csv("alibaba_converted.csv", index=False)
   ```

3. **Train:**
   ```bash
   python train_gnn_from_csv.py alibaba_converted.csv
   ```

### Option B: Combine Multiple Datasets

```python
import pandas as pd

# Load multiple sources
jaeger_df = pd.read_csv("train_dataset.csv")
synthetic_df = pd.read_csv("synthetic_realistic.csv")
alibaba_df = pd.read_csv("alibaba_converted.csv")

# Combine (ensures diversity)
combined_df = pd.concat([jaeger_df, synthetic_df, alibaba_df], ignore_index=True)

# Remove duplicates
combined_df = combined_df.drop_duplicates(subset=['trace_id'], keep='first')

# Train on combined
combined_df.to_csv("combined_dataset.csv", index=False)
python train_gnn_from_csv.py combined_dataset.csv
```

---

## PANDAS FILTERING EXAMPLES

### Filter: Only production-like scenarios
```python
df = pd.read_csv("traces_dataset.csv")

# Keep only low error rate (< 5%)
df_filtered = df[df['has_error'].groupby(df['service']).transform('sum') / 
                 df['service'].value_counts() < 0.05]

# Keep latencies in realistic range (50-500ms)
df_filtered = df_filtered[(df_filtered['duration_ms'] >= 50) & 
                          (df_filtered['duration_ms'] <= 500)]

df_filtered.to_csv("production_like_data.csv", index=False)
```

### Filter: Only anomalous traces
```python
# Find traces with errors
error_traces = df[df['has_error'] == True]['trace_id'].unique()

# Keep only those traces
df_anomalies = df[df['trace_id'].isin(error_traces)]

df_anomalies.to_csv("anomalous_traces.csv", index=False)
```

### Filter: Specific time range
```python
df['timestamp'] = pd.to_datetime(df['timestamp'])

# Keep only business hours (9-17)
df_business = df[df['timestamp'].dt.hour.between(9, 17)]

df_business.to_csv("business_hours_data.csv", index=False)
```

---

## COMPARE DATASET QUALITY

```python
from train_gnn_from_csv import compare_datasets

# Compare different datasets
results = compare_datasets([
    "train_dataset.csv",
    "synthetic_realistic.csv",
    "alibaba_converted.csv",
    "production_like_data.csv"
])

# Choose the one with most traces and balanced error rates
```

---

## ADVANCED: Continuous Training Pipeline

Once you're in production:

```python
# cron job (run daily)
#!/bin/bash

# Daily training with fresh data
python export_traces.py      # Get last 24h from Jaeger
python preprocess_traces.py  # Clean & filter
python train_gnn_from_csv.py train_dataset.csv  # Retrain

# Evaluate
python detect_anomalies.py   # Test on recent traces

# If validation passes, deploy new model
cp trained_gnn_model.pt production_model.pt
```

---

## METRICS TO TRACK

### Dataset Health Metrics
```python
import pandas as pd

df = pd.read_csv("train_dataset.csv")

print("Dataset Quality Report:")
print(f"  Total records: {len(df)}")
print(f"  Unique traces: {df['trace_id'].nunique()}")
print(f"  Unique services: {df['service'].nunique()}")
print(f"  Error rate: {df['has_error'].mean():.2%}")
print(f"  Avg latency: {df['duration_ms'].mean():.1f}ms")

for service in df['service'].unique():
    service_df = df[df['service'] == service]
    print(f"  {service}: {service_df['duration_ms'].mean():.1f}ms, " +
          f"error {service_df['has_error'].mean():.2%}")
```

### Model Performance Metrics
```python
# After training, evaluate on test set
from detect_anomalies import RCADetector
import pandas as pd

detector = RCADetector("trained_gnn_model.pt")
test_df = pd.read_csv("test_dataset.csv")

# Convert test data to traces
traces = load_data_from_csv("test_dataset.csv")

# Score each trace
predictions = detector.detect_anomalies_from_traces(traces)

# Measure accuracy
true_anomalies = test_df['has_error'].sum()
predicted_anomalies = sum(1 for p in predictions if p['anomaly_score'] > 0.5)
print(f"True anomalies: {true_anomalies}")
print(f"Predicted anomalies: {predicted_anomalies}")
print(f"Precision: {recall}...")  # Calculate based on your ground truth
```

---

## TROUBLESHOOTING

### Problem: "File not found: train_dataset.csv"
**Solution:** Run step 1-2 first:
```bash
python export_traces.py
python preprocess_traces.py
```

### Problem: "No traces found in Jaeger"
**Solution:**
1. Check docker-compose is running
2. Generate traffic: `python generate_traffic.py`
3. Wait 30 seconds for spans to be collected
4. Retry export_traces.py

### Problem: "Dataset too small (< 100 traces)"
**Solution:** Generate synthetic data:
```python
from DATASETS_GUIDE import generate_realistic_traces
df = generate_realistic_traces(num_traces=5000)
```

### Problem: "Model training is slow"
**Solution:** Use GPU:
```bash
# Check if GPU available
python -c "import torch; print(torch.cuda.is_available())"

# If False, install CUDA: https://pytorch.org/get-started/locally/
```

---

## RECOMMENDED TIMELINE

**Week 1: Get Started**
- Use your Jaeger data
- Run export_traces.py → train_gnn_from_csv.py
- Baseline model created

**Week 2-3: Expand Data**
- Add synthetic realistic data
- Download Alibaba dataset
- Combine multiple sources
- Re-train with 10x more traces

**Week 4+: Production Ready**
- Evaluate model on real anomalies
- Set up daily retraining
- Monitor model drift
- Collect user feedback

---

## KEY TAKEAWAYS

✅ **You don't need external data right now** - Use your Jaeger traces!
✅ **pandas is your friend** - Filter, combine, and prepare data easily
✅ **Generate realistic synthetic data** - Better than random noise
✅ **Start small, iterate** - 1000 traces > 100 random traces
✅ **Combine datasets** - Diversity improves model robustness
✅ **Measure everything** - Track dataset quality & model performance

---

## NEXT ACTIONS

1. ✅ Run: `python export_traces.py`
2. ✅ Run: `python preprocess_traces.py`
3. ✅ Run: `python train_gnn_from_csv.py train_dataset.csv`
4. ✅ Generate synthetic: Use `DATASETS_GUIDE.py`
5. ✅ Compare datasets: Run `compare_datasets()`
