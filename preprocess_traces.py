import pandas as pd
import numpy as np
from collections import defaultdict
import json

"""
Data preprocessing and filtering using pandas
Transforms raw Jaeger CSV data into features for GNN training
"""

def load_and_clean_traces(csv_file="traces_dataset.csv"):
    """
    Load CSV and perform data cleaning
    """
    
    print("Loading and cleaning traces...")
    df = pd.read_csv(csv_file)
    
    initial_rows = len(df)
    
    # Remove rows with missing critical columns
    df = df.dropna(subset=['service', 'duration_ms', 'trace_id'])
    
    # Remove negative durations (data errors)
    df = df[df['duration_ms'] >= 0]
    
    # Remove outliers: durations > 10 seconds (likely data anomalies)
    df = df[df['duration_ms'] <= 10000]
    
    print(f"Cleaned: {initial_rows} → {len(df)} rows")
    print(f"Removed {initial_rows - len(df)} invalid rows")
    
    return df

def filter_by_criteria(df, 
                       min_duration=10,      # ms
                       max_duration=5000,    # ms
                       min_error_rate=0.0,   # 0-1
                       max_error_rate=1.0,
                       min_traces=1):
    """
    Filter dataset by custom criteria
    Useful for focusing on specific scenarios
    """
    
    print(f"\nFiltering by criteria:")
    print(f"  Duration: {min_duration}-{max_duration}ms")
    print(f"  Error rate: {min_error_rate:.1%}-{max_error_rate:.1%}")
    print(f"  Min traces: {min_traces}")
    
    initial = len(df)
    
    # Filter by duration
    df = df[(df['duration_ms'] >= min_duration) & (df['duration_ms'] <= max_duration)]
    
    # Filter by error rate
    error_rates = df.groupby('service')['has_error'].apply(lambda x: x.sum() / len(x))
    valid_services = error_rates[(error_rates >= min_error_rate) & (error_rates <= max_error_rate)].index
    df = df[df['service'].isin(valid_services)]
    
    # Filter by min traces
    trace_counts = df.groupby('trace_id').size()
    valid_traces = trace_counts[trace_counts >= min_traces].index
    df = df[df['trace_id'].isin(valid_traces)]
    
    print(f"Result: {initial} → {len(df)} rows ({len(df)/initial*100:.1f}% retained)")
    
    return df

def aggregate_by_service(df):
    """
    Aggregate data to service level (for feature matrix)
    
    Returns: {service: [avg_latency_norm, error_rate, span_count_norm]}
    """
    
    print("\nAggregating by service...")
    
    service_stats = defaultdict(lambda: {
        'latencies': [],
        'errors': 0,
        'total': 0,
        'spans': []
    })
    
    for _, row in df.iterrows():
        service = row['service']
        duration = row['duration_ms']
        has_error = row['has_error']
        
        service_stats[service]['latencies'].append(duration)
        service_stats[service]['total'] += 1
        if has_error:
            service_stats[service]['errors'] += 1
        service_stats[service]['spans'].append(row['span_name'])
    
    feature_matrix = {}
    for service, stats in service_stats.items():
        avg_latency = np.mean(stats['latencies'])
        error_rate = stats['errors'] / stats['total']
        avg_spans = len(set(stats['spans'])) / max(stats['total'], 1)
        
        # Normalize
        norm_latency = min(avg_latency / 500.0, 1.0)
        norm_spans = min(avg_spans / 5.0, 1.0)
        
        feature_matrix[service] = [norm_latency, error_rate, norm_spans]
        
        print(f"  {service}:")
        print(f"    Latency: {avg_latency:.1f}ms, Error rate: {error_rate:.2%}, Spans: {avg_spans:.1f}")
    
    return feature_matrix

def create_train_test_split(df, train_ratio=0.8, random_state=42):
    """
    Split traces into train/test sets
    Important: Split by trace_id, not by rows (avoid data leakage)
    """
    
    print(f"\nCreating train/test split ({train_ratio:.0%} train)...")
    
    unique_traces = df['trace_id'].unique()
    np.random.seed(random_state)
    train_traces = np.random.choice(unique_traces, 
                                    size=int(len(unique_traces) * train_ratio),
                                    replace=False)
    
    train_df = df[df['trace_id'].isin(train_traces)]
    test_df = df[~df['trace_id'].isin(train_traces)]
    
    print(f"  Train: {len(train_df)} rows ({len(train_df['trace_id'].unique())} traces)")
    print(f"  Test: {len(test_df)} rows ({len(test_df['trace_id'].unique())} traces)")
    
    return train_df, test_df

def detect_anomalies_in_data(df, baseline_error_rate=0.02):
    """
    Find anomalous traces in the dataset
    Useful for understanding what "anomaly" looks like
    """
    
    print(f"\nDetecting anomalies (baseline error rate: {baseline_error_rate:.2%})...")
    
    if df.empty:
        print("  No rows available after filtering; skipping anomaly detection.")
        return []

    trace_errors = df.groupby('trace_id').apply(
        lambda x: x['has_error'].sum() / len(x)
    )
    
    anomaly_threshold = baseline_error_rate * 3  # 3x baseline
    anomalies = trace_errors[trace_errors > anomaly_threshold]
    
    print(f"  Total traces: {len(trace_errors)}")
    anomaly_rate = (len(anomalies) / len(trace_errors) * 100) if len(trace_errors) else 0.0
    print(f"  Anomalous traces: {len(anomalies)} ({anomaly_rate:.1f}%)")
    print(f"  Anomaly threshold: {anomaly_threshold:.2%}")
    
    if len(anomalies) > 0:
        print(f"  Error rates in anomalous traces:")
        print(f"    Min: {anomalies.min():.2%}")
        print(f"    Mean: {anomalies.mean():.2%}")
        print(f"    Max: {anomalies.max():.2%}")
    
    return anomalies.index.tolist()

def augment_data(df, multiplier=2):
    """
    Data augmentation: Create variations of existing traces
    Useful when dataset is small
    """
    
    print(f"\nAugmenting data (multiplier: {multiplier}x)...")
    
    initial_size = len(df)
    augmented_rows = []
    
    for _ in range(multiplier - 1):  # -1 because we already have original
        # Add small random noise to latencies
        df_copy = df.copy()
        df_copy['duration_ms'] = df_copy['duration_ms'] * np.random.normal(1.0, 0.05, len(df_copy))
        # Ensure positive durations
        df_copy['duration_ms'] = df_copy['duration_ms'].abs()
        # Randomly flip some errors (10% chance)
        df_copy['has_error'] = df_copy['has_error'].apply(lambda x: not x if np.random.random() < 0.1 else x)
        # Generate new trace IDs
        df_copy['trace_id'] = df_copy['trace_id'] + f"_aug_{_}"
        augmented_rows.append(df_copy)
    
    df_augmented = pd.concat([df] + augmented_rows, ignore_index=True)
    
    print(f"  Original: {initial_size} rows")
    print(f"  Augmented: {len(df_augmented)} rows ({len(df_augmented)/initial_size:.1f}x)")
    
    return df_augmented

def main():
    """
    Complete data processing pipeline
    """
    
    print("=" * 70)
    print("DATA PROCESSING PIPELINE")
    print("=" * 70)
    
    # Step 1: Load and clean
    df = load_and_clean_traces("traces_dataset.csv")
    
    # Step 2: Filter by criteria (example: normal operations)
    df_filtered = filter_by_criteria(
        df,
        min_duration=10,
        max_duration=5000,
        min_error_rate=0.0,
        max_error_rate=0.5,  # Filter out extremely error-prone scenarios
        min_traces=1
    )
    
    # Step 3: Detect anomalies to understand them
    anomaly_traces = detect_anomalies_in_data(df_filtered, baseline_error_rate=0.02)
    
    # Step 4: Split data
    train_df, test_df = create_train_test_split(df_filtered, train_ratio=0.8)
    
    # Step 5: Aggregate to service level
    feature_matrix = aggregate_by_service(train_df)
    
    # Step 6: Data augmentation (if dataset is small)
    if len(train_df) < 1000:
        print("\nDataset is small, applying augmentation...")
        train_df = augment_data(train_df, multiplier=3)
    
    # Step 7: Save processed datasets
    train_df.to_csv("train_dataset.csv", index=False)
    test_df.to_csv("test_dataset.csv", index=False)
    
    print(f"\nSaved:")
    print(f"  train_dataset.csv ({len(train_df)} rows)")
    print(f"  test_dataset.csv ({len(test_df)} rows)")
    
    return train_df, test_df, feature_matrix

if __name__ == "__main__":
    train_df, test_df, features = main()
