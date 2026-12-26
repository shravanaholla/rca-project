import os
import requests
import pandas as pd
import json
from datetime import datetime
import numpy as np

"""
Export Jaeger traces to CSV for training
This converts Jaeger API data into a pandas DataFrame suitable for analysis
"""

JAEGER_URL = os.getenv("JAEGER_URL", "http://localhost:16686").rstrip("/")
SERVICES = [s.strip() for s in os.getenv("SERVICES", "order-service,payment-service,user-service").split(",") if s.strip()]

def export_traces_to_csv(output_file="traces_dataset.csv", limit=500, lookback="24h"):
    """
    Query Jaeger API and export all traces to CSV
    Each row = one service occurrence in a trace
    """
    
    print(f"Exporting traces from Jaeger (lookback: {lookback}, limit: {limit})...")
    
    all_rows = []
    
    for service in SERVICES:
        try:
            # Query Jaeger API
            resp = requests.get(f"{JAEGER_URL}/api/traces", params={
                "service": service,
                "limit": limit,
                "lookback": lookback
            }, timeout=10)
            
            traces = resp.json().get("data", [])
            print(f"  {service}: {len(traces)} traces")
            
            for trace in traces:
                processes = trace.get("processes", {})
                spans = trace.get("spans", [])
                
                # Calculate trace-level metrics
                start_times = [s.get("startTime", 0) for s in spans]
                end_times = [s.get("startTime", 0) + s.get("duration", 0) for s in spans]
                
                trace_start = min(start_times) if start_times else 0
                trace_end = max(end_times) if end_times else 0
                trace_duration = (trace_end - trace_start) / 1000  # convert to ms
                
                # Process each span
                for span in spans:
                    process_id = span.get("processID")
                    if not process_id or process_id not in processes:
                        continue
                    
                    process = processes[process_id]
                    svc_name = process.get("serviceName", "unknown")
                    
                    duration_ms = span.get("duration", 0) / 1000
                    
                    # Check for errors
                    has_error = False
                    error_type = None
                    for tag in span.get("tags", []):
                        if tag["key"] == "error" and tag["value"] == True:
                            has_error = True
                        if tag["key"] == "error.type":
                            error_type = tag["value"]
                    
                    # Extract custom attributes
                    span_attributes = {}
                    for tag in span.get("tags", []):
                        if tag["key"].startswith(("order.", "payment.", "user.", "db.", "http.")):
                            span_attributes[tag["key"]] = tag["value"]
                    
                    row = {
                        'trace_id': trace["traceID"],
                        'service': svc_name,
                        'span_name': span.get("operationName", "unknown"),
                        'duration_ms': duration_ms,
                        'has_error': has_error,
                        'error_type': error_type,
                        'trace_duration_ms': trace_duration,
                        'timestamp': datetime.now().isoformat(),
                        'attributes': json.dumps(span_attributes)
                    }
                    
                    all_rows.append(row)
        
        except Exception as e:
            print(f"  Error for {service}: {e}")
    
    # Create DataFrame
    df = pd.DataFrame(all_rows)
    
    # Save to CSV
    df.to_csv(output_file, index=False)
    print(f"\nExported {len(df)} service records to {output_file}")
    
    return df

def analyze_traces_dataset(csv_file="traces_dataset.csv"):
    """
    Analyze the exported dataset
    """
    
    df = pd.read_csv(csv_file)
    
    print("\n" + "=" * 70)
    print("DATASET ANALYSIS")
    print("=" * 70)
    
    print(f"\nTotal records: {len(df)}")
    print(f"Unique traces: {df['trace_id'].nunique()}")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    
    print("\nServices:")
    print(df['service'].value_counts())
    
    print("\nLatency statistics (ms):")
    print(df.groupby('service')['duration_ms'].describe())
    
    print("\nError rates:")
    error_rates = df.groupby('service')['has_error'].apply(lambda x: (x.sum() / len(x) * 100))
    for service, rate in error_rates.items():
        print(f"  {service}: {rate:.2f}%")
    
    print("\nTrace duration statistics (ms):")
    trace_durations = df.groupby('trace_id')['trace_duration_ms'].first()
    print(f"  Min: {trace_durations.min():.1f}ms")
    print(f"  Median: {trace_durations.median():.1f}ms")
    print(f"  Max: {trace_durations.max():.1f}ms")
    print(f"  Mean: {trace_durations.mean():.1f}ms")
    
    return df

if __name__ == "__main__":
    # Step 1: Export traces
    df = export_traces_to_csv(limit=500, lookback="24h")
    
    # Step 2: Analyze
    analyze_traces_dataset()
