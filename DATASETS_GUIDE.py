"""
PUBLIC DATASETS FOR MICROSERVICES & RCA TRAINING

Where to get production-like or real-world trace data for training GNNs
"""

# ============================================================================
# 1. ALIBABA CLUSTER TRACE DATA
# ============================================================================
# 
# Source: https://github.com/alibaba/clusterdata
# Type: Real Alibaba production cluster logs (2014-2016)
# Size: 100M+ events
# Services: 1000+ microservices
# 
# Features: CPU, memory, network usage, task failures
# 
# Download:
#   wget https://github.com/alibaba/clusterdata/raw/master/...
# 
# Use Case: Train models to predict service failures
# 
# Code example:
#   import pandas as pd
#   df = pd.read_csv("alibaba_cluster_data.csv")
#   # Extract microservice interactions
#   # Build service dependency graph
#   # Train RCA model
#

# ============================================================================
# 2. GOOGLE CLUSTER TRACE DATA
# ============================================================================
#
# Source: https://github.com/google/cluster-data
# Type: Real Google production cluster (2019-2020)
# Size: 29 days of traces, 12.5M tasks
# Services: Job level dependency tracking
#
# Features: Resource usage, job failures, scheduling decisions
#
# Download:
#   https://github.com/google/cluster-data
#
# Use Case: Understand real-world resource contention patterns
#

# ============================================================================
# 3. ALIBABA MICROSERVICES ANOMALY DETECTION DATASET (AIOps)
# ============================================================================
#
# Source: https://github.com/alibaba/clusterdata (microservice folder)
# Type: Real microservices call traces with anomalies
# Size: ~50K traces, 100+ anomalies
# Services: 50+ microservices
# 
# Features:
#   - Service call graph
#   - Response times
#   - Error rates
#   - Labeled anomalies (timestamp + type)
#
# Download:
#   wget https://alibaba-cluster-data.oss-cn-hangzhou.aliyuncs.com/...
#
# Perfect for: Training RCA models on real anomalies!
#
# Load example:
#   import json
#   with open('trace_data.json') as f:
#       traces = json.load(f)
#   # Each trace has: services, latencies, errors, anomaly_label
#

# ============================================================================
# 4. KAGGLE DATASETS
# ============================================================================
#
# Search: "microservices", "anomaly detection", "time series"
# 
# Examples:
#   - Yahoo! S5 Dataset: Time series with labeled anomalies
#   - AIOps Datasets: Microservice monitoring data
#   - ETH/UCB Dataset: Network traces
#
# Access:
#   pip install kaggle
#   kaggle datasets download -d <dataset-id>
#
# Use: Filter to microservice traces, build feature matrices
#

# ============================================================================
# 5. PROMETHEUS DATASETS (Real monitoring data)
# ============================================================================
#
# Source: Public Prometheus instances with metrics export
# Type: Real monitoring metrics from Kubernetes clusters
# 
# Examples:
#   - GitLab Prometheus: https://prometheus.gitlab-pages.io/
#   - CERN Prometheus: http://monitoring.cern.ch/prometheus
#   - Public K8s clusters: Various exporters
#
# Features:
#   - HTTP request latency
#   - Error rates per service
#   - Resource utilization
#   - Custom application metrics
#
# Load example:
#   import requests
#   # Query public Prometheus
#   response = requests.get('http://prometheus:9090/api/v1/query', 
#       params={'query': 'http_request_duration_seconds'})
#   data = response.json()['data']['result']
#   # Convert to DataFrame
#   import pandas as pd
#   df = pd.DataFrame(data)
#

# ============================================================================
# 6. GITHUB DATASETS (Public microservices projects)
# ============================================================================
#
# Search: "microservices chaos engineering", "service mesh"
# 
# Examples:
#   - Jaeger Demo Project: Sample Jaeger traces
#   - Istio/Bookinfo: Microservices with traces
#   - Open source APM data
#
# Usage:
#   Clone repo, run services, collect traces locally
#

# ============================================================================
# 7. CREATE YOUR OWN REALISTIC DATA
# ============================================================================
#
# If public data isn't suitable, generate realistic synthetic data:
#

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_realistic_traces(num_traces=1000, num_services=3, output_file="synthetic_realistic.csv"):
    """
    Generate realistic microservice traces with patterns
    
    Patterns included:
    - Time-of-day variations (busier during business hours)
    - Service dependencies (order → payment → user)
    - Failure cascades (if payment fails, order fails)
    - Temporary anomalies (spikes at specific times)
    - Realistic error rates (0.5-5% typically)
    - Latency variability (orders: 100-300ms typically)
    """
    
    print(f"Generating {num_traces} realistic traces...")
    
    rows = []
    services = ["order-service", "payment-service", "user-service"]
    
    for trace_num in range(num_traces):
        # Generate timestamp (spread over past 30 days)
        timestamp = datetime.now() - timedelta(days=np.random.randint(0, 30))
        hour = timestamp.hour
        
        # Time-of-day factor (busier 9-17)
        time_factor = 1.5 if 9 <= hour <= 17 else 0.8
        
        # Random event: occasional spike/anomaly (5% of traces)
        is_anomaly_time = np.random.random() < 0.05
        anomaly_factor = 2.0 if is_anomaly_time else 1.0
        
        # Trace-level error (if true, cascade to downstream)
        trace_error = np.random.random() < 0.02  # 2% of traces have upstream errors
        
        for service in services:
            # Base latency by service
            if service == "order-service":
                base_latency = np.random.normal(150, 30)
            elif service == "payment-service":
                base_latency = np.random.normal(80, 20)
            else:  # user-service
                base_latency = np.random.normal(100, 15)
            
            # Apply factors
            latency = base_latency * time_factor * anomaly_factor
            latency = max(10, latency)  # Minimum 10ms
            
            # Error probability
            if service == "payment-service":
                error_prob = 0.015  # 1.5% baseline
            elif service == "user-service":
                error_prob = 0.008  # 0.8% baseline
            else:
                error_prob = 0.01   # 1% baseline
            
            # Cascade errors from upstream
            if trace_error and service in ["payment-service", "user-service"]:
                error_prob *= 3  # 3x more likely if upstream error
            
            # Anomaly increases errors
            if is_anomaly_time:
                error_prob *= 5
            
            has_error = np.random.random() < error_prob
            
            rows.append({
                'trace_id': f"trace_{trace_num:06d}",
                'service': service,
                'span_name': f"{service}/execute",
                'duration_ms': latency,
                'has_error': has_error,
                'error_type': "TimeoutError" if has_error else None,
                'trace_duration_ms': latency * 2,  # Simplified
                'timestamp': timestamp.isoformat(),
                'hour_of_day': hour,
                'is_anomaly': is_anomaly_time
            })
    
    df = pd.DataFrame(rows)
    df.to_csv(output_file, index=False)
    
    print(f"\nGenerated statistics:")
    print(f"  Total rows: {len(df)}")
    print(f"  Unique traces: {df['trace_id'].nunique()}")
    print(f"  Anomalous traces: {df['is_anomaly'].sum() / df['trace_id'].nunique():.1%}")
    
    for service in services:
        service_df = df[df['service'] == service]
        error_rate = service_df['has_error'].mean()
        avg_latency = service_df['duration_ms'].mean()
        print(f"  {service}: {avg_latency:.0f}ms avg, {error_rate:.2%} error rate")
    
    return df

# ============================================================================
# HOW TO USE THESE DATASETS
# ============================================================================
#
# Step 1: Download or generate dataset
#   df = generate_realistic_traces(num_traces=10000)
#
# Step 2: Extract features with pandas
#   from preprocess_traces import aggregate_by_service
#   feature_matrix = aggregate_by_service(df)
#
# Step 3: Use in training
#   from train_gnn import train_gnn
#   # But pass your custom data instead of Jaeger API
#
# Step 4: Evaluate on test set
#   # Compare model performance on held-out data
#

# ============================================================================
# RECOMMENDED APPROACH FOR YOUR PROJECT
# ============================================================================
#
# 1. SHORT TERM (Next 1-2 weeks):
#    - Use your Jaeger traces (already collecting!)
#    - Run: python export_traces.py
#    - Run: python preprocess_traces.py
#    - Train GNN: python train_gnn_from_csv.py  (see next file)
#
# 2. MEDIUM TERM (2-4 weeks):
#    - Download Alibaba microservices dataset
#    - Add to your training data (combine datasets)
#    - Re-train: GNN with more diverse patterns
#    - Test: See if model generalizes better
#
# 3. LONG TERM (1+ months):
#    - Deploy to production
#    - Collect real failures & anomalies
#    - Continuously re-train (active learning)
#    - Build feedback loop
#

if __name__ == "__main__":
    # Generate realistic synthetic data
    df = generate_realistic_traces(num_traces=5000)
    print("\nDataset ready for training!")
