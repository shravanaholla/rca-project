"""
Train GNN from CSV/DataFrame data instead of live Jaeger API
Useful for using historical data, public datasets, or synthetic data
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import json
import pickle
from pathlib import Path
from collections import defaultdict

from gnn_model import ServiceAnomalyGNN, NormalProfileBuilder, create_graph_data

def load_data_from_csv(csv_file="train_dataset.csv", services=None):
    """
    Load traces from CSV file (from export_traces.py output)
    
    Returns: List of traces in Jaeger-compatible format
    """
    
    print(f"Loading traces from {csv_file}...")
    
    df = pd.read_csv(csv_file)
    
    if services is None:
        services = df['service'].unique()
    
    print(f"  Total rows: {len(df)}")
    print(f"  Services: {list(services)}")
    print(f"  Unique traces: {df['trace_id'].nunique()}")
    
    # Group rows by trace
    traces = []
    for trace_id, group in df.groupby('trace_id'):
        trace = {
            'traceID': trace_id,
            'spans': [],
            'processes': defaultdict(dict)
        }
        
        for idx, (_, row) in enumerate(group.iterrows()):
            service = row['service']
            
            # Create process entry
            process_id = f"p{hash(service) % 1000000}"  # Consistent ID per service
            trace['processes'][process_id] = {'serviceName': service}
            
            # Create span entry
            span = {
                'spanID': f"span_{idx}",
                'operationName': row['span_name'] if 'span_name' in row.index else 'unknown',
                'processID': process_id,
                'startTime': int(idx * 1000),  # Sequential start times
                'duration': int(row['duration_ms'] * 1000) if 'duration_ms' in row.index else 1000,
                'tags': []
            }
            
            # Add error tag if applicable
            if 'has_error' in row.index and row['has_error']:
                span['tags'].append({
                    'key': 'error',
                    'type': 'bool',
                    'value': True
                })
            
            trace['spans'].append(span)
        
        traces.append(trace)
    
    return traces

def build_feature_matrix_from_traces(traces, services=None):
    """
    Extract features from traces
    Returns: feature_matrix, edges (same format as in train_gnn.py)
    """
    
    print("Building feature matrix from traces...")
    
    # Collect statistics per service
    service_stats = defaultdict(lambda: {
        'latencies': [],
        'errors': 0,
        'total': 0,
        'span_counts': []
    })
    
    for trace in traces:
        processes = trace.get('processes', {})
        spans_per_service = defaultdict(list)
        
        for span in trace.get('spans', []):
            process_id = span.get('processID')
            if process_id not in processes:
                continue
            
            service = processes[process_id].get('serviceName', 'unknown')
            latency = span.get('duration', 0) / 1000  # Convert to ms
            
            spans_per_service[service].append(span)
            service_stats[service]['latencies'].append(latency)
            service_stats[service]['total'] += 1
            
            # Check for errors
            has_error = any(tag.get('key') == 'error' and tag.get('value') == True 
                           for tag in span.get('tags', []))
            if has_error:
                service_stats[service]['errors'] += 1
        
        # Count spans per service
        for service, spans in spans_per_service.items():
            service_stats[service]['span_counts'].append(len(spans))
    
    # Determine services
    if services is None:
        services = sorted(list(service_stats.keys()))
    
    service_to_idx = {svc: idx for idx, svc in enumerate(services)}
    
    # Build feature matrix
    feature_matrix = {}
    edges = []
    
    for service in services:
        stats = service_stats[service]
        
        # Feature 1: Average latency (normalized)
        avg_latency = np.mean(stats['latencies']) if stats['latencies'] else 0
        norm_latency = min(avg_latency / 500.0, 1.0)
        
        # Feature 2: Error rate
        error_rate = stats['errors'] / stats['total'] if stats['total'] > 0 else 0
        
        # Feature 3: Span count (normalized)
        avg_spans = np.mean(stats['span_counts']) if stats['span_counts'] else 0
        norm_spans = min(avg_spans / 5.0, 1.0)
        
        feature_matrix[service] = [norm_latency, error_rate, norm_spans]
        
        print(f"  {service}: latency={avg_latency:.1f}ms, error_rate={error_rate:.2%}, spans={avg_spans:.1f}")
    
    # Simple edges: connect all services (fully connected graph)
    for i in range(len(services)):
        for j in range(len(services)):
            if i != j:
                edges.append((services[i], services[j]))

    feature_matrix_array = np.array([feature_matrix[service] for service in services])
    edges_array = np.array(edges).T if edges else np.empty((2, 0), dtype=object)
    
    print(f"  Feature matrix shape: {feature_matrix_array.shape}")
    print(f"  Edges shape: {edges_array.shape}")
    
    return feature_matrix, edges, services

def train_gnn_from_csv(csv_file="train_dataset.csv",
                       model_name="trained_gnn_model",
                       num_epochs=100,
                       learning_rate=0.001):
    """
    Complete training pipeline from CSV
    """
    
    print("=" * 70)
    print("GNN TRAINING FROM CSV")
    print("=" * 70)
    
    # Step 1: Load traces from CSV
    traces = load_data_from_csv(csv_file)
    
    # Step 2: Build features
    feature_matrix, edges, services = build_feature_matrix_from_traces(traces)
    
    # Step 3: Create graph data
    graph_data = create_graph_data(feature_matrix, edges)
    
    # Step 4: Initialize model and baseline
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    model = ServiceAnomalyGNN(num_node_features=3, hidden_dim=64)
    model = model.to(device)
    
    # Step 5: Fit baseline
    print("\nFitting normal profile baseline...")
    baseline_builder = NormalProfileBuilder()
    service_metrics = defaultdict(lambda: {
        'latencies': [],
        'error_rates': [],
        'span_counts': []
    })

    for trace in traces:
        processes = trace.get('processes', {})
        for span in trace.get('spans', []):
            process_id = span.get('processID')
            if process_id not in processes:
                continue

            service = processes[process_id].get('serviceName', 'unknown')
            latency = span.get('duration', 0) / 1000
            has_error = any(tag.get('key') == 'error' and tag.get('value') is True for tag in span.get('tags', []))

            service_metrics[service]['latencies'].append(latency)
            service_metrics[service]['error_rates'].append(1.0 if has_error else 0.0)
            service_metrics[service]['span_counts'].append(1)

    baseline_builder.fit(service_metrics)
    
    # Step 6: Training loop
    print(f"\nTraining for {num_epochs} epochs...")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    criterion = nn.MSELoss()
    
    graph_data = graph_data.to(device)
    feature_tensor = graph_data.x
    
    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(feature_tensor, graph_data.edge_index)
        
        # Loss: MSE between original and reconstructed embeddings
        loss = criterion(outputs['reconstructed'], outputs['node_embeddings'])
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.6f}")
    
    print("Training complete!")
    
    # Step 7: Save model
    print(f"\nSaving model to {model_name}.pt...")
    torch.save({
        'model_state': model.state_dict(),
        'feature_matrix': feature_matrix,
        'edges': edges,
        'services': services,
        'graph_data': graph_data
    }, f"{model_name}.pt")
    
    # Step 8: Save baseline
    print(f"Saving baseline to {model_name}_baseline.pkl...")
    with open(f"{model_name}_baseline.pkl", 'wb') as f:
        pickle.dump(baseline_builder, f)
    
    print("\n" + "=" * 70)
    print("TRAINING SUMMARY")
    print("=" * 70)
    print(f"Model saved: {model_name}.pt")
    print(f"Baseline saved: {model_name}_baseline.pkl")
    print(f"Services: {services}")
    print(f"Feature matrix shape: {(len(feature_matrix), 3)}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters())}")
    
    return model, baseline_builder

def compare_datasets(csv_files_list):
    """
    Compare multiple datasets (useful for selecting best training data)
    
    Args:
        csv_files_list: List of CSV file paths
    """
    
    print("\n" + "=" * 70)
    print("DATASET COMPARISON")
    print("=" * 70)
    
    comparison = []
    
    for csv_file in csv_files_list:
        if not Path(csv_file).exists():
            print(f"  File not found: {csv_file}")
            continue
        
        df = pd.read_csv(csv_file)
        
        stats = {
            'file': csv_file,
            'rows': len(df),
            'traces': df['trace_id'].nunique(),
            'services': df['service'].nunique(),
            'error_rate': df['has_error'].mean() if 'has_error' in df.columns else 'N/A',
            'avg_latency': df['duration_ms'].mean() if 'duration_ms' in df.columns else 'N/A'
        }
        
        comparison.append(stats)
        
        print(f"\n{csv_file}:")
        print(f"  Rows: {stats['rows']}")
        print(f"  Traces: {stats['traces']}")
        print(f"  Services: {stats['services']}")
        if isinstance(stats['error_rate'], float):
            print(f"  Error rate: {stats['error_rate']:.2%}")
        if isinstance(stats['avg_latency'], float):
            print(f"  Avg latency: {stats['avg_latency']:.1f}ms")
    
    return comparison

if __name__ == "__main__":
    import sys
    
    # Example usage
    csv_file = "train_dataset.csv" if len(sys.argv) < 2 else sys.argv[1]
    
    # Check if file exists
    if not Path(csv_file).exists():
        print(f"\nFile not found: {csv_file}")
        print("Steps to create training data:")
        print("  1. python export_traces.py     # Extract from Jaeger")
        print("  2. python preprocess_traces.py # Clean & filter")
        print("  3. python train_gnn_from_csv.py")
        print("\nOr generate synthetic data:")
        print("  from DATASETS_GUIDE import generate_realistic_traces")
        print("  df = generate_realistic_traces(num_traces=5000)")
        sys.exit(1)
    
    # Train from CSV
    model, baseline = train_gnn_from_csv(csv_file)
