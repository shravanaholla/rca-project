import requests
import torch
import torch.optim as optim
import numpy as np
from collections import defaultdict
import json
import pickle
from datetime import datetime

from gnn_model import ServiceAnomalyGNN, NormalProfileBuilder, create_graph_data

JAEGER_URL = "http://localhost:16686"
SERVICES = ["order-service", "payment-service", "user-service"]
MODEL_PATH = "trained_gnn_model.pt"
BASELINE_PATH = "normal_baseline.pkl"

def get_traces(service, limit=100, lookback="1h"):
    """Query Jaeger API for traces"""
    try:
        resp = requests.get(f"{JAEGER_URL}/api/traces", params={
            "service": service,
            "limit": limit,
            "lookback": lookback
        }, timeout=5)
        return resp.json().get("data", [])
    except Exception as e:
        print(f"Error querying Jaeger: {e}")
        return []

def extract_trace_features(traces):
    """
    Extract features from traces for GNN training
    
    Returns: feature_matrix, edges, service_metrics
    """
    node_features = defaultdict(lambda: {"latencies": [], "errors": 0, "total": 0})
    edges = set()
    
    trace_count = 0
    for trace in traces:
        trace_count += 1
        spans_by_id = {s["spanID"]: s for s in trace["spans"]}
        processes = trace.get("processes", {})
        
        for span in trace["spans"]:
            # Get service name from processID -> processes mapping
            process_id = span.get("processID")
            if not process_id or process_id not in processes:
                continue
            
            process = processes[process_id]
            svc_name = process.get("serviceName", "unknown")
            
            duration_ms = span["duration"] / 1000
            
            node_features[svc_name]["latencies"].append(duration_ms)
            node_features[svc_name]["total"] += 1
            
            # Check for errors
            for tag in span.get("tags", []):
                if tag["key"] == "error" and tag["value"] == True:
                    node_features[svc_name]["errors"] += 1
            
            # Extract edges (parent-child relationships)
            for ref in span.get("references", []):
                if ref["refType"] == "CHILD_OF":
                    parent_span = spans_by_id.get(ref["spanID"])
                    if parent_span:
                        parent_process_id = parent_span.get("processID")
                        if parent_process_id and parent_process_id in processes:
                            parent_process = processes[parent_process_id]
                            parent_svc = parent_process.get("serviceName", "unknown")
                            child_svc = svc_name
                            if parent_svc != child_svc:
                                edges.add((parent_svc, child_svc))
    
    # Convert to feature matrix
    feature_matrix = {}
    service_metrics = {}
    
    for svc, data in node_features.items():
        if data["total"] == 0:
            continue
        
        avg_latency = np.mean(data["latencies"]) if data["latencies"] else 0
        error_rate = data["errors"] / data["total"] if data["total"] > 0 else 0
        avg_spans = len(data["latencies"]) / max(data["total"], 1)
        
        # Normalize features (important for GNN)
        # Latency: 0-500ms -> 0-1
        # Error rate: 0-1 -> 0-1 (already normalized)
        # Span count: 1-5 -> 0-1
        
        normalized_latency = min(avg_latency / 500.0, 1.0)
        normalized_spans = min(avg_spans / 5.0, 1.0)
        
        feature_matrix[svc] = [normalized_latency, error_rate, normalized_spans]
        service_metrics[svc] = {
            'latencies': data["latencies"],
            'error_rates': [error_rate] * data["total"],
            'span_counts': [avg_spans] * data["total"]
        }
        
        print(f"{svc}: latency={avg_latency:.1f}ms, error_rate={error_rate:.2%}, spans={avg_spans:.1f}")
    
    print(f"\nProcessed {trace_count} traces")
    print(f"Service dependency graph edges: {edges}")
    
    return feature_matrix, edges, service_metrics

def train_gnn():
    """
    Main training pipeline:
    1. Query Jaeger for historical traces
    2. Extract features and build graph
    3. Train GNN model
    4. Save model and baseline
    """
    
    print("=" * 60)
    print("LAYER 2: GNN TRAINING PIPELINE")
    print("=" * 60)
    
    # Step 1: Collect traces from all services
    print("\nStep 1: Collecting traces from Jaeger...")
    all_traces = []
    for service in SERVICES:
        traces = get_traces(service, limit=200, lookback="1h")
        all_traces.extend(traces)
        print(f"  Found {len(traces)} traces for {service}")
    
    if not all_traces:
        print("ERROR: No traces found in Jaeger. Make sure:")
        print("  1. docker-compose up is running")
        print("  2. generate_traffic.py has been running")
        print("  3. Traces have been collected")
        return False
    
    # Step 2: Extract features
    print("\nStep 2: Extracting features from traces...")
    feature_matrix, edges, service_metrics = extract_trace_features(all_traces)
    
    if not feature_matrix:
        print("ERROR: No features extracted")
        return False
    
    # Step 3: Build baseline (normal behavior)
    print("\nStep 3: Building normal behavior baseline...")
    baseline_builder = NormalProfileBuilder()
    baseline_builder.fit(service_metrics)
    
    for service in feature_matrix.keys():
        baseline = baseline_builder.get_baseline(service)
        print(f"  {service} baseline: latency={baseline['latency']:.1f}ms +/- {baseline['latency_std']:.1f}ms")
    
    # Step 4: Create graph data
    print("\nStep 4: Creating graph data...")
    graph_data = create_graph_data(feature_matrix, edges)
    print(f"  Graph: {graph_data.num_nodes} services, {graph_data.edge_index.shape[1]} edges")
    
    # Step 5: Initialize and train GNN
    print("\nStep 5: Initializing GNN model...")
    device = torch.device('cpu')  # Use CPU for compatibility
    model = ServiceAnomalyGNN(num_node_features=3, hidden_dim=64)
    model = model.to(device)
    
    # Loss function for autoencoder-based anomaly detection
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    
    print("Training GNN (this teaches it what normal looks like)...")
    model.train()
    
    # Training loop
    num_epochs = 100
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        
        # Forward pass
        output = model(graph_data.x, graph_data.edge_index, batch=None)
        
        # Loss: minimize reconstruction error (autoencoder objective)
        loss = criterion(output['reconstruction_error'], torch.zeros_like(output['reconstruction_error']))
        
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch + 1}/{num_epochs}, Loss: {loss.item():.4f}")
    
    print("Training complete!")
    
    # Step 6: Save model and baseline
    print("\nStep 6: Saving model and baseline...")
    torch.save({
        'model_state': model.state_dict(),
        'feature_matrix': feature_matrix,
        'edges': edges,
        'graph_data': graph_data
    }, MODEL_PATH)
    
    with open(BASELINE_PATH, 'wb') as f:
        pickle.dump(baseline_builder, f)
    
    print(f"  Model saved to {MODEL_PATH}")
    print(f"  Baseline saved to {BASELINE_PATH}")
    
    # Step 7: Test on current data
    print("\nStep 7: Testing anomaly detection on current data...")
    model.eval()
    with torch.no_grad():
        output = model(graph_data.x, graph_data.edge_index, batch=None)
    
    print("\nAnomaly Scores (0=normal, 1=anomaly):")
    for idx, service in graph_data.idx_to_service.items():
        anomaly_score = output['anomaly_scores'][idx].item()
        bottleneck_score = output['bottleneck_scores'][idx].item()
        root_cause_score = output['root_cause_scores'][idx].item()
        print(f"  {service}:")
        print(f"    Anomaly score: {anomaly_score:.3f}")
        print(f"    Bottleneck risk: {bottleneck_score:.3f}")
        print(f"    Root cause likelihood: {root_cause_score:.3f}")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE - GNN is ready for production")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    import torch.nn as nn
    success = train_gnn()
    if not success:
        exit(1)
