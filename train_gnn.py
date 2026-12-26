import os
import requests
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import defaultdict
import json
import pickle
from datetime import datetime

from gnn_model import ServiceAnomalyGNN, NormalProfileBuilder, create_graph_data

JAEGER_URL = os.getenv("JAEGER_URL", "http://localhost:16686").rstrip("/")
SERVICES = [s.strip() for s in os.getenv("SERVICES", "order-service,payment-service,user-service").split(",") if s.strip()]
MODEL_PATH = os.getenv("MODEL_PATH", "trained_gnn_model.pt")
BASELINE_PATH = os.getenv("BASELINE_PATH", "normal_baseline.pkl")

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

def deduplicate_traces(traces):
    """Deduplicate Jaeger trace dicts by traceID while preserving order."""
    seen = set()
    unique = []
    for trace in traces:
        tid = trace.get("traceID")
        if tid is None:
            continue
        if tid not in seen:
            seen.add(tid)
            unique.append(trace)
    return unique


def extract_trace_features(traces):
    """
    Extract features from traces for GNN training
    
    Returns: feature_matrix, healthy_feature_matrix, edges, service_metrics
    """
    traces = deduplicate_traces(traces)
    node_features = defaultdict(lambda: {
        "latencies": [],
        "healthy_latencies": [],
        "errors": 0,
        "total": 0,
        "trace_ids": set()
    })
    edges = set()
    
    trace_count = 0
    for trace in traces:
        trace_count += 1
        trace_id = trace.get("traceID")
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
            is_error = any(
                tag["key"] == "error" and tag["value"] is True
                for tag in span.get("tags", [])
            )
            
            node_features[svc_name]["latencies"].append(duration_ms)
            node_features[svc_name]["total"] += 1
            if trace_id is not None:
                node_features[svc_name]["trace_ids"].add(trace_id)
            if is_error:
                node_features[svc_name]["errors"] += 1
            else:
                node_features[svc_name]["healthy_latencies"].append(duration_ms)
            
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
    healthy_feature_matrix = {}
    service_metrics = {}
    
    for svc, data in node_features.items():
        if data["total"] == 0:
            continue
        
        avg_latency = float(np.mean(data["latencies"])) if data["latencies"] else 0.0
        error_rate = data["errors"] / data["total"] if data["total"] > 0 else 0.0
        num_traces = max(len(data["trace_ids"]), 1)
        avg_spans = data["total"] / num_traces
        
        # Healthy profile uses median error-free latency (resistant to injected faults/slow outliers)
        healthy_lats = data["healthy_latencies"] if data["healthy_latencies"] else data["latencies"]
        healthy_latency = float(np.median(healthy_lats)) if healthy_lats else avg_latency
        
        # Normalize features (important for GNN)
        # Latency: 0-500ms -> 0-1
        # Error rate: 0-1 -> 0-1 (already normalized)
        # Span count: 0-10 -> 0-1
        normalized_latency = min(avg_latency / 500.0, 1.0)
        normalized_healthy_latency = min(healthy_latency / 500.0, 1.0)
        normalized_spans = min(avg_spans / 10.0, 1.0)
        
        feature_matrix[svc] = [normalized_latency, error_rate, normalized_spans]
        healthy_feature_matrix[svc] = [normalized_healthy_latency, 0.0, normalized_spans]
        service_metrics[svc] = {
            'latencies': data["healthy_latencies"] if data["healthy_latencies"] else data["latencies"],
            'error_rates': [0.0] * max(len(data["healthy_latencies"]), 1),
            'span_counts': [avg_spans] * data["total"]
        }
        
        print(
            f"{svc}: latency={avg_latency:.1f}ms (healthy_median={healthy_latency:.1f}ms), "
            f"error_rate={error_rate:.2%}, spans/trace={avg_spans:.1f}"
        )
    
    print(f"\nProcessed {trace_count} unique traces")
    print(f"Service dependency graph edges: {edges}")
    
    return feature_matrix, healthy_feature_matrix, edges, service_metrics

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
    
    # Step 1: Collect traces from all services and deduplicate by traceID
    print("\nStep 1: Collecting traces from Jaeger...")
    all_traces = []
    for service in SERVICES:
        traces = get_traces(service, limit=200, lookback="1h")
        all_traces.extend(traces)
        print(f"  Found {len(traces)} traces for {service}")
    
    all_traces = deduplicate_traces(all_traces)
    print(f"  Unique traces after deduplication: {len(all_traces)}")
    
    if not all_traces:
        print("ERROR: No traces found in Jaeger. Make sure:")
        print("  1. docker-compose up is running")
        print("  2. generate_traffic.py has been running")
        print("  3. Traces have been collected")
        return False
    
    # Step 2: Extract features
    print("\nStep 2: Extracting features from traces...")
    feature_matrix, healthy_feature_matrix, edges, service_metrics = extract_trace_features(all_traces)
    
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
    
    # Step 4: Create graph data (healthy reference graph for training)
    print("\nStep 4: Creating graph data...")
    healthy_graph = create_graph_data(healthy_feature_matrix, edges)
    observed_graph = create_graph_data(feature_matrix, edges)
    print(f"  Graph: {healthy_graph.num_nodes} services, {healthy_graph.edge_index.shape[1]} edges")
    
    # Step 5: Initialize and train GNN (all 3 heads)
    print("\nStep 5: Initializing GNN model...")
    torch.manual_seed(42)
    device = torch.device('cpu')  # Use CPU for compatibility
    model = ServiceAnomalyGNN(num_node_features=3, hidden_dim=64)
    model = model.to(device)
    
    # Multi-task losses:
    # - Autoencoder MSE on healthy reference graph (learns normal embeddings)
    # - BCE on root_cause_head using synthetic error-injection perturbations
    # - BCE on bottleneck_head using synthetic latency-spike perturbations
    recon_criterion = nn.MSELoss()
    bce_criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-5)
    
    base_x = healthy_graph.x.to(device)
    edge_index = healthy_graph.edge_index.to(device)
    num_nodes = healthy_graph.num_nodes
    
    print("Training GNN (autoencoder + root cause + bottleneck heads)...")
    model.train()
    
    num_epochs = 400
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        
        # 1) Normal / healthy graph pass: low reconstruction error, zero fault labels
        noise = torch.randn_like(base_x) * 0.01
        normal_x = torch.clamp(base_x + noise, 0.0, 1.0)
        normal_out = model(normal_x, edge_index)
        
        zeros = torch.zeros((num_nodes, 1), device=device)
        loss_recon = recon_criterion(
            normal_out['reconstruction_error'],
            zeros
        )
        loss_rc_norm = bce_criterion(normal_out['root_cause_scores'], zeros)
        loss_bn_norm = bce_criterion(normal_out['bottleneck_scores'], zeros)
        
        # 2) Faulty graph pass: inject synthetic error spike on a random service
        #    (and mild collateral error on callers so head focuses on the primary source)
        rc_x = base_x.clone()
        rc_targets = torch.zeros((num_nodes, 1), device=device)
        fault_idx = int(torch.randint(0, num_nodes, (1,)).item())
        error_spike = float(torch.empty(1).uniform_(0.08, 0.45).item())
        rc_x[fault_idx, 1] = min(rc_x[fault_idx, 1].item() + error_spike, 1.0)
        rc_targets[fault_idx, 0] = 1.0
        # Slight propagation noise on other nodes should remain lower
        if num_nodes > 1:
            other_idx = (fault_idx + 1) % num_nodes
            rc_x[other_idx, 1] = min(rc_x[other_idx, 1].item() + error_spike * 0.25, 1.0)
        rc_out = model(rc_x, edge_index)
        loss_rc_fault = bce_criterion(rc_out['root_cause_scores'], rc_targets)
        
        # 3) Bottleneck graph pass: inject synthetic latency spike on a random service
        bn_x = base_x.clone()
        bn_targets = torch.zeros((num_nodes, 1), device=device)
        slow_idx = int(torch.randint(0, num_nodes, (1,)).item())
        lat_spike = float(torch.empty(1).uniform_(0.25, 0.70).item())
        bn_x[slow_idx, 0] = min(bn_x[slow_idx, 0].item() + lat_spike, 1.0)
        bn_targets[slow_idx, 0] = 1.0
        bn_out = model(bn_x, edge_index)
        loss_bn_fault = bce_criterion(bn_out['bottleneck_scores'], bn_targets)
        
        loss = (
            2.0 * loss_recon
            + 0.5 * (loss_rc_norm + loss_bn_norm)
            + 1.0 * (loss_rc_fault + loss_bn_fault)
        )
        
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 100 == 0:
            print(
                f"  Epoch {epoch + 1}/{num_epochs} | Total: {loss.item():.4f} "
                f"| Recon: {loss_recon.item():.4f} "
                f"| RC: {(loss_rc_norm + loss_rc_fault).item():.4f} "
                f"| BN: {(loss_bn_norm + loss_bn_fault).item():.4f}"
            )
    
    print("Training complete!")
    
    # Calibrate healthy anomaly score baseline on unperturbed healthy graph
    model.eval()
    with torch.no_grad():
        healthy_eval = model(base_x, edge_index)
        healthy_recon_errors = healthy_eval['reconstruction_error'].squeeze(-1).numpy()
        baseline_anomaly_mean = float(healthy_eval['anomaly_scores'].mean().item())
        baseline_recon_mean = float(np.mean(healthy_recon_errors))
        baseline_recon_std = float(np.std(healthy_recon_errors))
    
    # Step 6: Save model and baseline
    print("\nStep 6: Saving model and baseline...")
    torch.save({
        'model_state': model.state_dict(),
        'feature_matrix': feature_matrix,
        'healthy_feature_matrix': healthy_feature_matrix,
        'edges': edges,
        'graph_data': observed_graph,
        'healthy_graph_data': healthy_graph,
        'baseline_recon_mean': baseline_recon_mean,
        'baseline_recon_std': baseline_recon_std,
        'baseline_anomaly_mean': baseline_anomaly_mean,
        'thresholds': {
            'anomaly': 0.5,
            'root_cause': 0.5,
            'bottleneck': 0.6,
        }
    }, MODEL_PATH)
    
    with open(BASELINE_PATH, 'wb') as f:
        pickle.dump(baseline_builder, f)
    
    print(f"  Model saved to {MODEL_PATH}")
    print(f"  Baseline saved to {BASELINE_PATH}")
    print(f"  Healthy baseline anomaly score (mean): {baseline_anomaly_mean:.3f}")
    
    # Step 7: Test on healthy reference vs observed live data
    print("\nStep 7: Validating on healthy baseline and live observed data...")
    with torch.no_grad():
        obs_output = model(observed_graph.x.to(device), observed_graph.edge_index.to(device))
    
    print("\nHealthy Reference Scores (expected low):")
    for idx, service in healthy_graph.idx_to_service.items():
        print(
            f"  {service}: anomaly={healthy_eval['anomaly_scores'][idx].item():.3f}, "
            f"root_cause={healthy_eval['root_cause_scores'][idx].item():.3f}, "
            f"bottleneck={healthy_eval['bottleneck_scores'][idx].item():.3f}"
        )
    
    print("\nObserved Live Data Scores:")
    for idx, service in observed_graph.idx_to_service.items():
        anomaly_score = obs_output['anomaly_scores'][idx].item()
        bottleneck_score = obs_output['bottleneck_scores'][idx].item()
        root_cause_score = obs_output['root_cause_scores'][idx].item()
        print(f"  {service}:")
        print(f"    Anomaly score: {anomaly_score:.3f}")
        print(f"    Bottleneck risk: {bottleneck_score:.3f}")
        print(f"    Root cause likelihood: {root_cause_score:.3f}")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE - GNN is ready for production")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    success = train_gnn()
    if not success:
        exit(1)
