import os
import requests
import torch
import pickle
import numpy as np
from collections import defaultdict
from datetime import datetime
import json

from gnn_model import ServiceAnomalyGNN, create_graph_data

JAEGER_URL = os.getenv("JAEGER_URL", "http://localhost:16686").rstrip("/")
SERVICES = [s.strip() for s in os.getenv("SERVICES", "order-service,payment-service,user-service").split(",") if s.strip()]
MODEL_PATH = os.getenv("MODEL_PATH", "trained_gnn_model.pt")
BASELINE_PATH = os.getenv("BASELINE_PATH", "normal_baseline.pkl")
REPORT_PATH = os.getenv("REPORT_PATH", "latest_rca_report.json")

class RCADetector:
    """
    Real-time Root Cause Analysis detector
    Uses trained GNN to detect anomalies and identify root causes
    """
    
    def __init__(self, model_path, baseline_path):
        self.device = torch.device('cpu')
        
        # Load trained model (weights_only=False needed for numpy objects in PyTorch 2.0+)
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model = ServiceAnomalyGNN(num_node_features=3, hidden_dim=64)
        self.model.load_state_dict(checkpoint['model_state'])
        self.model.to(self.device)
        self.model.eval()
        
        # Load baseline
        with open(baseline_path, 'rb') as f:
            self.baseline_builder = pickle.load(f)
        
        self.graph_data = checkpoint['graph_data']
        self.idx_to_service = self.graph_data.idx_to_service
        self.service_to_idx = self.graph_data.service_to_idx
        self.thresholds = checkpoint.get('thresholds', {
            'anomaly': 0.5,
            'root_cause': 0.5,
            'bottleneck': 0.6,
        })
        
        print("RCA Detector loaded successfully")
        print(f"Services: {list(self.idx_to_service.values())}")
    
    def get_recent_traces(self, lookback="15m", limit=50):
        """Get recent traces from Jaeger, deduplicated by traceID."""
        traces_by_id = {}
        for service in SERVICES:
            try:
                resp = requests.get(f"{JAEGER_URL}/api/traces", params={
                    "service": service,
                    "limit": limit,
                    "lookback": lookback
                }, timeout=5)
                traces = resp.json().get("data", [])
                for trace in traces:
                    tid = trace.get("traceID")
                    if tid and tid not in traces_by_id:
                        traces_by_id[tid] = trace
            except Exception as e:
                print(f"Error querying Jaeger: {e}")
        
        return list(traces_by_id.values())
    
    def extract_trace_metrics(self, traces):
        """Extract metrics from recent unique traces"""
        node_features = defaultdict(lambda: {
            "latencies": [],
            "errors": 0,
            "total": 0,
            "trace_ids": set()
        })
        edges = set()
        error_traces = []
        slow_traces = []
        
        for trace in traces:
            trace_id = trace.get("traceID")
            # Calculate trace duration from span start times and durations
            span_ends = []
            for s in trace["spans"]:
                start = s.get("startTime", 0)
                duration = s.get("duration", 0)
                span_ends.append(start + duration)
            
            if span_ends:
                trace_duration = (max(span_ends) - min(s.get("startTime", 0) for s in trace["spans"])) / 1000
            else:
                trace_duration = 0
            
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
                if trace_id is not None:
                    node_features[svc_name]["trace_ids"].add(trace_id)
                
                # Check for errors
                for tag in span.get("tags", []):
                    if tag["key"] == "error" and tag["value"] == True:
                        node_features[svc_name]["errors"] += 1
                        error_traces.append({
                            'trace_id': trace["traceID"],
                            'service': svc_name,
                            'duration': trace_duration,
                            'error_tag': tag.get("value")
                        })
                
                # Extract edges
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
            
            # Track slow traces
            if trace_duration > 500:
                # Get unique services in slow trace safely
                trace_services = set()
                for s in trace["spans"]:
                    proc_id = s.get("processID")
                    if proc_id and proc_id in processes:
                        proc = processes[proc_id]
                        trace_services.add(proc.get("serviceName", "unknown"))
                
                slow_traces.append({
                    'trace_id': trace["traceID"],
                    'duration': trace_duration,
                    'services': sorted(trace_services)
                })
        
        # Convert to feature matrix (matching train_gnn.py normalization)
        feature_matrix = {}
        for svc, data in node_features.items():
            if data["total"] == 0:
                continue
            
            avg_latency = float(np.mean(data["latencies"])) if data["latencies"] else 0.0
            error_rate = data["errors"] / data["total"] if data["total"] > 0 else 0.0
            num_traces = max(len(data["trace_ids"]), 1)
            avg_spans = data["total"] / num_traces
            
            normalized_latency = min(avg_latency / 500.0, 1.0)
            normalized_spans = min(avg_spans / 10.0, 1.0)
            
            feature_matrix[svc] = [normalized_latency, error_rate, normalized_spans]
        
        return feature_matrix, edges, error_traces, slow_traces
    
    def detect_anomalies(self):
        """
        Main detection pipeline:
        1. Get recent traces
        2. Extract metrics
        3. Score with GNN
        4. Identify anomalies, root causes, bottlenecks
        """
        
        print("\n" + "=" * 70)
        print("LAYER 2: REAL-TIME ANOMALY DETECTION & ROOT CAUSE ANALYSIS")
        print("=" * 70)
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        # Step 1: Get recent traces
        print("Step 1: Fetching recent traces from Jaeger...")
        traces = self.get_recent_traces(lookback="15m", limit=100)
        print(f"  Found {len(traces)} traces in last 15 minutes")
        
        if not traces:
            print("  No recent traces found")
            return
        
        # Step 2: Extract metrics
        print("\nStep 2: Extracting metrics from traces...")
        feature_matrix, edges, error_traces, slow_traces = self.extract_trace_metrics(traces)
        
        if not feature_matrix:
            print("  No metrics extracted")
            return
        
        print(f"  Services active: {list(feature_matrix.keys())}")
        print(f"  Service calls: {edges}")
        
        # Step 3: Create graph and score with GNN
        print("\nStep 3: Scoring with trained GNN model...")
        graph_data = create_graph_data(feature_matrix, edges)
        
        with torch.no_grad():
            output = self.model(graph_data.x, graph_data.edge_index, batch=None)
        
        # Step 4: Interpret results
        print("\n" + "=" * 70)
        print("ANOMALY DETECTION RESULTS")
        print("=" * 70)
        
        anomaly_threshold = self.thresholds.get('anomaly', 0.5)
        root_cause_threshold = self.thresholds.get('root_cause', 0.5)
        bottleneck_threshold = self.thresholds.get('bottleneck', 0.6)
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'overall_health': 'HEALTHY',
            'services': {},
            'anomalies': [],
            'root_causes': [],
            'bottleneck_warnings': [],
            'error_summary': [],
            'slow_trace_summary': []
        }
        
        # Analyze each service
        for idx, service in graph_data.idx_to_service.items():
            anomaly_score = output['anomaly_scores'][idx].item()
            bottleneck_score = output['bottleneck_scores'][idx].item()
            root_cause_score = output['root_cause_scores'][idx].item()
            
            baseline = self.baseline_builder.get_baseline(service)
            current_latency = feature_matrix[service][0] * 500  # denormalize
            current_error_rate = feature_matrix[service][1]
            
            status = 'NORMAL'
            
            print(f"\n{service.upper()}")
            print(f"  Current Metrics:")
            print(f"    Latency: {current_latency:.1f}ms (baseline: {baseline['latency']:.1f}ms)")
            print(f"    Error Rate: {current_error_rate:.2%}")
            
            # Check if anomalous
            if anomaly_score > anomaly_threshold:
                status = 'ANOMALY'
                results['anomalies'].append({
                    'service': service,
                    'score': anomaly_score,
                    'reason': 'Unexpected behavior detected'
                })
                print(f"  Status: ANOMALY DETECTED (score: {anomaly_score:.3f})")
            else:
                print(f"  Status: NORMAL (anomaly score: {anomaly_score:.3f})")
            
            # Check for root cause
            if root_cause_score > root_cause_threshold:
                results['root_causes'].append({
                    'service': service,
                    'score': root_cause_score,
                    'likely_cause': 'This service is likely the root cause of failures'
                })
                print(f"  Root Cause Likelihood: {root_cause_score:.3f} (HIGH)")
            else:
                print(f"  Root Cause Likelihood: {root_cause_score:.3f}")
            
            # Check for bottleneck
            if bottleneck_score > bottleneck_threshold:
                results['bottleneck_warnings'].append({
                    'service': service,
                    'score': bottleneck_score,
                    'latency': current_latency,
                    'error_rate': current_error_rate
                })
                print(f"  Bottleneck Risk: {bottleneck_score:.3f} (HIGH - will impact other services)")
            else:
                print(f"  Bottleneck Risk: {bottleneck_score:.3f}")
            
            results['services'][service] = {
                'status': status,
                'anomaly_score': anomaly_score,
                'bottleneck_score': bottleneck_score,
                'root_cause_score': root_cause_score,
                'latency': current_latency,
                'error_rate': current_error_rate
            }
        
        # Step 5: Error Analysis
        if error_traces:
            print("\n" + "=" * 70)
            print("ERROR ANALYSIS")
            print("=" * 70)
            
            error_by_service = defaultdict(list)
            for error_trace in error_traces:
                error_by_service[error_trace['service']].append(error_trace)
            
            for service, errors in error_by_service.items():
                unique_by_trace = {}
                for error in errors:
                    unique_by_trace.setdefault(error['trace_id'], error)
                print(f"\n{service}: {len(errors)} error span(s) across {len(unique_by_trace)} trace(s)")
                for error in list(unique_by_trace.values())[:3]:  # Show first 3 unique traces
                    print(f"  Trace {error['trace_id']}: duration={error['duration']:.0f}ms")
            
            unique_error_traces = {e['trace_id'] for e in error_traces}
            results['error_summary'] = {
                'total_errors': len(error_traces),
                'affected_trace_count': len(unique_error_traces),
                'error_rate': len(unique_error_traces) / max(len(traces), 1),
                'affected_services': list(error_by_service.keys())
            }
        
        # Step 6: Slow Trace Analysis
        if slow_traces:
            print("\n" + "=" * 70)
            print("SLOW TRACE ANALYSIS (>500ms)")
            print("=" * 70)
            print(f"Found {len(slow_traces)} slow traces")
            
            for slow_trace in slow_traces[:5]:  # Show first 5
                print(f"  Trace {slow_trace['trace_id']}: {slow_trace['duration']:.0f}ms")
                print(f"    Services involved: {', '.join(slow_trace['services'])}")
            
            results['slow_trace_summary'] = {
                'count': len(slow_traces),
                'avg_duration': float(np.mean([t['duration'] for t in slow_traces])),
                'services_in_slow_traces': sorted(set(s for t in slow_traces for s in t['services']))
            }
        
        # Overall Health
        print("\n" + "=" * 70)
        print("OVERALL SYSTEM HEALTH")
        print("=" * 70)
        
        if results['anomalies']:
            results['overall_health'] = 'ANOMALY'
            print("Status: ANOMALY DETECTED")
            print(f"Anomalies in {len(results['anomalies'])} service(s)")
        
        if results['root_causes']:
            results['overall_health'] = 'ROOT CAUSE IDENTIFIED'
            print("Likely Root Causes:")
            for rc in results['root_causes']:
                print(f"  - {rc['service']} (confidence: {rc['score']:.2%})")
        
        if results['bottleneck_warnings']:
            if results['overall_health'] == 'HEALTHY':
                results['overall_health'] = 'WARNING'
            print(f"Bottleneck Warnings: {len(results['bottleneck_warnings'])} service(s) at risk")
        
        if results['overall_health'] == 'HEALTHY':
            print("Status: HEALTHY - No anomalies detected")
        
        print("\n" + "=" * 70)
        
        return results

def main():
    """
    Main entry point for anomaly detection
    """
    try:
        detector = RCADetector(MODEL_PATH, BASELINE_PATH)
        results = detector.detect_anomalies()
        
        # Save results to file
        with open(REPORT_PATH, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nReport saved to {REPORT_PATH}")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Model not trained yet. Run: python train_gnn.py")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
