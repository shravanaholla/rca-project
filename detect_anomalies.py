import requests
import torch
import pickle
import numpy as np
from collections import defaultdict
from datetime import datetime
import json

from gnn_model import ServiceAnomalyGNN, create_graph_data

JAEGER_URL = "http://localhost:16686"
SERVICES = ["order-service", "payment-service", "user-service"]
MODEL_PATH = "trained_gnn_model.pt"
BASELINE_PATH = "normal_baseline.pkl"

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
        
        print("RCA Detector loaded successfully")
        print(f"Services: {list(self.idx_to_service.values())}")
    
    def get_recent_traces(self, lookback="15m", limit=50):
        """Get recent traces from Jaeger"""
        all_traces = []
        for service in SERVICES:
            try:
                resp = requests.get(f"{JAEGER_URL}/api/traces", params={
                    "service": service,
                    "limit": limit,
                    "lookback": lookback
                }, timeout=5)
                traces = resp.json().get("data", [])
                all_traces.extend(traces)
            except Exception as e:
                print(f"Error querying Jaeger: {e}")
        
        return all_traces
    
    def extract_trace_metrics(self, traces):
        """Extract metrics from recent traces"""
        node_features = defaultdict(lambda: {"latencies": [], "errors": 0, "total": 0})
        edges = set()
        error_traces = []
        slow_traces = []
        
        for trace in traces:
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
            has_error = False
            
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
                        has_error = True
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
                # Get services in slow trace safely
                trace_services = []
                for s in trace["spans"]:
                    proc_id = s.get("processID")
                    if proc_id and proc_id in processes:
                        proc = processes[proc_id]
                        trace_services.append(proc.get("serviceName", "unknown"))
                
                slow_traces.append({
                    'trace_id': trace["traceID"],
                    'duration': trace_duration,
                    'services': trace_services
                })
        
        # Convert to feature matrix
        feature_matrix = {}
        for svc, data in node_features.items():
            if data["total"] == 0:
                continue
            
            avg_latency = np.mean(data["latencies"]) if data["latencies"] else 0
            error_rate = data["errors"] / data["total"] if data["total"] > 0 else 0
            avg_spans = len(data["latencies"]) / max(data["total"], 1)
            
            normalized_latency = min(avg_latency / 500.0, 1.0)
            normalized_spans = min(avg_spans / 5.0, 1.0)
            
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
        
        anomaly_threshold = 0.5
        bottleneck_threshold = 0.6
        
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
            if root_cause_score > anomaly_threshold:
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
                print(f"\n{service}: {len(errors)} errors detected")
                for error in errors[:3]:  # Show first 3
                    print(f"  Trace {error['trace_id']}: duration={error['duration']:.0f}ms")
            
            results['error_summary'] = {
                'total_errors': len(error_traces),
                'error_rate': len(error_traces) / max(len(traces), 1),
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
                'avg_duration': np.mean([t['duration'] for t in slow_traces]),
                'services_in_slow_traces': list(set([s for t in slow_traces for s in t['services']]))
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
        with open('latest_rca_report.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        print("\nReport saved to latest_rca_report.json")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Model not trained yet. Run: python train_gnn.py")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
