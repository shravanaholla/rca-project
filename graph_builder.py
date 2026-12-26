import os
import requests
import numpy as np
from collections import defaultdict

JAEGER_URL = os.getenv("JAEGER_URL", "http://localhost:16686").rstrip("/")
SERVICES = [s.strip() for s in os.getenv("SERVICES", "order-service,payment-service,user-service").split(",") if s.strip()]

def get_traces(service, limit=100):
    resp = requests.get(f"{JAEGER_URL}/api/traces", params={
        "service": service,
        "limit": limit,
        "lookback": "1h"
    })
    return resp.json().get("data", [])

def build_graph():
    # Node features for each service: [avg_latency, error_rate, avg_spans]
    node_features = defaultdict(lambda: {"latencies": [], "errors": 0, "total": 0})

    # Edges: which service calls which
    edges = set()

    for service in SERVICES:
        traces = get_traces(service)
        print(f"Got {len(traces)} traces for {service}")

        for trace in traces:
            spans_by_id = {s["spanID"]: s for s in trace["spans"]}
            processes = trace.get("processes", {})

            for span in trace["spans"]:
                # Get service name from processID -> processes mapping
                process_id = span.get("processID")
                if not process_id or process_id not in processes:
                    continue
                
                process = processes[process_id]
                svc_name = process.get("serviceName", "unknown")
                duration_ms = span["duration"] / 1000  # microseconds to ms

                node_features[svc_name]["latencies"].append(duration_ms)
                node_features[svc_name]["total"] += 1

                # Check if this span has an error tag
                for tag in span.get("tags", []):
                    if tag["key"] == "error" and tag["value"] == True:
                        node_features[svc_name]["errors"] += 1

                # Build edges from parent-child span relationships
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

    # Convert to numpy feature matrix
    feature_matrix = {}
    for svc, data in node_features.items():
        avg_latency = np.mean(data[ "latencies"]) if data["latencies"] else 0
        error_rate = data["errors"] / data["total"] if data["total"] > 0 else 0
        avg_spans = len(data["latencies"]) / max(data["total"], 1)
        feature_matrix[svc] = [avg_latency, error_rate, avg_spans]
        print(f"{svc}: latency={avg_latency:.1f}ms, error_rate={error_rate:.2f}, spans={data['total']}")

    print(f"\nEdges (call relationships): {edges}")
    return feature_matrix, edges

if __name__ == "__main__":
    features, edges = build_graph()