# Complete RCA System Architecture with AI Models

## Visual Block Diagram (Mermaid Format)

```mermaid
graph TB
    subgraph Layer0["LAYER 0: Application Services"]
        OS["Order Service<br/>(Port 5000)"]
        PS["Payment Service<br/>(Port 5001)"]
        US["User Service<br/>(Port 5002)"]
        
        OS -->|HTTP Call| PS
        OS -->|HTTP Call| US
    end
    
    subgraph Layer1["LAYER 1: Observability Infrastructure"]
        OTEL["OpenTelemetry Instrumentation<br/>- FlaskInstrumentor<br/>- RequestsInstrumentor<br/>- Span Creation"]
        COLLECTOR["OTEL Collector<br/>Port 4317/4318<br/>- Receive Traces<br/>- Batch Processing<br/>- Forward to Jaeger"]
        JAEGER["Jaeger Backend<br/>Port 16686<br/>- Store Traces<br/>- Query API<br/>- Visualization UI"]
        
        OS --> OTEL
        PS --> OTEL
        US --> OTEL
        
        OTEL -->|gRPC Spans| COLLECTOR
        COLLECTOR -->|Forward| JAEGER
    end
    
    subgraph Layer2["LAYER 2: GNN-Based RCA System"]
        TRAFFIC["Traffic Generator<br/>generate_traffic.py<br/>- Send requests<br/>- Create load"]
        
        GB["Graph Builder<br/>graph_builder.py<br/>- Query Jaeger API<br/>- Extract traces<br/>- Build service graph"]
        
        TRAIN["Training Pipeline<br/>train_gnn.py"]
        
        subgraph GNNCOMP["Graph Neural Network Components"]
            GCN1["GCN Layer 1<br/>Learn Service<br/>Embeddings"]
            GCN2["GCN Layer 2<br/>Refine<br/>Embeddings"]
            GAT["GAT Layer<br/>Attention<br/>Weights"]
            ENC["Encoder<br/>Compress to<br/>Latent Space"]
            DEC["Decoder<br/>Reconstruct<br/>Embeddings"]
            HEAD1["Head 1<br/>Anomaly<br/>Detector"]
            HEAD2["Head 2<br/>Root Cause<br/>Classifier"]
            HEAD3["Head 3<br/>Bottleneck<br/>Predictor"]
            
            GCN1 --> GCN2
            GCN2 --> GAT
            GCN2 --> ENC
            ENC --> DEC
            GAT --> HEAD2
            DEC --> HEAD1
            GCN2 --> HEAD3
        end
        
        INF["Inference Pipeline<br/>detect_anomalies.py"]
        
        TRAFFIC -->|Requests| Layer0
        Layer0 -->|Traces| JAEGER
        
        JAEGER -->|Traces| GB
        
        GB -->|Features + Graph| TRAIN
        TRAIN -->|Training| GNNCOMP
        GNNCOMP -->|Trained Weights| SAVEMODEL["Save Model<br/>trained_gnn_model.pt<br/>normal_baseline.pkl"]
        
        JAEGER -->|Recent Traces| INF
        SAVEMODEL -->|Load Model| INF
        INF -->|Score Services| GNNCOMP
        
        INF -->|Generate Report| REPORT["RCA Report<br/>latest_rca_report.json<br/>- Anomaly Scores<br/>- Root Causes<br/>- Bottlenecks<br/>- Error Summary"]
    end
    
    subgraph Layer3["LAYER 3: Output & Actions (Future)"]
        ALERT["Alert System<br/>- Slack/Email<br/>- PagerDuty<br/>- Custom Webhooks"]
        REMEDY["Remediation<br/>- Restart Service<br/>- Scale Service<br/>- Auto-heal"]
        DASH["Dashboard<br/>- Real-time Scores<br/>- Historical Trends<br/>- Predictions"]
        
        REPORT -->|Anomalies| ALERT
        REPORT -->|Root Causes| REMEDY
        REPORT -->|Metrics| DASH
    end
    
    style Layer0 fill:#e1f5ff
    style Layer1 fill:#fff3e0
    style Layer2 fill:#f3e5f5
    style Layer3 fill:#e8f5e9
    style GNNCOMP fill:#ede7f6
```

---

## Detailed Architecture Breakdown

### LAYER 0: Application Services

```
┌─────────────────────────────────────────────────────────────┐
│ LAYER 0: MICROSERVICES (Your Business Logic)                │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐   │
│  │ Order        │    │ Payment      │    │ User         │   │
│  │ Service      │    │ Service      │    │ Service      │   │
│  │ Port 5000    │    │ Port 5001    │    │ Port 5002    │   │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘   │
│         │                   ▲                   ▲            │
│         │                   │                   │            │
│         └───────────────────┴───────────────────┘            │
│             Service Dependency Calls                        │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

### LAYER 1: Observability Infrastructure

```
┌──────────────────────────────────────────────────────────────────┐
│ LAYER 1: TRACE COLLECTION & STORAGE                              │
├──────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌─ Services ─────────────────────────────────────────────────┐  │
│  │ Every Flask route & HTTP call is instrumented             │  │
│  │                                                             │  │
│  │  FlaskInstrumentor                                          │  │
│  │  ├─ Wraps @app.route()                                     │  │
│  │  └─ Creates span per request                              │  │
│  │                                                             │  │
│  │  RequestsInstrumentor                                       │  │
│  │  ├─ Wraps requests.get/post                               │  │
│  │  ├─ Creates span per outgoing call                        │  │
│  │  └─ Propagates trace context (headers)                    │  │
│  └──────────────┬──────────────────────────────────────────┘  │
│                 │ gRPC (Port 4317) or HTTP (Port 4318)         │
│                 ▼                                               │
│  ┌─ OTEL Collector ─────────────────────────────────────────┐  │
│  │ Receives spans from all services                          │  │
│  │ ├─ Batch Processor: Buffers spans                        │  │
│  │ ├─ Timeout: 1 second                                      │  │
│  │ ├─ Batch Size: 1024 spans                                 │  │
│  │ └─ Then forwards to Jaeger                                │  │
│  └──────────────┬──────────────────────────────────────────┘  │
│                 │ gRPC (Port 14250)                             │
│                 ▼                                               │
│  ┌─ Jaeger Backend (All-in-One) ────────────────────────────┐  │
│  │ ├─ Collector: Receives spans from OTEL Collector         │  │
│  │ ├─ Query: API for searching traces                        │  │
│  │ ├─ Storage: In-memory trace storage                       │  │
│  │ └─ UI: Web interface at localhost:16686                   │  │
│  └──────────────┬──────────────────────────────────────────┘  │
│                 │ HTTP REST API                                 │
│                 │ (http://localhost:16686/api/traces)           │
└─────────────────┼──────────────────────────────────────────────┘
                  │ Query traces here
                  ▼
```

---

### LAYER 2: Machine Learning & RCA

```
┌────────────────────────────────────────────────────────────────────────────┐
│ LAYER 2: GRAPH NEURAL NETWORK FOR ROOT CAUSE ANALYSIS                      │
└────────────────────────────────────────────────────────────────────────────┘

┌─ PHASE A: TRAINING ──────────────────────────────────────────────────────┐
│                                                                           │
│  Step 1: Data Collection (train_gnn.py)                                  │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ Query Jaeger API:                                                │   │
│  │ GET /api/traces?service=order-service&limit=200&lookback=1h    │   │
│  │ GET /api/traces?service=payment-service&limit=200              │   │
│  │ GET /api/traces?service=user-service&limit=200                 │   │
│  │                                                                  │   │
│  │ Result: ~600 traces representing "normal operation"            │   │
│  └──────────────┬───────────────────────────────────────────────────┘   │
│                 ▼                                                        │
│  Step 2: Feature Extraction                                             │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ For each service in each trace:                                 │   │
│  │                                                                  │   │
│  │ Feature 1: Latency (normalized)                                 │   │
│  │   actual_latency / 500ms → 0.0-1.0                             │   │
│  │   Example: 50ms → 0.10, 250ms → 0.50, 500ms → 1.00            │   │
│  │                                                                  │   │
│  │ Feature 2: Error Rate (0-100% → 0.0-1.0)                       │   │
│  │   errors / total_requests → 0.0-1.0                            │   │
│  │   Example: 2% → 0.02, 15% → 0.15, 100% → 1.00                │   │
│  │                                                                  │   │
│  │ Feature 3: Span Count (normalized)                             │   │
│  │   span_count / 5 → 0.0-1.0                                     │   │
│  │   Example: 1 span → 0.20, 3 spans → 0.60, 5 spans → 1.00      │   │
│  │                                                                  │   │
│  │ Result: Feature matrix                                          │   │
│  │   order-service:   [0.27, 0.034, 0.60]                         │   │
│  │   payment-service: [0.094, 0.15, 0.40]                         │   │
│  │   user-service:    [0.168, 0.008, 0.40]                        │   │
│  └──────────────┬───────────────────────────────────────────────────┘   │
│                 ▼                                                        │
│  Step 3: Service Dependency Graph                                       │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ From trace parent-child relationships:                          │   │
│  │                                                                  │   │
│  │ Nodes (services):                                               │   │
│  │   ├─ order-service                                              │   │
│  │   ├─ payment-service                                            │   │
│  │   └─ user-service                                               │   │
│  │                                                                  │   │
│  │ Edges (calls):                                                  │   │
│  │   ├─ order-service → payment-service                            │   │
│  │   └─ order-service → user-service                               │   │
│  │                                                                  │   │
│  │ Graph structure:                                                │   │
│  │        ┌──────────────────┐                                    │   │
│  │        │ order-service    │                                    │   │
│  │        │ [0.27,0.034,0.6] │                                    │   │
│  │        └────┬──────────┬───┘                                    │   │
│  │             │          │                                        │   │
│  │             ▼          ▼                                        │   │
│  │  ┌──────────────────┐  ┌──────────────────┐                   │   │
│  │  │ payment-service  │  │ user-service     │                   │   │
│  │  │[0.094,0.15,0.4]  │  │ [0.168,0.008,.4] │                   │   │
│  │  └──────────────────┘  └──────────────────┘                   │   │
│  └──────────────┬───────────────────────────────────────────────────┘   │
│                 ▼                                                        │
│  Step 4: Create Baseline (Normal Behavior Profile)                      │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ Calculate statistics for each service:                          │   │
│  │                                                                  │   │
│  │ order-service:                                                  │   │
│  │   avg_latency: 136.2ms                                         │   │
│  │   std_latency: 45.3ms                                          │   │
│  │   avg_error_rate: 3.4%                                         │   │
│  │                                                                  │   │
│  │ payment-service:                                               │   │
│  │   avg_latency: 46.8ms                                          │   │
│  │   std_latency: 12.1ms                                          │   │
│  │   avg_error_rate: 2.1%                                         │   │
│  │                                                                  │   │
│  │ user-service:                                                  │   │
│  │   avg_latency: 84.0ms                                          │   │
│  │   std_latency: 18.5ms                                          │   │
│  │   avg_error_rate: 0.8%                                         │   │
│  │                                                                  │   │
│  │ Saved to: normal_baseline.pkl                                  │   │
│  └──────────────┬───────────────────────────────────────────────────┘   │
│                 ▼                                                        │
│  Step 5: Initialize GNN Model                                           │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │                                                                  │   │
│  │  ServiceAnomalyGNN(num_node_features=3, hidden_dim=64)          │   │
│  │                                                                  │   │
│  │  Components:                                                    │   │
│  │  ├─ GCN Layer 1: in=3, out=64                                  │   │
│  │  ├─ GCN Layer 2: in=64, out=64                                 │   │
│  │  ├─ GAT Layer: 4 attention heads                               │   │
│  │  ├─ Encoder: 64→32→16                                          │   │
│  │  ├─ Decoder: 16→32→64                                          │   │
│  │  ├─ Anomaly Head: 64→1 (sigmoid)                               │   │
│  │  ├─ Root Cause Head: (64+64)→64→1 (sigmoid)                    │   │
│  │  └─ Bottleneck Head: 64→32→1 (sigmoid)                         │   │
│  │                                                                  │   │
│  │  Parameters: ~8,500 learnable weights                           │   │
│  └──────────────┬───────────────────────────────────────────────────┘   │
│                 ▼                                                        │
│  Step 6: Training Loop (100 epochs)                                     │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ For epoch = 1 to 100:                                           │   │
│  │                                                                  │   │
│  │   1. Forward pass:                                              │   │
│  │      x = input features [3 services × 3 features]              │   │
│  │      edge_index = graph edges                                  │   │
│  │      output = model(x, edge_index)                             │   │
│  │                                                                  │   │
│  │   2. Calculate loss (autoencoder reconstruction error):         │   │
│  │      loss = MSE(reconstruction_error, target=0)                │   │
│  │                                                                  │   │
│  │   3. Backward pass:                                             │   │
│  │      loss.backward()                                            │   │
│  │                                                                  │   │
│  │   4. Update weights:                                            │   │
│  │      optimizer.step()  (Adam optimizer, lr=0.001)              │   │
│  │                                                                  │   │
│  │   5. Every 20 epochs print loss                                 │   │
│  │                                                                  │   │
│  │ Result: GNN learns to reconstruct normal service patterns      │   │
│  └──────────────┬───────────────────────────────────────────────────┘   │
│                 ▼                                                        │
│  Step 7: Save Model                                                     │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ torch.save({                                                    │   │
│  │   'model_state': model.state_dict(),                            │   │
│  │   'feature_matrix': feature_matrix,                             │   │
│  │   'edges': edges,                                               │   │
│  │   'graph_data': graph_data                                      │   │
│  │ }, 'trained_gnn_model.pt')                                      │   │
│  │                                                                  │   │
│  │ pickle.dump(baseline_builder, 'normal_baseline.pkl')            │   │
│  │                                                                  │   │
│  │ Ready for inference!                                            │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                                                           │
└───────────────────────────────────────────────────────────────────────────┘


┌─ PHASE B: GNN MODEL ARCHITECTURE (What we train) ──────────────────────┐
│                                                                          │
│  Input: Feature Matrix (3 services × 3 features each)                   │
│  ┌─────────────────────────────────────────────────┐                   │
│  │ order-service:   [0.27, 0.034, 0.60]            │                   │
│  │ payment-service: [0.094, 0.15, 0.40]            │                   │
│  │ user-service:    [0.168, 0.008, 0.40]           │                   │
│  └────────────────────┬────────────────────────────┘                   │
│                       │                                                 │
│                       ▼                                                 │
│  ┌──────────────────────────────────────────────────┐                  │
│  │ GCN Layer 1 (Graph Convolutional Network)        │                  │
│  │ ├─ Input: x (3×3), edge_index (2×2 edges)      │                  │
│  │ ├─ Operation:                                   │                  │
│  │ │   For each node:                              │                  │
│  │ │   aggregate = sum(neighbor_features)         │                  │
│  │ │   output = W * concat(node, aggregate)       │                  │
│  │ ├─ ReLU activation                             │                  │
│  │ ├─ Dropout (p=0.2)                             │                  │
│  │ └─ Output: x (3×64 embeddings)                 │                  │
│  └────────────────────┬────────────────────────────┘                  │
│                       │                                                 │
│                       ▼                                                 │
│  ┌──────────────────────────────────────────────────┐                  │
│  │ GCN Layer 2 (Refinement)                         │                  │
│  │ ├─ Input: x (3×64), edge_index (2×2)           │                  │
│  │ ├─ Same operation as Layer 1                    │                  │
│  │ ├─ ReLU activation                             │                  │
│  │ └─ Output: x (3×64 refined embeddings)         │                  │
│  └─┬──────────────────┬──────────────────────────┬─┘                  │
│   │                  │                          │                      │
│   │ (goes to GAT)    │ (goes to Autoencoder)   │ (goes to Bottleneck) │
│   │                  │                          │                      │
│   ▼                  ▼                          ▼                      │
│  ┌──────────────┐  ┌──────────────────────┐  ┌──────────────┐        │
│  │ GAT Layer    │  │ Encoder             │  │ Bottleneck   │        │
│  │ (Attention)  │  │ 64→32→16            │  │ Head         │        │
│  │ 4 heads      │  │ (Compress)          │  │ 64→32→1      │        │
│  │             │  │                      │  │              │        │
│  │ Output:      │  └──────────┬──────────┘  │ Output:      │        │
│  │ x_attn(3×64) │             │             │ score 0-1    │        │
│  │              │             ▼             │              │        │
│  │              │  ┌──────────────────────┐ │              │        │
│  │              │  │ Decoder             │ │              │        │
│  │              │  │ 16→32→64            │ │              │        │
│  │              │  │ (Reconstruct)       │ │              │        │
│  │              │  │                      │ │              │        │
│  │              │  │ Output:              │ │              │        │
│  │              │  │ reconstructed(3×64)  │ │              │        │
│  │              │  └──────────┬──────────┘ │              │        │
│  └────────┬─────┘             │            └──────┬───────┘        │
│           │                   │                   │                 │
│           │ (combine)         │ (calc error)      │                 │
│           ▼                   ▼                   ▼                 │
│  ┌────────────────┐  ┌─────────────────────┐ ┌──────────────┐     │
│  │ Root Cause     │  │ Anomaly Head        │ │ Outputs      │     │
│  │ Head           │  │ sigmoid(error)      │ │              │     │
│  │ Concat(x,x_attn) │ │                     │ │ 3 scores:    │     │
│  │ 128→64→1       │  │ Output: score 0-1   │ │ ├ anomaly    │     │
│  │                │  │                     │ │ ├ root_cause │     │
│  │ Output:        │  │ (0=normal, 1=anom)  │ │ └ bottleneck │     │
│  │ score 0-1      │  └─────────────────────┘ └──────────────┘     │
│  └────────────────┘                                                 │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘


┌─ PHASE C: INFERENCE (detect_anomalies.py) ──────────────────────────┐
│                                                                       │
│  Step 1: Load Trained Model                                          │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ torch.load('trained_gnn_model.pt', weights_only=False)      │    │
│  │ └─ Loads all learned weights and parameters                 │    │
│  │                                                              │    │
│  │ pickle.load('normal_baseline.pkl')                          │    │
│  │ └─ Loads normal behavior profile                            │    │
│  └───────────────────┬─────────────────────────────────────────┘    │
│                      ▼                                               │
│  Step 2: Get Recent Traces                                          │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ Query Jaeger: GET /api/traces?lookback=15m&limit=100       │    │
│  │ Returns: 300 traces from last 15 minutes                    │    │
│  └───────────────────┬─────────────────────────────────────────┘    │
│                      ▼                                               │
│  Step 3: Extract Current Metrics                                    │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ Same as training: Extract [latency, error_rate, span_count] │   │
│  │                                                              │    │
│  │ Current:                                                    │    │
│  │   order-service:   [0.27, 0.034, 0.60]  (similar to train) │    │
│  │   payment-service: [0.094, 0.147, 0.40] (error rate UP!)   │    │
│  │   user-service:    [0.162, 0.000, 0.40] (similar)          │    │
│  └───────────────────┬─────────────────────────────────────────┘    │
│                      ▼                                               │
│  Step 4: Pass Through GNN                                           │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ model.eval()  # Set to evaluation mode                      │    │
│  │ with torch.no_grad():                                       │    │
│  │   output = model(current_features, graph_edges)            │    │
│  │                                                              │    │
│  │ Output includes:                                            │    │
│  │   - anomaly_scores (3×1): [0.506, 0.506, 0.507]            │    │
│  │   - root_cause_scores (3×1): [0.507, 0.507, 0.507]        │    │
│  │   - bottleneck_scores (3×1): [0.478, 0.478, 0.478]        │    │
│  │   - reconstruction_error (3×1)                              │    │
│  └───────────────────┬─────────────────────────────────────────┘    │
│                      ▼                                               │
│  Step 5: Compare to Baseline                                        │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ For payment-service:                                        │    │
│  │   baseline_latency: 46.8ms                                 │    │
│  │   current_latency: 46.9ms    ✓ Normal                       │    │
│  │                                                              │    │
│  │   baseline_error_rate: 2.1%                                │    │
│  │   current_error_rate: 14.7%   ✗ ANOMALY! (7× higher!)     │    │
│  │                                                              │    │
│  │   Deviation: (14.7 - 2.1) / baseline_std = z-score        │    │
│  │                                                              │    │
│  │ Analysis: Error rate spiked unexpectedly                   │    │
│  │ Conclusion: ANOMALY DETECTED                               │    │
│  └───────────────────┬─────────────────────────────────────────┘    │
│                      ▼                                               │
│  Step 6: Generate RCA Report                                        │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ For each service:                                           │    │
│  │   - Status: NORMAL / ANOMALY                                │    │
│  │   - Scores: anomaly, root_cause, bottleneck (0-1)          │    │
│  │   - Metrics: current latency, error_rate                   │    │
│  │                                                              │    │
│  │ System-level:                                               │    │
│  │   - Overall Health: HEALTHY / ANOMALY / ROOT CAUSE         │    │
│  │   - Anomaly list: which services are abnormal              │    │
│  │   - Root causes: which services caused failures            │    │
│  │   - Bottlenecks: which services are bottlenecks            │    │
│  │   - Error summary: total errors, affected services         │    │
│  │   - Slow trace summary: traces >500ms                      │    │
│  │                                                              │    │
│  │ Output: latest_rca_report.json                              │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                                                       │
└───────────────────────────────────────────────────────────────────────┘
```

---

### LAYER 3: Output & Automation (Future)

```
┌────────────────────────────────────────────────────────────────┐
│ LAYER 3: AUTOMATED ACTIONS & VISUALIZATION                    │
├────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Input: latest_rca_report.json                                 │
│  │                                                              │
│  ├─ Alert System                                               │
│  │  ├─ Check anomalies list                                   │
│  │  ├─ If anomalies exist → Send Slack message                │
│  │  ├─ Include: anomaly type, affected service, confidence   │
│  │  └─ Example: "Payment-service anomaly detected (50.7%)"   │
│  │                                                              │
│  ├─ Remediation Engine                                         │
│  │  ├─ Check root_causes list                                 │
│  │  ├─ If root_cause score > 0.7:                            │
│  │  │  ├─ Restart service: docker restart payment-service   │
│  │  │  ├─ Scale service: kubectl scale --replicas=3         │
│  │  │  └─ Log action: Added to incident history              │
│  │  └─ Track: Did restart fix the problem?                   │
│  │                                                              │
│  └─ Dashboard                                                  │
│     ├─ Real-time scores per service                           │
│     ├─ Historical trend graphs                                │
│     ├─ Prediction: Will service fail in next 5 min?           │
│     └─ Heatmap: Service correlations                          │
│                                                                 │
└────────────────────────────────────────────────────────────────┘
```

---

## Complete Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         COMPLETE RCA SYSTEM FLOW                             │
└─────────────────────────────────────────────────────────────────────────────┘

TIME: T=0 (System Running)
│
├─ Order Service receives request
│  ├─ Creates span "GET /order"
│  ├─ Calls payment-service (creates "requests.get" span with trace context)
│  ├─ Calls user-service (creates "requests.get" span with trace context)
│  └─ All spans marked with same traceID: abc123def456
│
├─ Payment Service processes payment
│  ├─ Receives request with X-Trace-ID header (trace context propagation)
│  ├─ Creates child spans under same trace
│  └─ 15% of the time, returns error (by design)
│
├─ User Service fetches user
│  ├─ Receives request with X-Trace-ID header
│  ├─ Creates child spans
│  └─ 20% of the time, slow query (0.4s delay)
│
├─ OpenTelemetry Instrumentation captures all of this
│  └─ Each service sends spans to OTEL Collector (port 4317)
│
├─ OTEL Collector receives spans
│  ├─ Batches them (timeout=1s or 1024 spans)
│  └─ Forwards batch to Jaeger (port 14250)
│
└─ Jaeger stores trace in memory
   └─ Entire trace ABC123 is now queryable via API


TIME: T=5minutes (After collecting traces)
│
├─ python train_gnn.py runs
│  ├─ Queries Jaeger for ~200 traces
│  ├─ Extracts features: [latency, error_rate, span_count]
│  ├─ Builds service dependency graph
│  ├─ Creates baseline profile
│  ├─ Initializes GNN model (8,500 parameters)
│  ├─ Training loop: 100 epochs
│  │  ├─ Forward pass: GCN1 → GCN2 → Autoencoder
│  │  ├─ Backward pass: loss.backward()
│  │  └─ Update weights: optimizer.step()
│  ├─ Saves: trained_gnn_model.pt + normal_baseline.pkl
│  └─ GNN has now learned "what normal looks like"


TIME: T=ongoing (Continuous monitoring)
│
├─ generate_traffic.py continues sending requests
│  └─ Traces keep accumulating in Jaeger
│
├─ python detect_anomalies.py runs (every 5 min in production)
│  ├─ Loads trained GNN model and baseline
│  ├─ Queries Jaeger for recent traces (last 15 min)
│  ├─ Extracts current metrics
│  ├─ Passes through GNN:
│  │  ├─ GCN layers: Learn current embeddings
│  │  ├─ Autoencoder: Try to reconstruct
│  │  ├─ High error? → Anomaly detected
│  │  ├─ Attention: Which service is root cause?
│  │  └─ Output 3 scores per service (0-1)
│  ├─ Compares to baseline:
│  │  ├─ Payment error rate: 14.7% vs 2.1% baseline
│  │  ├─ Deviation detected: ANOMALY
│  │  └─ Root cause: Payment-service (50.7% confidence)
│  ├─ Identifies errors and slow traces
│  └─ Generates latest_rca_report.json
│
├─ RCA Report shows:
│  ├─ payment-service: anomaly_score=0.506, root_cause_score=0.507
│  ├─ order-service: cascading failures (appears in anomaly list)
│  ├─ user-service: normal
│  ├─ Total 126 errors in payment-service
│  └─ Overall health: ROOT CAUSE IDENTIFIED
│
└─ (In future Layer 3):
   ├─ Alert system sends Slack: "Payment-service root cause (50.7%)"
   ├─ Remediation: Restart payment-service
   ├─ Monitor: Error rate drops from 14.7% to 2.1%
   └─ Dashboard shows recovery
```

---

## GNN Component Details

### GCN (Graph Convolutional Network) Layer

```
Input: Service Features (3 services × 3 features)
       Graph Edges (2 calls)

For each service node:
  ┌─────────────────────────────────────┐
  │ 1. Get its features                 │
  │    [0.27, 0.034, 0.60]  (order)    │
  │                                     │
  │ 2. Aggregate neighbors               │
  │    payment: [0.094, 0.15, 0.40]     │
  │    user:    [0.168, 0.008, 0.40]    │
  │    sum = [0.262, 0.158, 0.80]       │
  │                                     │
  │ 3. Combine node + aggregate          │
  │    concat = [0.27, 0.034, 0.60,     │
  │              0.262, 0.158, 0.80]    │
  │                                     │
  │ 4. Apply weight matrix (learned)    │
  │    output = W @ concat              │
  │    → 64-dimensional embedding       │
  │                                     │
  │ 5. Apply ReLU & Dropout             │
  │    output = dropout(relu(output))   │
  └─────────────────────────────────────┘

Result: Each service has 64-dimensional "embedding"
        capturing its features + relationship to neighbors
```

### Autoencoder (Anomaly Detection)

```
Encoder (compress):
  Input: 64-dim embedding
    ↓
  Dense(64→32): 32 neurons
    ↓
  Dense(32→16): 16 neurons (latent space)
    ↓
  Output: 16-dim compressed representation

Decoder (reconstruct):
  Input: 16-dim compressed
    ↓
  Dense(16→32): 32 neurons
    ↓
  Dense(32→64): 64 neurons
    ↓
  Output: 64-dim reconstructed embedding

Loss = MSE(reconstructed, original)
  - Normal pattern: low MSE (can reconstruct well)
  - Anomalous pattern: high MSE (can't reconstruct)

Anomaly Score = sigmoid(MSE)
  - Low MSE → score ~0 (normal)
  - High MSE → score ~1 (anomaly)
```

### Attention Mechanism (Root Cause)

```
When order-service fails:
  Check each service: "Are you the cause?"

Service embeddings:
  order:   64-dim vector
  payment: 64-dim vector
  user:    64-dim vector

Attention Query: "What caused the failure?"
  - Focus on payment-service edge
  - Weight: payment → order is 0.75 (high attention)
  - Interpretation: "payment-service's behavior strongly affects order"

Result:
  If payment-service has error rate spike
  AND attention weight is high (0.75)
  AND error spike correlates with order failures
  → root_cause_score += 0.75

Final: root_cause_score = 0.507 (high likelihood)
```

---

## Summary: What Each File Does

```
┌─ Infrastructure Files ─────────────────────────────────┐
│ docker-compose.yml                                     │
│   └─ Starts: Jaeger, OTEL, Order, Payment, User      │
│                                                        │
│ services/*/Dockerfile                                  │
│   └─ Builds: Python Flask images                       │
│                                                        │
│ services/*/app.py                                      │
│   └─ OpenTelemetry instrumentation + business logic   │
│                                                        │
│ otel-collector/config.yaml                             │
│   └─ OTEL configuration (batching, export)            │
└────────────────────────────────────────────────────────┘

┌─ Trace Generation ─────────────────────────────────────┐
│ generate_traffic.py                                    │
│   └─ Sends requests to order-service every 0.5-2s    │
│                                                        │
│ graph_builder.py                                       │
│   └─ Queries Jaeger, builds service dependency graph  │
└────────────────────────────────────────────────────────┘

┌─ GNN RCA System ─────────────────────────────────────────┐
│ gnn_model.py (230 lines)                               │
│   ├─ ServiceAnomalyGNN class                           │
│   ├─ GCN + GAT + Autoencoder + 3 classification heads  │
│   ├─ NormalProfileBuilder: stores baseline             │
│   └─ create_graph_data: converts traces to PyTorch    │
│                                                        │
│ train_gnn.py (200 lines)                               │
│   ├─ Query Jaeger for 200 historical traces           │
│   ├─ Extract features & build graph                   │
│   ├─ Train GNN on "normal" traces (100 epochs)        │
│   └─ Save: trained_gnn_model.pt + normal_baseline.pkl │
│                                                        │
│ detect_anomalies.py (350+ lines)                       │
│   ├─ Load trained model                               │
│   ├─ Query recent traces (15 min)                     │
│   ├─ Extract current metrics                          │
│   ├─ Score with GNN (3 scores per service)            │
│   ├─ Generate RCA report                              │
│   └─ Save: latest_rca_report.json                     │
└────────────────────────────────────────────────────────┘
```

---

End of Architecture Diagram Documentation
