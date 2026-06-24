LAYER 2: GRAPH NEURAL NETWORK - ROOT CAUSE ANALYSIS SYSTEM

This layer provides automated anomaly detection, root cause identification, and bottleneck prediction
using a trained Graph Neural Network (GNN) on your microservices traces.

================================================================
ARCHITECTURE
================================================================

Layer 1 (Infrastructure - Already Running):
  - Docker containers (microservices)
  - OpenTelemetry collector
  - Jaeger backend
  - Traffic generator

Layer 2 (GNN RCA System - NEW):
  - graph_builder.py: Extract traces from Jaeger, build service graph
  - gnn_model.py: Define GNN architecture with 3 detection heads
  - train_gnn.py: Train the GNN on historical traces
  - detect_anomalies.py: Real-time anomaly detection and RCA

Layer 3+ (Automation - Future):
  - Alert system
  - Automated remediation
  - Dashboard integration

================================================================
QUICK START
================================================================

Prerequisites:
  1. docker-compose up (Layer 1 running)
  2. python generate_traffic.py (generating traces)
  3. Wait 2-5 minutes for traces to accumulate

Step 1: Install GNN dependencies
  pip install -r gnn_requirements.txt

Step 2: Train the GNN on historical traces
  python train_gnn.py

Output:
  - trained_gnn_model.pt (trained model weights)
  - normal_baseline.pkl (normal behavior profiles)

Step 3: Run real-time anomaly detection
  python detect_anomalies.py

Output:
  - latest_rca_report.json (detailed analysis)
  - Console report with anomalies, root causes, bottlenecks

Step 4 (Optional): Repeat detection to track system changes
  python detect_anomalies.py

================================================================
HOW IT WORKS
================================================================

1. TRAINING PHASE (train_gnn.py):

   Input:  Historical traces from Jaeger (100-200 traces)
   
   Process:
     - Query Jaeger API for all traces
     - Extract metrics per service: [latency, error_rate, span_count]
     - Build service dependency graph (edges = who calls whom)
     - Create "normal profile" - what healthy looks like
     - Train GNN autoencoder to reconstruct normal patterns
     - GNN learns: "When services have these metrics, it's normal"
   
   Output: Trained model (trained_gnn_model.pt)
   
   What the model learns:
     - Normal latency ranges per service
     - Normal error rates
     - Normal service dependency patterns
     - What reconstruction error indicates anomalies


2. INFERENCE PHASE (detect_anomalies.py):

   Input:  Recent traces from Jaeger (last 15 minutes)
   
   Process:
     Step 1: Extract metrics from recent traces
     Step 2: Pass through trained GNN model
     Step 3: Get 3 scores per service:
       a) Anomaly score: How different from normal? (0-1)
       b) Root cause score: Did this service cause the problem? (0-1)
       c) Bottleneck score: Will this service block others? (0-1)
     Step 4: Compare against thresholds
     Step 5: Identify errors, slow traces, affected services
     Step 6: Generate RCA report
   
   Output: Detailed anomaly report


3. DETECTION MECHANISMS:

   Mechanism 1: Anomaly Detection
     How: Autoencoder reconstruction error
     Detects: When service metrics deviate from normal
     Example: Payment service error rate jumps to 15% (normal: 2%)
     Action: Flag as ANOMALY
   
   Mechanism 2: Root Cause Identification
     How: Attention mechanism + Graph structure
     Detects: Which service is most likely causing failures
     Example: If user-service is slow, and order-service fails, 
              model identifies user-service as root cause
     Action: Flag as ROOT CAUSE
   
   Mechanism 3: Bottleneck Prediction
     How: High latency + high error rate in GCN embeddings
     Detects: Services that will bottleneck other services
     Example: If payment-service latency jumps to 500ms,
              order-service will wait and become slow too
     Action: Flag as BOTTLENECK WARNING

================================================================
UNDERSTANDING THE OUTPUT
================================================================

When you run "python detect_anomalies.py", you get:

CONSOLE OUTPUT:
===============

LAYER 2: REAL-TIME ANOMALY DETECTION & ROOT CAUSE ANALYSIS

Step 1: Fetching recent traces from Jaeger...
  Found 47 traces in last 15 minutes

Step 2: Extracting metrics from traces...
  Services active: ['order-service', 'payment-service', 'user-service']

Step 3: Scoring with trained GNN model...

ANOMALY DETECTION RESULTS

order-service
  Current Metrics:
    Latency: 245.3ms (baseline: 200.0ms)
    Error Rate: 2.1%
  Status: NORMAL (anomaly score: 0.023)
  Root Cause Likelihood: 0.045
  Bottleneck Risk: 0.120

payment-service
  Current Metrics:
    Latency: 156.2ms (baseline: 80.0ms)
    Error Rate: 15.2%
  Status: ANOMALY DETECTED (score: 0.789)  <--- PROBLEM DETECTED
  Root Cause Likelihood: 0.892 (HIGH)       <--- ROOT CAUSE IDENTIFIED
  Bottleneck Risk: 0.750 (HIGH)             <--- BOTTLENECK WARNING

user-service
  Current Metrics:
    Latency: 98.5ms (baseline: 95.0ms)
    Error Rate: 0.8%
  Status: NORMAL (anomaly score: 0.031)
  Root Cause Likelihood: 0.021
  Bottleneck Risk: 0.050

ERROR ANALYSIS
payment-service: 7 errors detected
  Trace abc123: duration=450ms
  Trace def456: duration=520ms
  Trace ghi789: duration=380ms

SLOW TRACE ANALYSIS (>500ms)
Found 3 slow traces
  Trace xyz789: 524ms
    Services involved: order-service, payment-service, user-service

OVERALL SYSTEM HEALTH
Status: ROOT CAUSE IDENTIFIED
Likely Root Causes:
  - payment-service (confidence: 89.2%)

===================================================================

WHAT EACH SCORE MEANS:

Anomaly Score (0-1):
  - 0.0-0.2: NORMAL - Behaves as expected
  - 0.2-0.5: CAUTION - Some deviation from normal
  - 0.5-1.0: ANOMALY - Significant deviation, investigate

Root Cause Score (0-1):
  - 0.0-0.3: NOT A CAUSE - Unlikely to be the problem
  - 0.3-0.6: POSSIBLE CAUSE - Might contribute to problem
  - 0.6-1.0: ROOT CAUSE - Likely causing failures

Bottleneck Score (0-1):
  - 0.0-0.4: NOT A BOTTLENECK - Healthy performance
  - 0.4-0.7: POTENTIAL BOTTLENECK - Monitor closely
  - 0.7-1.0: ACTIVE BOTTLENECK - Degrading other services

JSON OUTPUT (latest_rca_report.json):

{
  "timestamp": "2024-06-14T15:32:45.123456",
  "overall_health": "ROOT CAUSE IDENTIFIED",
  "services": {
    "order-service": {
      "status": "NORMAL",
      "anomaly_score": 0.023,
      "bottleneck_score": 0.120,
      "root_cause_score": 0.045,
      "latency": 245.3,
      "error_rate": 0.021
    },
    "payment-service": {
      "status": "ANOMALY",
      "anomaly_score": 0.789,
      "bottleneck_score": 0.750,
      "root_cause_score": 0.892,
      "latency": 156.2,
      "error_rate": 0.152
    }
  },
  "anomalies": [
    {
      "service": "payment-service",
      "score": 0.789,
      "reason": "Unexpected behavior detected"
    }
  ],
  "root_causes": [
    {
      "service": "payment-service",
      "score": 0.892,
      "likely_cause": "This service is likely the root cause of failures"
    }
  ],
  "bottleneck_warnings": [
    {
      "service": "payment-service",
      "score": 0.750,
      "latency": 156.2,
      "error_rate": 0.152
    }
  ],
  "error_summary": {
    "total_errors": 7,
    "error_rate": 0.149,
    "affected_services": ["payment-service"]
  }
}

================================================================
INTERPRETING RESULTS - RCA METHODOLOGY
================================================================

When you see these patterns, here's what they mean:

PATTERN 1: Service has high anomaly_score but not root cause
  Interpretation: This service is behaving abnormally, but isn't causing failures
  Example: user-service is slow (anomaly=0.6) but error_rate is low
  Action: This is a symptom, not the cause. Look at dependent services

PATTERN 2: Service has high root_cause_score
  Interpretation: This service is causing downstream failures
  Example: payment-service has error_rate=15% and root_cause_score=0.89
  Action: This is your ROOT CAUSE. Fix this service first

PATTERN 3: Service has high bottleneck_score but low anomaly_score
  Interpretation: Service is healthy but getting overwhelmed
  Example: payment-service latency=300ms, error_rate=2%, bottleneck=0.8
  Action: Incoming traffic exceeds capacity. Scale service or optimize

PATTERN 4: Multiple services with high anomaly_score
  Interpretation: System-wide issue or infrastructure problem
  Examples: Network latency, database down, resource exhaustion
  Action: Check Docker health, network, resource availability

PATTERN 5: error_summary shows cascading failures
  Interpretation: One service failed, caused failures in others
  Example: payment-service failed (7 errors) -> order-service blocked
  Action: Fix the first failed service to resolve cascade

================================================================
REAL-WORLD TROUBLESHOOTING EXAMPLES
================================================================

EXAMPLE 1: Payment Service Timeouts
Symptom:
  - order-service anomaly_score = 0.5 (not directly the issue)
  - payment-service anomaly_score = 0.85 (the problem)
  - payment-service root_cause_score = 0.92
  - error_summary: 23 errors, all from payment-service
RCA Process:
  Step 1: Identified root cause = payment-service
  Step 2: Check payment-service error type in Jaeger
  Step 3: See "error.type = GatewayTimeout" tags
  Step 4: Payment gateway is slow or unreachable
  Step 5: Check payment gateway service health
Solution: Restart payment gateway service or increase timeout

EXAMPLE 2: User Service Database Slow Query
Symptom:
  - user-service anomaly_score = 0.72
  - order-service anomaly_score = 0.65
  - bottleneck_warnings: user-service bottleneck_score = 0.88
  - slow_trace_summary: 12 traces >500ms, all include user-service
RCA Process:
  Step 1: Identified bottleneck = user-service
  Step 2: Check Jaeger tags: db.slow_query = True
  Step 3: Database query is taking 400ms+
  Step 4: This blocks order-service
  Step 5: Check database query plan and indexes
Solution: Optimize database query or add index

EXAMPLE 3: All Services Slow
Symptom:
  - All services have anomaly_score = 0.8+
  - All services have high latency
  - Error rates low but latencies high
  - bottleneck_warnings: all services
RCA Process:
  Step 1: No single root cause (not specific service failure)
  Step 2: Indicates system-wide issue
  Step 3: Possible causes: Docker resource limit, network congestion
  Step 4: Check: docker stats (CPU/memory), network bandwidth
Solution: Allocate more resources or reduce traffic

================================================================
ADVANCED USAGE
================================================================

Continuous Monitoring:
  Create a cron job to run detect_anomalies.py every 5 minutes:
  
  */5 * * * * cd /path/to/rca-project && python detect_anomalies.py >> rca.log 2>&1

Threshold Customization:
  In detect_anomalies.py, change these lines:
  
  anomaly_threshold = 0.5         # Adjust sensitivity (0.3 = more sensitive)
  bottleneck_threshold = 0.6      # Adjust bottleneck detection

Historical Comparison:
  Save multiple reports and compare:
  
  cp latest_rca_report.json reports/report_$(date +%s).json

================================================================
TROUBLESHOOTING THE GNN ITSELF
================================================================

Problem: "No traces found in Jaeger"
Solution:
  - Make sure docker-compose up is running
  - Make sure python generate_traffic.py is sending traffic
  - Wait 1-2 minutes for traces to accumulate
  - Check http://localhost:16686 manually

Problem: "Model not training" or Low accuracy
Solution:
  - Need more diverse traces (run for 5-10 minutes with traffic generator)
  - More traces = better training
  - Run: python train_gnn.py after collecting more data

Problem: Threshold too sensitive (too many false positives)
Solution:
  - Increase thresholds: anomaly_threshold = 0.7, bottleneck_threshold = 0.8

Problem: Threshold too loose (not detecting problems)
Solution:
  - Decrease thresholds: anomaly_threshold = 0.3, bottleneck_threshold = 0.4

================================================================
FILES EXPLAINED
================================================================

gnn_model.py (256 lines):
  - ServiceAnomalyGNN: The neural network architecture
    * GCN layers: Learn service embeddings from graph structure
    * GAT layer: Attention mechanism for root cause identification
    * Autoencoder: Detect anomalies via reconstruction error
    * Classification heads: Output 3 scores per service
  - NormalProfileBuilder: Learns and stores baseline metrics
  - create_graph_data: Converts traces into PyTorch Geometric format

train_gnn.py (200 lines):
  - Main training pipeline
  - Step 1: Query Jaeger for 100+ historical traces
  - Step 2: Extract service metrics and build service graph
  - Step 3: Learn normal behavior baseline
  - Step 4: Train GNN on this normal data
  - Saves: trained_gnn_model.pt + normal_baseline.pkl

detect_anomalies.py (300+ lines):
  - RCADetector class: Loads trained model and runs inference
  - Step 1: Get recent traces (last 15 minutes)
  - Step 2: Extract current metrics
  - Step 3: Score with GNN
  - Step 4: Generate detailed RCA report
  - Outputs: Console report + latest_rca_report.json

gnn_requirements.txt:
  - PyTorch: Deep learning framework
  - PyTorch Geometric: Graph neural network library
  - NumPy, Requests: Data processing

================================================================
NEXT STEPS (Layer 3+)
================================================================

After you get Layer 2 working, you can build:

Layer 3: Automated Alerting
  - Read latest_rca_report.json
  - Send Slack/email alerts when anomalies detected
  - Include RCA details in alerts

Layer 4: Automated Remediation
  - Based on root cause, trigger automatic fixes
  - Example: If payment-service error rate > 10%, restart it
  - Example: If user-service is bottleneck, scale it

Layer 5: Dashboard
  - Real-time visualization of GNN scores
  - Historical trend analysis
  - Prediction of future issues

================================================================
