#!/bin/bash
# Layer 2 GNN RCA System - Quick Start Script

echo "================================================"
echo "LAYER 2: GNN RCA SYSTEM - QUICK START"
echo "================================================"
echo ""

# Check if docker-compose is running
echo "Step 1: Checking if docker-compose is running..."
if ! curl -s http://localhost:16686 > /dev/null; then
    echo "ERROR: Jaeger not accessible at http://localhost:16686"
    echo "Please run: docker-compose up"
    exit 1
fi
echo "✓ Jaeger is accessible"
echo ""

# Check if traces exist
echo "Step 2: Checking for traces in Jaeger..."
TRACE_COUNT=$(curl -s "http://localhost:16686/api/traces?service=order-service&limit=1" | grep -c "traceID" || echo 0)
if [ "$TRACE_COUNT" -eq 0 ]; then
    echo "WARNING: No traces found in Jaeger"
    echo "Please run: python generate_traffic.py"
    echo "And wait 1-2 minutes for traces to accumulate"
    echo ""
fi
echo ""

# Install dependencies
echo "Step 3: Installing GNN dependencies..."
pip install -q -r gnn_requirements.txt
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install dependencies"
    echo "Try manually: pip install -r gnn_requirements.txt"
    exit 1
fi
echo "✓ Dependencies installed"
echo ""

# Train model
echo "Step 4: Training GNN model on historical traces..."
python train_gnn.py
if [ $? -ne 0 ]; then
    echo "ERROR: Training failed"
    exit 1
fi
echo ""
echo "✓ Model training complete"
echo ""

# Run anomaly detection
echo "Step 5: Running real-time anomaly detection..."
python detect_anomalies.py
if [ $? -ne 0 ]; then
    echo "ERROR: Anomaly detection failed"
    exit 1
fi
echo ""

echo "================================================"
echo "LAYER 2 SETUP COMPLETE!"
echo "================================================"
echo ""
echo "Next steps:"
echo "1. Review the report: less latest_rca_report.json"
echo "2. Check Jaeger: http://localhost:16686"
echo "3. Run detection again: python detect_anomalies.py"
echo "4. For continuous monitoring, read LAYER2_README.md"
echo ""
