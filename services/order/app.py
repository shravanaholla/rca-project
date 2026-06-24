import random, time, requests
from flask import Flask, jsonify

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.flask import FlaskInstrumentor
from opentelemetry.instrumentation.requests import RequestsInstrumentor
from opentelemetry.sdk.resources import Resource

# --- Setup OTel ---
resource = Resource.create({"service.name": "order-service"})
provider = TracerProvider(resource=resource)
provider.add_span_processor(
    BatchSpanProcessor(OTLPSpanExporter(endpoint="http://otel-collector:4317", insecure=True))
)
trace.set_tracer_provider(provider)
tracer = trace.get_tracer("order-service")

app = Flask(__name__)
FlaskInstrumentor().instrument_app(app)   # auto-instruments every Flask route
RequestsInstrumentor().instrument()        # auto-instruments every requests.get/post call

@app.route("/order", methods=["GET"])
def create_order():
    order_id = f"ORD-{random.randint(1000,9999)}"

    with tracer.start_as_current_span("validate-order") as span:
        span.set_attribute("order.id", order_id)
        span.set_attribute("order.items", random.randint(1, 5))
        time.sleep(random.uniform(0.01, 0.05))  # simulate work

    # Call user service — OTel auto-propagates trace context via HTTP headers
    user_resp = requests.get("http://user-service:5002/user")

    # Call payment service
    pay_resp = requests.get("http://payment-service:5001/pay")

    # Occasionally simulate a slow order (useful to see in Jaeger)
    if random.random() < 0.2:
        with tracer.start_as_current_span("fraud-check") as span:
            span.set_attribute("fraud.check", "slow-path")
            time.sleep(0.3)  # deliberate slowdown

    return jsonify({
        "order_id": order_id,
        "user": user_resp.json(),
        "payment": pay_resp.json(),
        "status": "placed"
    })

@app.route("/health")
def health():
    return jsonify({"status": "ok", "service": "order-service"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
