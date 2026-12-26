import os, random, time, requests
from flask import Flask, jsonify

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.flask import FlaskInstrumentor
from opentelemetry.instrumentation.requests import RequestsInstrumentor
from opentelemetry.sdk.resources import Resource

def _env_bool(name, default="true"):
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")

OTEL_ENDPOINT = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://otel-collector:4317")
OTEL_INSECURE = _env_bool("OTEL_EXPORTER_OTLP_INSECURE", "true")
USER_SERVICE_URL = os.getenv("USER_SERVICE_URL", "http://user-service:5002/user")
PAYMENT_SERVICE_URL = os.getenv("PAYMENT_SERVICE_URL", "http://payment-service:5001/pay")
SIMULATE_FAULTS = _env_bool("SIMULATE_FAULTS", "true")
SERVICE_NAME = os.getenv("OTEL_SERVICE_NAME", "order-service")

# --- Setup OTel ---
resource = Resource.create({"service.name": SERVICE_NAME})
provider = TracerProvider(resource=resource)
provider.add_span_processor(
    BatchSpanProcessor(OTLPSpanExporter(endpoint=OTEL_ENDPOINT, insecure=OTEL_INSECURE))
)
trace.set_tracer_provider(provider)
tracer = trace.get_tracer(SERVICE_NAME)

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
    user_resp = requests.get(USER_SERVICE_URL, timeout=5)

    # Call payment service
    pay_resp = requests.get(PAYMENT_SERVICE_URL, timeout=5)

    # Occasionally simulate a slow order when demo fault injection is enabled
    if SIMULATE_FAULTS and random.random() < 0.2:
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
    return jsonify({"status": "ok", "service": SERVICE_NAME})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
