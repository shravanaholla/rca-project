import os, random, time
from flask import Flask, jsonify

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.flask import FlaskInstrumentor
from opentelemetry.instrumentation.requests import RequestsInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.trace import StatusCode

def _env_bool(name, default="true"):
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")

OTEL_ENDPOINT = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://otel-collector:4317")
OTEL_INSECURE = _env_bool("OTEL_EXPORTER_OTLP_INSECURE", "true")
SIMULATE_FAULTS = _env_bool("SIMULATE_FAULTS", "true")
SERVICE_NAME = os.getenv("OTEL_SERVICE_NAME", "payment-service")

resource = Resource.create({"service.name": SERVICE_NAME})
provider = TracerProvider(resource=resource)
provider.add_span_processor(
    BatchSpanProcessor(OTLPSpanExporter(endpoint=OTEL_ENDPOINT, insecure=OTEL_INSECURE))
)
trace.set_tracer_provider(provider)
tracer = trace.get_tracer(SERVICE_NAME)

app = Flask(__name__)
FlaskInstrumentor().instrument_app(app)
RequestsInstrumentor().instrument()

@app.route("/pay", methods=["GET"])
def process_payment():
    with tracer.start_as_current_span("charge-card") as span:
        amount = round(random.uniform(10.0, 500.0), 2)
        span.set_attribute("payment.amount", amount)
        span.set_attribute("payment.currency", "INR")
        time.sleep(random.uniform(0.02, 0.08))

        # Inject a real error 15% of the time when demo fault injection is enabled
        if SIMULATE_FAULTS and random.random() < 0.15:
            span.set_status(StatusCode.ERROR, "Payment gateway timeout")
            span.set_attribute("error", True)
            span.set_attribute("error.type", "GatewayTimeout")
            return jsonify({"status": "failed", "reason": "gateway_timeout", "amount": amount}), 500

    with tracer.start_as_current_span("update-ledger") as span:
        span.set_attribute("ledger.updated", True)
        time.sleep(random.uniform(0.01, 0.03))

    return jsonify({"status": "success", "amount": amount, "currency": "INR"})

@app.route("/health")
def health():
    return jsonify({"status": "ok", "service": SERVICE_NAME})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5001")))
