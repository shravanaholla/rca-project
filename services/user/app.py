import os, random, time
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
SIMULATE_FAULTS = _env_bool("SIMULATE_FAULTS", "true")
SERVICE_NAME = os.getenv("OTEL_SERVICE_NAME", "user-service")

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

USERS = ["shravana", "tarun", "venkatesh", "alice", "bob"]

@app.route("/user", methods=["GET"])
def get_user():
    with tracer.start_as_current_span("fetch-from-db") as span:
        user = random.choice(USERS)
        span.set_attribute("db.system", "postgresql")
        span.set_attribute("db.operation", "SELECT")
        span.set_attribute("user.name", user)

        # Simulate a slow DB query 20% of the time when demo fault injection is enabled
        if SIMULATE_FAULTS and random.random() < 0.2:
            span.set_attribute("db.slow_query", True)
            time.sleep(0.4)   # this is the kind of latency spike your GNN will catch
        else:
            time.sleep(random.uniform(0.01, 0.04))

    with tracer.start_as_current_span("serialize-response") as span:
        span.set_attribute("user.name", user)
        time.sleep(0.005)

    return jsonify({"user": user, "verified": True})

@app.route("/health")
def health():
    return jsonify({"status": "ok", "service": SERVICE_NAME})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5002")))
