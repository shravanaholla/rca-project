"""
Run this AFTER docker compose up.
It fires requests at the order service and prints what's happening.
You'll see traces appear in Jaeger at http://localhost:16686
"""
import os, requests, time, random

URL = os.getenv("ORDER_SERVICE_URL", "http://localhost:5000/order")
MIN_INTERVAL = float(os.getenv("TRAFFIC_MIN_INTERVAL", "0.5"))
MAX_INTERVAL = float(os.getenv("TRAFFIC_MAX_INTERVAL", "2.0"))

print("=== Traffic Generator Started ===", flush=True)
print(f"Target URL: {URL}", flush=True)
print("Open http://localhost:16686 in your browser to watch traces appear.\n", flush=True)

count = 0
errors = 0

while True:
    try:
        resp = requests.get(URL, timeout=10)
        count += 1
        if resp.status_code == 200:
            data = resp.json()
            print(f"[{count:04d}] OK Order {data['order_id']} placed for {data['user']['user']}", flush=True)
        else:
            errors += 1
            print(f"[{count:04d}] ERR Payment failed (errors so far: {errors})", flush=True)
    except Exception as e:
        print(f"[{count:04d}] ERR Request failed: {e}", flush=True)

    # Wait between requests so traces are readable
    time.sleep(random.uniform(MIN_INTERVAL, MAX_INTERVAL))
