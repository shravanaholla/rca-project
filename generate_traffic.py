"""
Run this AFTER docker compose up.
It fires requests at the order service and prints what's happening.
You'll see traces appear in Jaeger at http://localhost:16686
"""
import requests, time, random

URL = "http://localhost:5000/order"

print("=== Traffic Generator Started ===")
print("Open http://localhost:16686 in your browser to watch traces appear.\n")

count = 0
errors = 0

while True:
    try:
        resp = requests.get(URL, timeout=5)
        count += 1
        if resp.status_code == 200:
            data = resp.json()
            print(f"[{count:04d}] ✓ Order {data['order_id']} placed for {data['user']['user']}")
        else:
            errors += 1
            print(f"[{count:04d}] ✗ Payment failed — this will show as ERROR span in Jaeger (errors so far: {errors})")
    except Exception as e:
        print(f"[{count:04d}] ✗ Request failed: {e} — is docker compose up and running?")

    # Wait 0.5–2s between requests so traces are readable
    time.sleep(random.uniform(0.5, 2.0))
