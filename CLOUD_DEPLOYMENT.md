# Cloud Deployment Guide (Docker Compose on a Cloud VM)

Deploy the entire stack (Layer 1 microservices + OpenTelemetry Collector + persistent Jaeger + Layer 2 GNN RCA API) on a single **Ubuntu 22.04/24.04** VM (AWS EC2, GCP Compute Engine, or DigitalOcean Droplet).

## Recommended VM Size
- **CPU**: 2 vCPU
- **RAM**: 4 GB (stack memory limits total ~2.5 GB; 2 GB works if you enable a 2 GB swap file)
- **Disk**: 20 GB+ SSD

## 1. Install Docker on the VM
```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl git
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
# Log out and back in so the docker group takes effect
```

## 2. Clone the Repository & Configure `.env`
```bash
git clone <your-repo-url> rca-project
cd rca-project
cp .env.example .env
```

Key settings in `.env`:
- `SIMULATE_FAULTS=true` — keeps demo errors/latency spikes enabled (`false` for clean production behavior).
- `AUTO_DETECT_INTERVAL_SECONDS=60` — runs GNN anomaly detection automatically every 60 seconds (`0` disables background runs).
- `BIND_ADDR=0.0.0.0` — exposes ports directly (use `127.0.0.1` if enabling HTTPS with Caddy below).

## 3. Open Firewall / Security Group Ports
- **Direct mode** (default): allow TCP `22` (SSH), `5000` (Order API), `8000` (GNN RCA API), and `16686` (Jaeger UI).
  *(Internal services `payment-service`, `user-service`, and `otel-collector` are not exposed publicly.)*
- **HTTPS mode** (`--profile tls`): allow only TCP `22`, `80`, and `443`.

## 4. Start the Full Stack
With continuous demo traffic enabled:
```bash
docker compose -f docker-compose.prod.yml --profile demo up --build -d
```

Without demo traffic (send your own traffic to `:5000/order`):
```bash
docker compose -f docker-compose.prod.yml up --build -d
```

With automatic HTTPS via Caddy (point your DNS `A` record to the VM IP, set `DOMAIN` and `BIND_ADDR=127.0.0.1` in `.env`):
```bash
docker compose -f docker-compose.prod.yml --profile demo --profile tls up --build -d
```

## 5. Verify Endpoints
Direct mode (`<VM_IP>`):
- Order Service: `curl http://<VM_IP>:5000/order`
- RCA Service Health: `curl http://<VM_IP>:8000/health`
- Latest RCA Report: `curl http://<VM_IP>:8000/report`
- Trigger Detection Now: `curl -X POST http://<VM_IP>:8000/analyze`
- Retrain GNN on Live Traces: `curl -X POST http://<VM_IP>:8000/train`
- Jaeger UI: `http://<VM_IP>:16686`

HTTPS mode (`<DOMAIN>`):
- Jaeger UI: `https://<DOMAIN>/`
- RCA Report: `https://<DOMAIN>/rca/report`
- Trigger Analysis: `curl -X POST https://<DOMAIN>/rca/analyze`
- Order Service: `curl https://<DOMAIN>/api/order`

## 6. Persistence & Operations
- **Jaeger traces** persist in Docker volume `jaeger_data` (Badger storage).
- **Trained GNN model, baseline, and latest report** persist in Docker volume `rca_data` (seeded on first boot from the baked-in model).
- **View logs**: `docker compose -f docker-compose.prod.yml logs -f rca-service`
- **Update & restart**: `git pull && docker compose -f docker-compose.prod.yml --profile demo up --build -d`
- **Stop stack** (keeps data): `docker compose -f docker-compose.prod.yml down`
- **Stop & wipe data**: `docker compose -f docker-compose.prod.yml down -v`

> **Security Note:** Jaeger UI and the RCA endpoints have no authentication built in. For anything beyond a temporary demo, put them behind Caddy basic auth, a VPN, or restrict your cloud firewall/security group to your IP address.
