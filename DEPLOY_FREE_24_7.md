# Cloudflare deployment

The frontend is a Cloudflare Worker with Static Assets. It serves the React app and proxies `/api/*` requests to the FastAPI backend through a Cloudflare Tunnel. Vercel is not part of this deployment.

## Frontend Worker

In the Cloudflare Worker build settings, use:

- Root directory: `frontend`
- Build command: `npm ci && npm run build`
- Deploy command: `npx wrangler deploy --config wrangler.jsonc`
- Production branch: `main`
- Worker name: `lung-nodule`

Set `BACKEND_ORIGIN` as a Worker variable to the HTTPS origin assigned to the backend's **named Cloudflare Tunnel**. Do not use an ephemeral `trycloudflare.com` quick tunnel for production. The Worker passes `/api/v2/health` through to the same path on the backend.

The app and API share the same public origin, so no browser CORS setting is needed for normal use. The Worker returns a JSON `503` for API requests if `BACKEND_ORIGIN` is missing.

## Backend service

Run the FastAPI backend and `cloudflared` sidecar on a host that stays online. In Cloudflare Zero Trust, configure a named tunnel public hostname to route to `http://backend:8000` on the Compose network. Keep the backend port private; expose only the tunnel hostname.

From the repository root, set `TUNNEL_TOKEN` and start the two services:

```powershell
$env:TUNNEL_TOKEN = "<named-tunnel-token>"
docker compose -f deploy/cloudflare-tunnel/docker-compose.tunnel.yml up -d --build
```

The tunnel's public hostname must be the value configured as the frontend Worker variable `BACKEND_ORIGIN` (origin only, without `/api/v2`). Confirm `https://<hostname>/api/v2/health` returns JSON before relying on the UI API status.

## Local verification

```powershell
cd frontend
npm ci
npm run build
```

Cloudflare hosts the frontend and tunnel endpoint; it does not provide the always-on machine running this Python/PyTorch backend. Configure that host and the named tunnel before expecting live API features.
