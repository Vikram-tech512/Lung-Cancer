# Full Deployment Guide: Frontend on Vercel & Backend on Cloudflare

This guide walks you through deploying the **React/Vite Frontend to Vercel** and connecting it to the **Volumetric 3D PyTorch FastAPI Backend via Cloudflare**.

---

## Architecture Overview

```
 [ Client Browser ]
        │
        ├─── Static Assets (HTML/JS/CSS) ───► [ Vercel Edge Network ] (Frontend)
        │                                             │
        └─── API Calls (/api/v2/*) ───────────────────┤
                                                      ▼
                                       [ Cloudflare Edge / Tunnel ]
                                                      │
                                                      ▼
                                         [ FastAPI PyTorch Backend ]
                                         (ResNet3D, 99MB Checkpoint,
                                          SimpleITK, 3D Convolutions)
```

---

## 1. Deploy Frontend on Vercel

The frontend is a high-performance React 18 + Vite SPA located in `frontend/`.

### Method A: Via Vercel Web Dashboard (Recommended for Git)
1. Push your repository to **GitHub**.
2. Go to [vercel.com](https://vercel.com) and click **"Add New..."** -> **"Project"**.
3. Select your GitHub repository.
4. Configure Project Settings:
   - **Framework Preset**: `Vite`
   - **Root Directory**: `frontend` (click "Edit" and choose `frontend`)
   - **Build Command**: `npm run build`
   - **Output Directory**: `dist`
5. Under **Environment Variables**, add:
   - `VITE_API_BASE_URL`: The URL of your Cloudflare backend (e.g. `https://api.yourdomain.com`).
     *(If not set yet, you can leave it empty or update it after setting up the backend).*
6. Click **Deploy**. Vercel will build the frontend and provide your public URL (e.g., `https://lung-cancer-ai.vercel.app`).

### Method B: Via Vercel CLI (From your Terminal)
1. Navigate to the `frontend/` directory:
   ```powershell
   cd frontend
   ```
2. Run the Vercel deployment command:
   ```powershell
   npx vercel
   ```
3. Follow the CLI prompts:
   - Link to existing project? **No** (if first time)
   - Project name: `lung-cancer-ai`
   - Directory: `.`
4. To deploy directly to production:
   ```powershell
   npx vercel --prod
   ```

---

## 2. Deploy Backend on Cloudflare

### Why Standard Cloudflare Workers Alone Cannot Run PyTorch Directly
The backend executes an 11-stage 3D Volumetric Convolutional Pipeline:
- **PyTorch 3D** (`torch` with native C++ LibTorch kernels)
- **Medical image libraries**: `SimpleITK`, `nibabel`, `pydicom`
- **Model Checkpoints**: `resnet3d_luna16_best.pt` is **99.6 MB**
- **Memory Consumption**: 800 MB to 2 GB RSS during 3D CT volume processing

Standard Cloudflare Workers run on V8 JavaScript/Pyodide isolates with a 128 MB RAM limit and cannot load native C++ PyTorch binaries. Cloudflare provides two standard solutions for heavy AI/ML backends:

---

### Solution A: Cloudflare Tunnel (Official Cloudflare Zero Trust) — Recommended

Cloudflare Tunnel (`cloudflared`) connects your backend running in Docker (on any VM, GPU cloud, Hetzner, AWS EC2, or workstation) directly to Cloudflare's Edge network without opening router ports or needing a static IP.

#### Steps:
1. **Create a Cloudflare Tunnel**:
   - Go to the [Cloudflare Zero Trust Dashboard](https://one.dash.cloudflare.com/).
   - Navigate to **Networks** -> **Tunnels** -> Click **Add a tunnel**.
   - Select **Cloudflare Managed** and give it a name (e.g. `lung-cancer-backend`).
   - Copy the generated `TUNNEL_TOKEN`.
2. **Assign a Public Hostname**:
   - In the Tunnel settings, add a Public Hostname:
     - Subdomain: `api` (e.g., `api.yourdomain.com`)
     - Service: `HTTP`
     - URL: `backend:8000`
3. **Launch the Container Stack**:
   - In the repository root, run:
     ```powershell
     $env:CLOUDFLARE_TUNNEL_TOKEN="your_copied_tunnel_token_here"
     docker compose -f deploy/cloudflare-tunnel/docker-compose.tunnel.yml up -d --build
     ```
4. **Done!**
   Your backend is instantly available globally at `https://api.yourdomain.com` with Cloudflare SSL, DDoS protection, and edge acceleration.

---

### Solution B: Cloudflare Worker API Gateway (Reverse Proxy)

If you already have a host running the backend (or want a custom edge Worker to handle CORS, rate-limiting, and edge caching):

1. Navigate to the gateway directory:
   ```powershell
   cd deploy/cloudflare-gateway
   ```
2. Edit `wrangler.toml` and set your backend server address:
   ```toml
   [vars]
   BACKEND_ORIGIN_URL = "https://your-server-ip-or-tunnel.com"
   ALLOWED_ORIGINS = "https://your-frontend.vercel.app"
   ```
3. Deploy to Cloudflare:
   ```powershell
   cf deploy
   # or
   npx wrangler deploy
   ```
4. Cloudflare will deploy the edge gateway to `https://lung-cancer-api-gateway.<your-subdomain>.workers.dev`.

---

## 3. Connecting Frontend to Backend

Once your Cloudflare backend endpoint is active (e.g. `https://api.yourdomain.com`):

1. Go to your **Vercel Project Dashboard** -> **Settings** -> **Environment Variables**.
2. Add / Update:
   - **Key**: `VITE_API_BASE_URL`
   - **Value**: `https://api.yourdomain.com`
3. Trigger a redeploy on Vercel (or push a commit).
4. Now the frontend on Vercel communicates seamlessly with the Cloudflare backend!
