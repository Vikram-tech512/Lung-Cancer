/**
 * Cloudflare Worker API Gateway for Lung Cancer AI Research Platform
 * ==================================================================
 * - Sits at Cloudflare's global edge network.
 * - Handles CORS headers for Vercel-hosted frontend.
 * - Proxies /api/v2/* and /health to the FastAPI PyTorch backend (via Tunnel or origin IP).
 * - Transparently streams Server-Sent Events (SSE) for real-time inference progress.
 */

export interface Env {
  BACKEND_ORIGIN_URL: string; // e.g. "https://api-origin.yourdomain.com" or Tunnel address
  ALLOWED_ORIGINS?: string;   // e.g. "https://your-app.vercel.app,http://localhost:3000"
}

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const url = new URL(request.url);
    const origin = request.headers.get("Origin") || "";

    // Determine allowed CORS origin
    const allowedOrigins = (env.ALLOWED_ORIGINS || "*").split(",").map(o => o.trim());
    const isAllowed = allowedOrigins.includes("*") || allowedOrigins.includes(origin);
    const corsOrigin = isAllowed ? (allowedOrigins.includes("*") ? "*" : origin) : "";

    const corsHeaders: Record<string, string> = {
      "Access-Control-Allow-Origin": corsOrigin,
      "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type, Authorization, X-Requested-With",
      "Access-Control-Max-Age": "86400",
    };

    // Handle CORS preflight
    if (request.method === "OPTIONS") {
      return new Response(null, {
        status: 204,
        headers: corsHeaders,
      });
    }

    // Health check endpoint directly on Worker edge
    if (url.pathname === "/health/edge") {
      return new Response(
        JSON.stringify({ status: "healthy", service: "cloudflare-edge-gateway", timestamp: new Date().toISOString() }),
        {
          status: 200,
          headers: { "Content-Type": "application/json", ...corsHeaders },
        }
      );
    }

    // Target backend URL
    const backendOrigin = env.BACKEND_ORIGIN_URL || "http://127.0.0.1:8000";
    const targetUrl = new URL(url.pathname + url.search, backendOrigin);

    // Forward request to backend
    const forwardHeaders = new Headers(request.headers);
    forwardHeaders.set("X-Forwarded-Host", url.hostname);
    forwardHeaders.set("X-Forwarded-Proto", url.protocol.replace(":", ""));
    forwardHeaders.set("X-Real-IP", request.headers.get("CF-Connecting-IP") || "");

    try {
      const response = await fetch(targetUrl.toString(), {
        method: request.method,
        headers: forwardHeaders,
        body: request.method !== "GET" && request.method !== "HEAD" ? request.body : undefined,
        redirect: "follow",
      });

      // Clone response headers and append CORS
      const responseHeaders = new Headers(response.headers);
      Object.entries(corsHeaders).forEach(([k, v]) => {
        responseHeaders.set(k, v);
      });

      // Disable response buffering for Server-Sent Events (SSE)
      if (responseHeaders.get("Content-Type")?.includes("text/event-stream")) {
        responseHeaders.set("Cache-Control", "no-cache");
        responseHeaders.set("X-Accel-Buffering", "no");
      }

      return new Response(response.body, {
        status: response.status,
        statusText: response.statusText,
        headers: responseHeaders,
      });
    } catch (err: any) {
      return new Response(
        JSON.stringify({
          error: "Bad Gateway",
          message: "Failed to connect to backend inference server",
          details: err.message,
        }),
        {
          status: 502,
          headers: { "Content-Type": "application/json", ...corsHeaders },
        }
      );
    }
  },
};
