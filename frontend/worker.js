export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname.startsWith('/api/') || url.pathname === '/health' || url.pathname.startsWith('/health/')) {
      const configuredOrigin = env.BACKEND_ORIGIN?.trim();
      if (!configuredOrigin) {
        return Response.json(
          { status: 'unavailable', detail: 'Backend is not configured. Set BACKEND_ORIGIN in the Cloudflare Worker settings.' },
          { status: 503, headers: { 'Cache-Control': 'no-store' } },
        );
      }
      const backendOrigin = configuredOrigin.replace(/\/+$/, '');
      const targetUrl = `${backendOrigin}${url.pathname}${url.search}`;
      const headers = new Headers(request.headers);
      headers.delete('host');

      const init = {
        method: request.method,
        headers,
      };
      if (request.method !== 'GET' && request.method !== 'HEAD') {
        init.body = request.body;
      }

      return fetch(targetUrl, init);
    }

    return env.ASSETS.fetch(request);
  },
};
