export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname.startsWith('/api/') || url.pathname === '/health' || url.pathname.startsWith('/health/')) {
      const backendOrigin = (env.BACKEND_ORIGIN || 'https://alpha-surgeon-month-music.trycloudflare.com').replace(/\/+$/, '');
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
