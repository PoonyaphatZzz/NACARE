const CACHE = "nacare-v6";
const PRECACHE = [
  "/web/",
  "/web/index.html",
  "/web/logo.png",
  "/web/healthy-fruit.jpg",
  "/web/manifest.json"
];
const FETCH_TIMEOUT_MS = 4500;

self.addEventListener("install", (e) => {
  e.waitUntil(
    caches.open(CACHE)
      .then((c) => c.addAll(PRECACHE.map((u) => new Request(u, { cache: "reload" }))))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (
    e.request.method !== "GET" ||
    url.origin !== self.location.origin ||
    url.pathname.startsWith("/api/") ||
    url.pathname.startsWith("/webhook/")
  ) {
    return;
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);

  e.respondWith(
    fetch(e.request, { signal: controller.signal })
      .then((res) => {
        clearTimeout(timer);
        if (res && res.ok) {
          const copy = res.clone();
          e.waitUntil(caches.open(CACHE).then((c) => c.put(e.request, copy)));
          return res;
        }
        return caches.match(e.request).then((cached) => cached || res);
      })
      .catch(() => {
        clearTimeout(timer);
        return caches.match(e.request).then((cached) => {
          if (cached) return cached;
          if (e.request.mode === "navigate") {
            return caches.match("/web/index.html") || caches.match("/web/");
          }
          return Response.error();
        });
      })
  );
});
