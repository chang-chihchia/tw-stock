// 離線殼層：介面檔案先用快取；資料（.json）先連網，失敗才用快取
const C = 'tw-stock-v3';
const SHELL = ['./', 'index.html', 'manifest.webmanifest', 'icon-192.png',
  'https://cdn.jsdelivr.net/npm/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js'];
self.addEventListener('install', e => { e.waitUntil(caches.open(C).then(c => c.addAll(SHELL)).then(() => self.skipWaiting())); });
self.addEventListener('activate', e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== C).map(k => caches.delete(k)))).then(() => self.clients.claim())); });
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET') return;
  if (u.origin !== location.origin && u.hostname !== 'cdn.jsdelivr.net') return;   // 登入、雲端資料庫等其他網站一律直接連線，不經過快取
  const netFirst = u.pathname.endsWith('.json') || u.pathname.endsWith('/') || u.pathname.endsWith('index.html');
  if (netFirst) {
    e.respondWith(fetch(e.request).then(r => { const cp = r.clone(); caches.open(C).then(c => c.put(e.request, cp)); return r; }).catch(() => caches.match(e.request)));
  } else {
    e.respondWith(caches.match(e.request).then(r => r || fetch(e.request)));
  }
});
