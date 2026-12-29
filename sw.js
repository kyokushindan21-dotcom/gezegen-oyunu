// Kozmik Evrim: internet yokken de açılabilsin diye.
// Oyun hep önce internetten istenir, böylece yeni sürüm hemen gelir. Bağlantı yoksa ya da
// dört saniyede yanıt gelmezse telefondaki son kopya açılır.
// Ses kayıtlarına dokunulmaz: iPhone onları parça parça ister, tarayıcı kendisi indirir.
const DEPO = 'kozmik-evrim-1';
const TEMEL = ['./', 'manifest.webmanifest', 'simge/simge-180.png', 'simge/simge-192.png'];

self.addEventListener('install', (e) => {
    e.waitUntil(caches.open(DEPO).then((c) => c.addAll(TEMEL)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (e) => {
    e.waitUntil(caches.keys()
        .then((k) => Promise.all(k.filter((x) => x.startsWith('kozmik-evrim-') && x !== DEPO).map((x) => caches.delete(x))))
        .then(() => self.clients.claim()));
});

self.addEventListener('fetch', (e) => {
    const r = e.request, kok = new URL('./', self.location).pathname, yol = new URL(r.url).pathname;
    if (r.method !== 'GET' || new URL(r.url).origin !== self.location.origin) return;
    const oyun = yol === kok || yol === kok + 'index.html';
    if (!oyun && yol !== kok + 'manifest.webmanifest' && !yol.startsWith(kok + 'simge/')) return;
    const anahtar = oyun ? './' : yol;
    const ag = fetch(yol, { cache: 'no-cache' }).then(async (y) => {
        if (y.ok) await (await caches.open(DEPO)).put(anahtar, y.clone());
        return y;
    });
    e.waitUntil(ag.catch(() => {}));
    e.respondWith((async () => {
        const kopya = await caches.match(anahtar);
        if (!kopya) return ag;
        return Promise.race([ag, new Promise((bitir) => setTimeout(bitir, 4000, kopya))]).catch(() => kopya);
    })());
});
