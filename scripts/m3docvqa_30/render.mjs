// Print the pinned Wikipedia page versions in selection.json to PDF with headless Chrome, three tabs at
// a time. PDFs that already exist are kept. Needs Node 22+ and Chrome or Chromium (set CHROME to its path).
// usage: node render.mjs selection.json out_folder
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
const [selectionFile, out] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const jobs = Object.entries(JSON.parse(readFileSync(selectionFile)).pages).filter(([name]) => !existsSync(join(out, name + '.pdf')));
const profile = mkdtempSync(join(tmpdir(), 'render-chrome-'));
const chrome = spawn(process.env.CHROME || 'google-chrome', ['--headless=new', '--disable-gpu', '--remote-debugging-port=0', `--user-data-dir=${profile}`, 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
const port = await new Promise((res, rej) => { let b = ''; const timer = setTimeout(() => rej(new Error('no port')), 20000); chrome.stderr.on('data', d => { b += d; const m = b.match(/ws:\/\/127\.0\.0\.1:(\d+)\//); if (m) { clearTimeout(timer); res(m[1]); } }); });
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function tab() {
  const target = await (await fetch(`http://127.0.0.1:${port}/json/new`, { method: 'PUT' })).json();
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise(r => ws.addEventListener('open', r));
  let id = 0; const pending = new Map(); const events = [];
  ws.addEventListener('message', e => { const m = JSON.parse(e.data); if (m.id) pending.get(m.id)?.(m); else events.push(m); });
  // each timer is cleared on reply, or it would keep Node running after the last page
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(method + ' timed out')), 90000);
    pending.set(++id, m => { clearTimeout(timer); resolve(m); });
    ws.send(JSON.stringify({ id, method, params }));
  });
  await send('Page.enable'); await send('Network.enable');
  return { send, events };
}
// open collapsed tables, load every picture, drop the "old revision" notices and banners
const prepare = `(async () => {
  document.querySelectorAll('.mw-collapsed .mw-collapsible-toggle').forEach(t => t.click());
  const css = document.createElement('style');
  css.textContent = '#siteNotice,#contentSub,#contentSub2,.mw-revision,#mw-revision-info,.mw-editsection,#mw-fr-reviewnotice{display:none!important}';
  document.head.appendChild(css);
  document.querySelectorAll('img[loading="lazy"]').forEach(i => i.loading = 'eager');
  for (let y = 0; y < document.body.scrollHeight; y += 900) { scrollTo(0, y); await new Promise(r => setTimeout(r, 30)); }
  await Promise.race([Promise.all([...document.images].filter(i => !i.complete).map(i => new Promise(r => { i.onload = i.onerror = r; }))), new Promise(r => setTimeout(r, 15000))]);
  return [document.title, document.images.length, [...document.images].filter(i => i.complete && !i.naturalWidth).length];
})()`;
const failures = [];
let next = 0, broken = 0;
async function worker() {
  const page = await tab();
  while (next < jobs.length) {
    const [name, p] = jobs[next++];
    let done = false;
    for (let attempt = 1; attempt <= 3 && !done; attempt++) {
      try {
        page.events.length = 0;
        await page.send('Page.navigate', { url: `https://en.wikipedia.org/w/index.php?oldid=${p.revid}` });
        for (let i = 0; i < 120 && !page.events.some(e => e.method === 'Page.loadEventFired'); i++) await sleep(500);
        const status = page.events.find(e => e.method === 'Network.responseReceived' && e.params.type === 'Document')?.params.response.status;
        if (status !== 200) throw new Error('HTTP ' + status);
        const r = await page.send('Runtime.evaluate', { expression: prepare, awaitPromise: true, returnByValue: true });
        broken += r.result.result.value[2];
        const pdf = await page.send('Page.printToPDF', { printBackground: true, paperWidth: 8.27, paperHeight: 11.69, marginTop: 0.4, marginBottom: 0.4, marginLeft: 0.4, marginRight: 0.4 });
        writeFileSync(join(out, name + '.pdf'), Buffer.from(pdf.result.data, 'base64'));
        done = true;
      } catch (error) {
        if (attempt === 3) failures.push(`${name}: ${error.message}`); else await sleep(8000 * attempt);
      }
    }
    await sleep(700);
  }
}
await Promise.all(Array.from({ length: 3 }, worker));
console.log(`rendered ${jobs.length - failures.length} of ${jobs.length}; pictures that did not load: ${broken}`);
if (failures.length) { console.log('failed:', failures.join(' | ')); process.exitCode = 1; }
const closed = new Promise(r => chrome.once('exit', r));
chrome.kill();
await closed;
rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
