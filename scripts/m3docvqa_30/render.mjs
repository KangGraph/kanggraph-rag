// Print the pinned Wikipedia page versions in selection.json to PDF with headless Chrome.
// PDFs that already exist are kept. Needs Node 22+ and Chrome or Chromium (set CHROME to its path).
//
// usage: node render.mjs selection.json out_folder

import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const TABS = 3;
const ATTEMPTS = 3;
const PAGE_LOAD_MS = 60_000;
const REPLY_MS = 90_000;

// A4 paper, in inches
const PDF_OPTIONS = {
  printBackground: true,
  paperWidth: 8.27,
  paperHeight: 11.69,
  marginTop: 0.4,
  marginBottom: 0.4,
  marginLeft: 0.4,
  marginRight: 0.4,
};

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * Runs inside the Wikipedia page, so it cannot use anything defined outside it. Opens collapsed
 * tables, hides the "old revision" notices and banners, and loads every picture.
 * Returns how many pictures did not load.
 */
async function preparePage() {
  const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  document
    .querySelectorAll('.mw-collapsed .mw-collapsible-toggle')
    .forEach((toggle) => toggle.click());

  const hidden = [
    '#siteNotice',
    '#contentSub',
    '#contentSub2',
    '.mw-revision',
    '#mw-revision-info',
    '.mw-editsection',
    '#mw-fr-reviewnotice',
  ];
  const style = document.createElement('style');
  style.textContent = `${hidden.join(',')} { display: none !important }`;
  document.head.appendChild(style);

  // scroll through the page so that lazy pictures start loading
  document.querySelectorAll('img[loading="lazy"]').forEach((img) => (img.loading = 'eager'));
  for (let y = 0; y < document.body.scrollHeight; y += 900) {
    scrollTo(0, y);
    await pause(30);
  }

  const loading = [...document.images]
    .filter((img) => !img.complete)
    .map((img) => new Promise((resolve) => (img.onload = img.onerror = resolve)));
  await Promise.race([Promise.all(loading), pause(15_000)]);

  return [...document.images].filter((img) => img.complete && !img.naturalWidth).length;
}

/** Start headless Chrome with a throwaway profile. */
async function startChrome() {
  const profile = mkdtempSync(join(tmpdir(), 'render-chrome-'));
  const flags = [
    '--headless=new',
    '--disable-gpu',
    '--remote-debugging-port=0',
    `--user-data-dir=${profile}`,
    'about:blank',
  ];
  const chrome = spawn(process.env.CHROME || 'google-chrome', flags, {
    stdio: ['ignore', 'ignore', 'pipe'],
  });

  // Chrome prints the debugging port it chose on stderr
  const port = await new Promise((resolve, reject) => {
    let log = '';
    const timer = setTimeout(() => reject(new Error('Chrome did not report a port')), 20_000);
    chrome.stderr.on('data', (data) => {
      log += data;
      const match = log.match(/ws:\/\/127\.0\.0\.1:(\d+)\//);
      if (match) {
        clearTimeout(timer);
        resolve(match[1]);
      }
    });
  });

  async function stop() {
    const closed = new Promise((resolve) => chrome.once('exit', resolve));
    chrome.kill();
    await closed;
    rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
  }

  return { port, stop };
}

/** Open a browser tab that is driven over the DevTools protocol. */
async function openTab(port) {
  const response = await fetch(`http://127.0.0.1:${port}/json/new`, { method: 'PUT' });
  const socket = new WebSocket((await response.json()).webSocketDebuggerUrl);
  await new Promise((resolve) => socket.addEventListener('open', resolve));

  const pending = new Map();
  const events = [];
  let lastId = 0;

  socket.addEventListener('message', (event) => {
    const message = JSON.parse(event.data);
    if (message.id) pending.get(message.id)?.(message);
    else events.push(message);
  });

  function send(method, params = {}) {
    return new Promise((resolve, reject) => {
      const id = ++lastId;
      // cleared on reply, or the timer would keep Node running after the last page
      const timer = setTimeout(() => reject(new Error(`${method} timed out`)), REPLY_MS);
      pending.set(id, (message) => {
        clearTimeout(timer);
        resolve(message);
      });
      socket.send(JSON.stringify({ id, method, params }));
    });
  }

  await send('Page.enable');
  await send('Network.enable');
  return { send, events };
}

/** Save one page version as a PDF. Returns how many of its pictures did not load. */
async function renderPage(tab, revid, pdfPath) {
  tab.events.length = 0;
  await tab.send('Page.navigate', { url: `https://en.wikipedia.org/w/index.php?oldid=${revid}` });

  const loaded = () => tab.events.some((event) => event.method === 'Page.loadEventFired');
  for (let waited = 0; waited < PAGE_LOAD_MS && !loaded(); waited += 500) await sleep(500);

  const reply = tab.events.find(
    (event) => event.method === 'Network.responseReceived' && event.params.type === 'Document',
  );
  const status = reply?.params.response.status;
  if (status !== 200) throw new Error(`HTTP ${status}`);

  const prepared = await tab.send('Runtime.evaluate', {
    expression: `(${preparePage})()`,
    awaitPromise: true,
    returnByValue: true,
  });
  const printed = await tab.send('Page.printToPDF', PDF_OPTIONS);
  writeFileSync(pdfPath, Buffer.from(printed.result.data, 'base64'));
  return prepared.result.result.value;
}

const [selectionFile, outDir] = process.argv.slice(2);
mkdirSync(outDir, { recursive: true });

const pdfPath = (name) => join(outDir, `${name}.pdf`);
const { pages } = JSON.parse(readFileSync(selectionFile, 'utf8'));
const queue = Object.entries(pages).filter(([name]) => !existsSync(pdfPath(name)));
const total = queue.length;
const failures = [];
let brokenPictures = 0;

const chrome = await startChrome();

async function worker() {
  const tab = await openTab(chrome.port);
  while (queue.length) {
    const [name, { revid }] = queue.shift();
    for (let attempt = 1; attempt <= ATTEMPTS; attempt++) {
      try {
        // not `+= await`: the tabs run at the same time and would overwrite each other's count
        const broken = await renderPage(tab, revid, pdfPath(name));
        brokenPictures += broken;
        break;
      } catch (error) {
        if (attempt === ATTEMPTS) failures.push(`${name}: ${error.message}`);
        else await sleep(8000 * attempt);
      }
    }
    await sleep(700); // go easy on Wikipedia
  }
}

await Promise.all(Array.from({ length: TABS }, worker));

console.log(
  `rendered ${total - failures.length} of ${total}; pictures that did not load: ${brokenPictures}`,
);
if (failures.length) {
  console.log('failed:', failures.join(' | '));
  process.exitCode = 1;
}
await chrome.stop();
