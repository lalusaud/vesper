import puppeteer from 'puppeteer-core';
import { mkdir, readFile } from 'node:fs/promises';

const OUT = 'docs/images';
const URL = 'http://127.0.0.1:5174';
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const API = 'http://127.0.0.1:8765';
const SAMPLE = '/tmp/vesper-sample.mp4';

await mkdir(OUT, { recursive: true });

const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: 'new',
  args: ['--no-sandbox', '--disable-gpu', '--window-size=1440,900'],
  defaultViewport: { width: 1440, height: 900, deviceScaleFactor: 2 },
});

const page = await browser.newPage();
await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 30000 });
await new Promise((r) => setTimeout(r, 1500));

// 1. Main workspace with a video loaded (restored from last source)
const upload = await fetch(`${API}/api/upload?name=sample.mp4`, {
  method: 'POST', headers: { 'Content-Type': 'video/mp4' },
  body: await readFile(SAMPLE).then((b) => b.buffer),
}).then((r) => r.json());
await page.evaluate((path) => {
  localStorage.setItem('ove:last-source', path);
  localStorage.setItem('ove:restore-last-video', 'true');
}, upload.path);
await page.reload({ waitUntil: 'domcontentloaded' });
await new Promise((r) => setTimeout(r, 3000));
await page.screenshot({ path: `${OUT}/vesper-editor.png` });
console.log('saved vesper-editor.png');

// 2. Settings page
await page.click('button[aria-label="Settings"]');
await new Promise((r) => setTimeout(r, 800));
await page.screenshot({ path: `${OUT}/vesper-settings.png` });
console.log('saved vesper-settings.png');

// 3. Models settings section
await page.click('.settings-nav button:nth-child(3)');
await new Promise((r) => setTimeout(r, 800));
await page.screenshot({ path: `${OUT}/vesper-models.png` });
console.log('saved vesper-models.png');

// 4. Back to editor, then System modal
await page.click('button[aria-label="Back to editor"]');
await new Promise((r) => setTimeout(r, 500));
await page.click('button[aria-label="System information"]');
await new Promise((r) => setTimeout(r, 800));
await page.screenshot({ path: `${OUT}/vesper-system.png` });
console.log('saved vesper-system.png');

// 5. Main workspace empty state (fresh profile)
const fresh = await browser.newPage();
await fresh.evaluateOnNewDocument(() => {
  localStorage.clear();
});
await fresh.goto(URL, { waitUntil: 'domcontentloaded', timeout: 30000 });
await new Promise((r) => setTimeout(r, 1500));
await fresh.screenshot({ path: `${OUT}/vesper-main.png` });
console.log('saved vesper-main.png');
await fresh.close();

await browser.close();
console.log('done');
