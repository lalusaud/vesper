// Stage the bundled runtime resources for the packaged macOS app.
//
// electron-builder copies these from build-resources/ into the app's
// Resources/ folder (see the "extraResources" block in package.json):
//
//   build-resources/python/  ->  Resources/python/   (self-contained CPython)
//   build-resources/bin/     ->  Resources/bin/      (ffmpeg + ffprobe)
//
// Downloads are cached under .cache/ so repeated builds don't re-fetch. The
// script is idempotent: it skips anything already staged. Run via
// `npm run dist` (or directly: `node scripts/stage-resources.cjs`).
//
// Sources:
//   - CPython: astral-sh/python-build-standalone (install_only, arm64).
//   - ffmpeg/ffprobe: ffmpeg.martin-riedl.de static arm64 builds (Developer-ID
//     signed, include libx264). The npm ffmpeg-static/ffprobe-static packages
//     are NOT used: ffprobe-static's "arm64" binary is actually x86_64.
'use strict';

const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');

const ROOT = path.resolve(__dirname, '..');
const CACHE = path.join(ROOT, '.cache');
const OUT = path.join(ROOT, 'build-resources');

const PYTHON_VERSION = '3.12.16';
const PYTHON_URL =
  'https://github.com/astral-sh/python-build-standalone/releases/download/20261215/' +
  `cpython-${PYTHON_VERSION}+20261215-aarch64-apple-darwin-install_only.tar.gz`;
const PYTHON_CACHE = path.join(CACHE, `cpython-${PYTHON_VERSION}-aarch64-apple-darwin.tar.gz`);

const FFMPEG_BASE = 'https://ffmpeg.martin-riedl.de/redirect/latest/macos/arm64/release';
const FFMPEG_URL = `${FFMPEG_BASE}/ffmpeg.zip`;
const FFPROBE_URL = `${FFMPEG_BASE}/ffprobe.zip`;

function download(dest, url) {
  if (fs.existsSync(dest) && fs.statSync(dest).size > 0) {
    console.log(`cache hit: ${path.relative(ROOT, dest)}`);
    return;
  }
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  console.log(`downloading ${url}`);
  execFileSync('curl', ['-sSL', '--fail', '-o', dest, url], { stdio: 'inherit' });
}

function stagePython() {
  const pythonBin = path.join(OUT, 'python', 'bin', 'python3');
  if (fs.existsSync(pythonBin)) {
    console.log('skip: build-resources/python already staged');
    return;
  }
  download(PYTHON_CACHE, PYTHON_URL);
  fs.mkdirSync(OUT, { recursive: true });
  console.log('extracting CPython -> build-resources/python');
  // The archive's top-level directory is "python/".
  execFileSync('tar', ['-xzf', PYTHON_CACHE, '-C', OUT], { stdio: 'inherit' });
  if (!fs.existsSync(pythonBin)) {
    throw new Error(`Python staging failed: ${pythonBin} not found`);
  }
}

function stageTool(name, url) {
  const dest = path.join(OUT, 'bin', name);
  if (fs.existsSync(dest)) {
    console.log(`skip: build-resources/bin/${name} already staged`);
    return;
  }
  const zip = path.join(CACHE, `${name}.zip`);
  download(zip, url);
  fs.mkdirSync(path.join(OUT, 'bin'), { recursive: true });
  const tmp = fs.mkdtempSync(path.join(CACHE, `${name}-extract-`));
  try {
    execFileSync('unzip', ['-o', '-q', zip, '-d', tmp], { stdio: 'inherit' });
    const extracted = path.join(tmp, name);
    if (!fs.existsSync(extracted)) {
      throw new Error(`${name}: binary not found inside ${zip}`);
    }
    fs.copyFileSync(extracted, dest);
    fs.chmodSync(dest, 0o755);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}

stagePython();
stageTool('ffmpeg', FFMPEG_URL);
stageTool('ffprobe', FFPROBE_URL);

// Sanity check: report what was staged.
const report = [
  ['python', path.join(OUT, 'python', 'bin', 'python3')],
  ['ffmpeg', path.join(OUT, 'bin', 'ffmpeg')],
  ['ffprobe', path.join(OUT, 'bin', 'ffprobe')],
];
for (const [label, file] of report) {
  if (!fs.existsSync(file)) throw new Error(`missing staged resource: ${file}`);
  console.log(`staged: ${label} (${(fs.statSync(file).size / 1e6).toFixed(1)} MB)`);
}
console.log(`\nAll runtime resources staged in ${path.relative(ROOT, OUT)}/`);