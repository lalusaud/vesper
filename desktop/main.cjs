const { app, BrowserWindow, dialog, ipcMain, Menu, protocol } = require('electron');
const fs = require('node:fs');
const { spawn } = require('node:child_process');
const path = require('node:path');
const readline = require('node:readline');
const { Readable } = require('node:stream');
const { randomUUID } = require('node:crypto');

protocol.registerSchemesAsPrivileged([{
  scheme: 'ove-media',
  privileges: { standard: true, secure: true, supportFetchAPI: true, stream: true },
}]);

let windowRef;
let backend;
let nextId = 1;
const pending = new Map();
const mediaFiles = new Map();
let activeProcessing = null;
let stdoutBuffer = '';

function projectRoot() {
  return app.isPackaged ? process.resourcesPath : path.resolve(__dirname, '..');
}

function pythonCommand() {
  if (app.isPackaged) {
    // The packaged app ships a self-contained CPython (python-build-standalone)
    // in Resources/python, so no system Python is required.
    return path.join(process.resourcesPath, 'python', 'bin', 'python3');
  }
  const root = projectRoot();
  const candidate = process.platform === 'win32'
    ? path.join(root, '.venv', 'Scripts', 'python.exe')
    : path.join(root, '.venv', 'bin', 'python');
  return require('node:fs').existsSync(candidate) ? candidate : (process.platform === 'win32' ? 'python' : 'python3');
}

function backendEnv() {
  const env = { ...process.env, PYTHONUNBUFFERED: '1' };
  if (app.isPackaged) {
    const resources = process.resourcesPath;
    // Writable app data (engine checkout, model weights) lives in the user's
    // Application Support folder, never inside the read-only .app bundle. An
    // explicit VESPER_DATA_DIR still wins (handy for reusing an existing library).
    if (!env.VESPER_DATA_DIR) env.VESPER_DATA_DIR = app.getPath('userData');
    // Bundled ffmpeg/ffprobe must take precedence over anything on the system PATH.
    env.PATH = path.join(resources, 'bin') + path.delimiter + (env.PATH || '');
    // The upscaler package ships next to the bundled interpreter.
    env.PYTHONPATH = resources + (env.PYTHONPATH ? path.delimiter + env.PYTHONPATH : '');
  }
  return env;
}

function startBackend() {
  if (backend && backend.exitCode === null) return;
  backend = spawn(pythonCommand(), ['-u', '-m', 'upscaler.desktop_bridge'], {
    cwd: projectRoot(),
    env: backendEnv(),
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  const lines = readline.createInterface({ input: backend.stdout });
  lines.on('line', (line) => {
    try {
      const message = JSON.parse(line);
      if (message.event) {
        if (activeProcessing && message.event === 'process_progress') {
          activeProcessing.percent = message.percent;
          activeProcessing.status = message.status;
          const count = message.status?.includes('inference') && /\b(\d+)\s*\/\s*(\d+)\b/.exec(message.status);
          if (count) {
            activeProcessing.completedFrames = Number(count[1]);
            activeProcessing.totalFrames = Number(count[2]);
          }
        }
        if (activeProcessing && message.event === 'process_frames') {
          activeProcessing.completedFrames = message.completed;
          activeProcessing.totalFrames = message.total;
        }
        if (['process_done', 'process_error', 'process_cancelled'].includes(message.event)) activeProcessing = null;
        windowRef?.webContents.send('backend:event', message);
      } else if (message.id && pending.has(message.id)) {
        const handlers = pending.get(message.id);
        pending.delete(message.id);
        if (message.error) handlers.reject(new Error(message.error));
        else handlers.resolve(message.result);
      }
    } catch (error) {
      console.error('Invalid backend response:', error, line);
    }
  });
  backend.stderr.on('data', (data) => console.error('[upscaler]', data.toString()));
  backend.on('exit', (code) => {
    for (const handlers of pending.values()) handlers.reject(new Error(`Processing service exited (${code ?? 'unknown'}).`));
    pending.clear();
    backend = null;
    windowRef?.webContents.send('backend:event', { event: 'backend_exit', code });
  });
}

function requestBackend(method, params = {}) {
  startBackend();
  const id = String(nextId++);
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    backend.stdin.write(`${JSON.stringify({ id, method, params })}\n`, (error) => {
      if (error) {
        pending.delete(id);
        reject(error);
      }
    });
  });
}

function buildMenu() {
  const template = [
    ...(process.platform === 'darwin' ? [{ role: 'appMenu' }] : []),
    { label: 'File', submenu: [
      { label: 'Import Video…', accelerator: 'CmdOrCtrl+O', click: () => windowRef?.webContents.send('menu:import') },
      { label: 'Import Image…', accelerator: 'CmdOrCtrl+I', click: () => windowRef?.webContents.send('menu:import-image') },
      { label: 'Start Processing', accelerator: 'CmdOrCtrl+Enter', click: () => windowRef?.webContents.send('menu:process') },
      { type: 'separator' }, { role: 'quit' },
    ] },
    { label: 'Help', submenu: [
      { label: 'System Information', click: () => windowRef?.webContents.send('menu:system') },
    ] },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

function mediaMimeType(filePath) {
  return ({
    '.mp4': 'video/mp4', '.m4v': 'video/mp4', '.mov': 'video/quicktime',
    '.mkv': 'video/x-matroska', '.webm': 'video/webm', '.avi': 'video/x-msvideo',
    '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
    '.webp': 'image/webp', '.bmp': 'image/bmp', '.tif': 'image/tiff', '.tiff': 'image/tiff',
  })[path.extname(filePath).toLowerCase()] || 'application/octet-stream';
}

function handleMediaRequest(request) {
  const mediaId = new URL(request.url).pathname.slice(1);
  const filePath = mediaFiles.get(mediaId);
  if (!filePath || !fs.existsSync(filePath)) return new Response('Not found', { status: 404 });

  const stat = fs.statSync(filePath);
  const commonHeaders = {
    'Accept-Ranges': 'bytes',
    'Content-Type': mediaMimeType(filePath),
    'Cache-Control': 'no-store',
  };
  const range = request.headers.get('range');
  if (range) {
    const match = /^bytes=(\d*)-(\d*)$/.exec(range);
    if (!match) return new Response(null, { status: 416, headers: { ...commonHeaders, 'Content-Range': `bytes */${stat.size}` } });
    let start = match[1] ? Number(match[1]) : null;
    let end = match[2] ? Number(match[2]) : null;
    if (start === null) {
      const suffixLength = end;
      start = Math.max(0, stat.size - suffixLength);
      end = stat.size - 1;
    } else {
      end = end === null ? stat.size - 1 : Math.min(end, stat.size - 1);
    }
    if (start < 0 || end < start || start >= stat.size) {
      return new Response(null, { status: 416, headers: { ...commonHeaders, 'Content-Range': `bytes */${stat.size}` } });
    }
    const length = end - start + 1;
    const headers = { ...commonHeaders, 'Content-Length': String(length), 'Content-Range': `bytes ${start}-${end}/${stat.size}` };
    if (request.method === 'HEAD') return new Response(null, { status: 206, headers });
    return new Response(Readable.toWeb(fs.createReadStream(filePath, { start, end })), { status: 206, headers });
  }

  const headers = { ...commonHeaders, 'Content-Length': String(stat.size) };
  if (request.method === 'HEAD') return new Response(null, { status: 200, headers });
  return new Response(Readable.toWeb(fs.createReadStream(filePath)), { status: 200, headers });
}

function createWindow() {
  windowRef = new BrowserWindow({
    width: 1460,
    height: 920,
    minWidth: 1080,
    minHeight: 700,
    backgroundColor: '#101721',
    title: 'Vesper',
    ...(process.platform === 'darwin' ? { titleBarStyle: 'hiddenInset' } : {}),
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });
  windowRef.once('ready-to-show', () => windowRef.show());
  if (!app.isPackaged) windowRef.loadURL('http://127.0.0.1:5173');
  else windowRef.loadFile(path.join(projectRoot(), 'renderer-dist', 'index.html'));
  windowRef.on('closed', () => { windowRef = null; });
}

app.whenReady().then(() => {
  app.setName('Vesper');
  protocol.handle('ove-media', handleMediaRequest);
  buildMenu();
  createWindow();
  app.on('activate', () => { if (BrowserWindow.getAllWindows().length === 0) createWindow(); });
});

ipcMain.handle('backend:request', async (_event, method, params = {}) => {
  if (method === 'process_status') {
    try {
      const status = await requestBackend(method, params);
      if (status.active || !activeProcessing) return status;
    } catch { /* Fall back to the Electron-side record for an older backend bridge. */ }
    return activeProcessing || { active: false };
  }
  if (method === 'start_process' || method === 'start_image_process') {
    activeProcessing = { active: true, ...params, percent: 0, status: 'Starting enhancement…', completedFrames: 0, totalFrames: 0 };
    try { return await requestBackend(method, params); }
    catch (error) { activeProcessing = null; throw error; }
  }
  return requestBackend(method, params);
});
ipcMain.handle('media:register', (_event, filePath) => {
  const resolved = path.resolve(filePath);
  if (!fs.existsSync(resolved) || !fs.statSync(resolved).isFile()) throw new Error('Media file does not exist.');
  const id = randomUUID();
  mediaFiles.set(id, resolved);
  return `ove-media://media/${id}`;
});
ipcMain.handle('dialog:open-video', async () => {
  const result = await dialog.showOpenDialog(windowRef, {
    title: 'Import video',
    properties: ['openFile'],
    filters: [{ name: 'Video', extensions: ['mp4', 'mkv', 'mov', 'webm', 'avi', 'm4v'] }],
  });
  return result.canceled ? null : result.filePaths[0];
});
ipcMain.handle('dialog:open-image', async () => {
  const result = await dialog.showOpenDialog(windowRef, {
    title: 'Import image',
    properties: ['openFile'],
    filters: [{ name: 'Image', extensions: ['png', 'jpg', 'jpeg', 'webp', 'bmp', 'tif', 'tiff'] }],
  });
  return result.canceled ? null : result.filePaths[0];
});
ipcMain.handle('dialog:save-output', async (_event, defaultName, sourcePath, preferredPath) => {
  const sourceDefault = sourcePath ? path.join(path.dirname(path.resolve(sourcePath)), defaultName) : defaultName;
  const result = await dialog.showSaveDialog(windowRef, {
    title: 'Export enhanced video',
    defaultPath: preferredPath || sourceDefault,
    filters: [{ name: 'MP4 Video', extensions: ['mp4'] }],
  });
  return result.canceled ? null : result.filePath;
});
ipcMain.handle('dialog:save-image-output', async (_event, defaultName, sourcePath, preferredPath) => {
  const sourceDefault = sourcePath ? path.join(path.dirname(path.resolve(sourcePath)), defaultName) : defaultName;
  const result = await dialog.showSaveDialog(windowRef, {
    title: 'Export enhanced image',
    defaultPath: preferredPath || sourceDefault,
    filters: [{ name: 'PNG Image', extensions: ['png'] }],
  });
  return result.canceled ? null : result.filePath;
});

app.on('window-all-closed', () => {
  if (backend && backend.exitCode === null) backend.kill();
  if (process.platform !== 'darwin') app.quit();
});
