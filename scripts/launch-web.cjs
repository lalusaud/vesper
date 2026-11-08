const { spawn } = require('node:child_process');
const { setTimeout: delay } = require('node:timers/promises');
const fs = require('node:fs');
const path = require('node:path');

const root = path.resolve(__dirname, '..');
const python = process.platform === 'win32'
  ? path.join(root, '.venv', 'Scripts', 'python.exe')
  : path.join(root, '.venv', 'bin', 'python');

async function waitFor(url, processRef, label) {
  for (let attempt = 0; attempt < 80; attempt++) {
    if (processRef.exitCode !== null) throw new Error(`${label} exited before it was ready.`);
    try {
      const response = await fetch(url);
      if (response.ok) return;
    } catch { /* The service is still starting. */ }
    await delay(250);
  }
  throw new Error(`${label} did not start at ${url}.`);
}

async function main() {
  const webHost = process.env.VESPER_WEB_HOST || '127.0.0.1';
  const backendPort = process.env.OVE_WEB_PORT || '8765';
  const pythonCommand = fs.existsSync(python) ? python : (process.platform === 'win32' ? 'python' : 'python3');
  const backend = spawn(pythonCommand, ['-u', '-m', 'upscaler.web_server'], {
    cwd: root, stdio: 'inherit', env: { ...process.env, PYTHONUNBUFFERED: '1' },
  });
  const vite = spawn(process.platform === 'win32' ? 'npx.cmd' : 'npx', ['vite', '--host', webHost, '--port', '5174'], {
    cwd: root, stdio: 'inherit', shell: process.platform === 'win32',
  });
  const stop = () => { backend.kill(); vite.kill(); };
  process.on('SIGINT', stop);
  process.on('SIGTERM', stop);
  backend.on('exit', (code) => {
    if (code && vite.exitCode === null) vite.kill();
    if (code) process.exitCode = code;
  });
  vite.on('exit', (code) => {
    if (backend.exitCode === null) backend.kill();
    process.exitCode = code ?? 0;
  });

  try {
    await waitFor(`http://127.0.0.1:${backendPort}/api/health`, backend, 'Browser backend');
    await waitFor('http://127.0.0.1:5174', vite, 'Vite');
    console.log('\nVesper is available at http://127.0.0.1:5174\n');
  } catch (error) {
    stop();
    throw error;
  }
}

main().catch((error) => { console.error(error); process.exitCode = 1; });
