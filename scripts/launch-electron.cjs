const { spawn } = require('node:child_process');
const { setTimeout: delay } = require('node:timers/promises');
const path = require('node:path');

async function main() {
  const vite = spawn(process.platform === 'win32' ? 'npx.cmd' : 'npx', ['vite', '--host', '127.0.0.1'], {
    cwd: path.resolve(__dirname, '..'), stdio: 'inherit', shell: process.platform === 'win32',
  });
  let electron;
  const stop = () => { vite.kill(); electron?.kill(); };
  process.on('SIGINT', stop); process.on('SIGTERM', stop);
  for (let i = 0; i < 100; i++) {
    try { await fetch('http://127.0.0.1:5173'); break; }
    catch { await delay(250); }
  }
  try { await fetch('http://127.0.0.1:5173'); }
  catch { throw new Error('Vite did not start on 127.0.0.1:5173.'); }
  electron = spawn(process.platform === 'win32' ? 'npx.cmd' : 'npx', ['electron', '.'], {
    cwd: path.resolve(__dirname, '..'), stdio: 'inherit', shell: process.platform === 'win32',
  });
  electron.on('exit', (code) => { vite.kill(); process.exitCode = code ?? 0; });
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
