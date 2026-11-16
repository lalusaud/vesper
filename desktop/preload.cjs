const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('ove', {
  isBrowser: false,
  isMacDesktop: process.platform === 'darwin',
  request: (method, params = {}) => ipcRenderer.invoke('backend:request', method, params),
  registerMedia: (filePath) => ipcRenderer.invoke('media:register', filePath),
  chooseVideo: () => ipcRenderer.invoke('dialog:open-video'),
  chooseOutput: (defaultName, sourcePath, preferredPath) => ipcRenderer.invoke('dialog:save-output', defaultName, sourcePath, preferredPath),
  onEvent: (callback) => {
    const listener = (_event, payload) => callback(payload);
    ipcRenderer.on('backend:event', listener);
    return () => ipcRenderer.removeListener('backend:event', listener);
  },
  onMenu: (callback) => {
    const listener = (_event, name) => callback(name);
    for (const channel of ['menu:import', 'menu:process', 'menu:system']) ipcRenderer.on(channel, listener);
    return () => { for (const channel of ['menu:import', 'menu:process', 'menu:system']) ipcRenderer.removeListener(channel, listener); };
  },
});
