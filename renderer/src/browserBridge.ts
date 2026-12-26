export type OveEvent = Record<string, any> & { event: string };

export interface OveBridge {
  readonly isBrowser: boolean;
  readonly isMacDesktop: boolean;
  request(method: string, params?: Record<string, unknown>): Promise<any>;
  registerMedia(filePath: string): Promise<string>;
  chooseVideo(): Promise<string | null>;
  chooseImage(): Promise<string | null>;
  chooseOutput(defaultName: string, sourcePath: string, preferredPath?: string): Promise<string | null>;
  chooseImageOutput(defaultName: string, sourcePath: string, preferredPath?: string): Promise<string | null>;
  downloadMedia?(filePath: string): Promise<void>;
  onEvent(callback: (event: OveEvent) => void): () => void;
  onMenu(callback: (name: string) => void): () => void;
}

async function jsonRequest<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.error || `Browser service error (${response.status}).`);
  return payload as T;
}

function chooseFile(accept: string): Promise<File | null> {
  return new Promise((resolve) => {
    const picker = document.createElement('input');
    picker.type = 'file';
    picker.accept = accept;
    picker.onchange = () => resolve(picker.files?.[0] || null);
    picker.addEventListener('cancel', () => resolve(null), { once: true });
    picker.click();
  });
}

const VIDEO_ACCEPT = 'video/mp4,video/quicktime,video/x-matroska,video/webm,video/x-msvideo,video/x-m4v';
const IMAGE_ACCEPT = 'image/png,image/jpeg,image/webp,image/bmp,image/tiff';

export function createBrowserBridge(): OveBridge {
  const listeners = new Set<(event: OveEvent) => void>();
  const events = new EventSource('/api/events');
  events.onmessage = (message) => {
    try {
      const event = JSON.parse(message.data) as OveEvent;
      listeners.forEach((callback) => callback(event));
    } catch (error) {
      console.error('Could not read processing event:', error);
    }
  };
  events.onerror = () => {
    // EventSource reconnects automatically when the local Python service returns.
  };

  return {
    isBrowser: true,
    isMacDesktop: false,
    async request(method, params = {}) {
      const payload = await jsonRequest<{ result: any }>('/api/request', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ method, params }),
      });
      return payload.result;
    },
    async registerMedia(filePath) {
      const result = await jsonRequest<{ url: string }>('/api/media/register', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: filePath }),
      });
      return new URL(result.url, window.location.href).toString();
    },
    async chooseVideo() {
      const file = await chooseFile(VIDEO_ACCEPT);
      if (!file) return null;
      const result = await jsonRequest<{ path: string }>(`/api/upload?name=${encodeURIComponent(file.name)}`, {
        method: 'POST', headers: { 'Content-Type': file.type || 'application/octet-stream' }, body: file,
      });
      return result.path;
    },
    async chooseImage() {
      const file = await chooseFile(IMAGE_ACCEPT);
      if (!file) return null;
      const result = await jsonRequest<{ path: string }>(`/api/upload?name=${encodeURIComponent(file.name)}`, {
        method: 'POST', headers: { 'Content-Type': file.type || 'application/octet-stream' }, body: file,
      });
      return result.path;
    },
    async chooseOutput(defaultName, sourcePath, preferredPath) {
      const result = await jsonRequest<{ path: string }>('/api/output', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: defaultName, source: sourcePath, preferred: preferredPath }),
      });
      return result.path;
    },
    async chooseImageOutput(defaultName, sourcePath, preferredPath) {
      const result = await jsonRequest<{ path: string }>('/api/output', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: defaultName, source: sourcePath, preferred: preferredPath }),
      });
      return result.path;
    },
    async downloadMedia(filePath) {
      const result = await jsonRequest<{ downloadUrl: string; name: string }>('/api/media/register', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: filePath }),
      });
      const anchor = document.createElement('a');
      anchor.href = new URL(result.downloadUrl, window.location.href).toString();
      anchor.download = result.name;
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
    },
    onEvent(callback) {
      listeners.add(callback);
      return () => listeners.delete(callback);
    },
    onMenu() {
      return () => undefined;
    },
  };
}
