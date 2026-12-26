import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from 'react';
import {
  Activity, ArrowLeft, Check, ChevronDown, CircleAlert, Download, Film, Image as ImageIcon, PanelLeftClose, PanelLeftOpen,
  FolderOpen, Gauge, HardDrive, Info, LoaderCircle, Maximize2, Pause, Play, Plus, Trash2,
  Settings, Settings2, ShieldCheck, Sparkles, Sun, Moon, Monitor, Upload, X,
} from 'lucide-react';

type ModelFile = { name: string; size: number; url: string };
type Model = { key: string; name: string; description: string; bestFor: string; size: string; estimatedBytes: number; diskBytes: number; downloaded: boolean; enabled: boolean; engine?: string; unsupported?: string | null; minimumGpuMiB?: number; files: ModelFile[] };
type MediaKind = 'video' | 'image';
type Media = { kind: MediaKind; path: string; mediaUrl: string; outputUrl?: string; outputPath?: string; name: string; width: number; height: number; fps?: number; duration?: number; hasAudio?: boolean; preview?: string; afterPreview?: string; afterPreviewFrameIndex?: number };
type Notice = { title: string; message: string; kind?: 'error' | 'success'; action?: 'downloadModel' | 'deleteModel' };
type SettingsSection = 'general' | 'appearance' | 'models';
type OutputProfileId = 'hd' | 'full_hd' | '4k' | '60fps';
const outputProfiles: { id: OutputProfileId; label: string; dimensions: string; width: number; height: number }[] = [
  { id: 'hd', label: 'HD', dimensions: '1280 × 720', width: 1280, height: 720 },
  { id: 'full_hd', label: 'Full HD', dimensions: '1920 × 1080', width: 1920, height: 1080 },
  { id: '4k', label: '4K', dimensions: '3840 × 2160', width: 3840, height: 2160 },
  { id: '60fps', label: '60 FPS', dimensions: 'Frame interpolation', width: 0, height: 0 },
];
const IMAGE_PATH_PATTERN = /\.(png|jpe?g|webp|bmp|tiff?)$/i;
const isImagePath = (path: string) => IMAGE_PATH_PATTERN.test(path);
const isImageEngine = (model: Model) => (model.engine || 'realesrgan') === 'realesrgan';

function outputDimensions(media: Media, profileId: OutputProfileId) {
  if (profileId === '60fps') return `${media.width} × ${media.height} px`;
  const profile = outputProfiles.find((item) => item.id === profileId) || outputProfiles[1];
  // Portrait sources fit inside the profile with its dimensions swapped, mirroring
  // profile_output_size() in upscaler/core/profiles.py.
  const portrait = media.height > media.width;
  const boxWidth = portrait ? profile.height : profile.width;
  const boxHeight = portrait ? profile.width : profile.height;
  const factor = Math.min(boxWidth / media.width, boxHeight / media.height);
  const even = (value: number) => Math.max(2, Math.floor(value / 2) * 2);
  return `${even(media.width * factor)} × ${even(media.height * factor)} px`;
}

function profileBoundsLabel(item: { dimensions: string; width: number; height: number }, media: Media | null) {
  if (!media || media.height <= media.width || item.width === 0) return item.dimensions;
  return `${item.height} × ${item.width}`;
}

const timecode = (seconds: number) => `${Math.floor(seconds / 60).toString().padStart(2, '0')}:${Math.floor(seconds % 60).toString().padStart(2, '0')}`;
const formatStorage = (bytes: number) => bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(2)} GiB` : `${Math.round(bytes / 1024 ** 2)} MiB`;

export default function App() {
  const [health, setHealth] = useState<any>(null);
  const [media, setMedia] = useState<Media | null>(null);
  const [mediaKind, setMediaKind] = useState<MediaKind>('video');
  const [models, setModels] = useState<Model[]>([]);
  const [selectedModel, setSelectedModel] = useState(() => localStorage.getItem('ove:model') || 'realesr-general-x4v3');
  const [profile, setProfile] = useState<OutputProfileId>(() => {
    const saved = localStorage.getItem('ove:profile');
    return saved === 'hd' || saved === '4k' || saved === '60fps' ? saved : 'full_hd';
  });
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsSection, setSettingsSection] = useState<SettingsSection>('general');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(() => localStorage.getItem('vesper:sidebar-collapsed') === 'true');
  const [deleteKey, setDeleteKey] = useState<string | null>(null);
  const [modelFilter, setModelFilter] = useState<'enabled' | 'disabled' | 'all'>('enabled');
  const [modelInfoOpen, setModelInfoOpen] = useState(false);
  const [modelSelectorOpen, setModelSelectorOpen] = useState(false);
  const [restoreLastVideo, setRestoreLastVideo] = useState(() => localStorage.getItem('ove:restore-last-video') !== 'false');
  const [theme, setTheme] = useState<'dark' | 'light' | 'system'>(() => {
    const saved = localStorage.getItem('ove:theme');
    return saved === 'light' || saved === 'system' ? saved : 'dark';
  });
  const [reduceMotion, setReduceMotion] = useState(() => localStorage.getItem('ove:reduce-motion') === 'true');
  const [systemIsLight, setSystemIsLight] = useState(false);
  const [wipe, setWipe] = useState(52);
  const [playbackTime, setPlaybackTime] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [busy, setBusy] = useState(false);
  const [cancelRequested, setCancelRequested] = useState(false);
  const [progress, setProgress] = useState(0);
  const [completedFrames, setCompletedFrames] = useState(0);
  const [totalFrames, setTotalFrames] = useState(0);
  const [previewLookupFailed, setPreviewLookupFailed] = useState(false);
  const [status, setStatus] = useState('Ready when you are');
  const [downloadKey, setDownloadKey] = useState<string | null>(null);
  const [downloadProgress, setDownloadProgress] = useState(0);
  const [continueAfterDownload, setContinueAfterDownload] = useState(false);
  const [modal, setModal] = useState<Notice | null>(null);
  const sourceVideoRef = useRef<HTMLVideoElement>(null);
  const enhancedVideoRef = useRef<HTMLVideoElement>(null);
  const modelSelectorRef = useRef<HTMLDivElement>(null);
  const previewRequestRef = useRef<number | null>(null);
  const cancelRequestedRef = useRef(false);
  const automaticDownloadRef = useRef<string | null>(null);
  const enabledModels = models.filter((model) => model.enabled);
  const selectableModels = enabledModels.filter((model) => !model.unsupported && (mediaKind === 'image' ? isImageEngine(model) : true));
  const visibleProfiles = mediaKind === 'image' ? outputProfiles.filter((item) => item.id !== '60fps') : outputProfiles;
  const managedModels = models.filter((model) => modelFilter === 'all' || (modelFilter === 'enabled' ? model.enabled : !model.enabled));
  const chosen = enabledModels.find((model) => model.key === selectedModel) || enabledModels[0];
  useEffect(() => setModelInfoOpen(false), [chosen?.key]);
  useEffect(() => {
    if (!modelSelectorOpen) return;
    const closeOnOutsideClick = (event: PointerEvent) => {
      if (!modelSelectorRef.current?.contains(event.target as Node)) setModelSelectorOpen(false);
    };
    document.addEventListener('pointerdown', closeOnOutsideClick);
    return () => document.removeEventListener('pointerdown', closeOnOutsideClick);
  }, [modelSelectorOpen]);
  const frameAfter = media?.afterPreview;
  const canProcess = Boolean(media && chosen && !busy && !downloadKey && !chosen.unsupported);
  const dimensions = useMemo(() => media ? `${media.width} × ${media.height}` : '—', [media]);
  const completedPercent = media?.outputUrl ? 100 : totalFrames ? Math.min(100, completedFrames * 100 / totalFrames) : 0;
  const timelineBackground = `linear-gradient(90deg, #4d9e86 0 ${completedPercent}%, #26384a ${completedPercent}%)`;
  const previewFps = profile === '60fps' ? 60 : media?.fps || 24;
  const currentFrameIndex = media && media.kind === 'video' ? Math.min(Math.max(0, Math.floor(playbackTime * previewFps)), totalFrames ? totalFrames - 1 : Number.MAX_SAFE_INTEGER) : 0;
  const enhancedFrameIsCurrent = Boolean(frameAfter && (!busy || (media?.afterPreviewFrameIndex ?? 0) === currentFrameIndex));

  const refresh = useCallback(async () => {
    try {
      const result = await window.ove.request('health');
      setHealth(result);
      setModels(result.models);
    } catch (error) { setModal({ title: 'Processing service unavailable', message: String(error), kind: 'error' }); }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);
  useEffect(() => {
    if (profile !== '60fps' || !models.length) return;
    const rife = models.find((model) => model.key === 'rife-60fps');
    if (!rife) return;
    if (!rife.enabled) {
      setProfile('full_hd');
      setStatus('RIFE is disabled. Enable it in Settings → Models to use the 60 FPS profile.');
      return;
    }
    setSelectedModel(rife.key);
    if (rife.downloaded || rife.unsupported || downloadKey || automaticDownloadRef.current === rife.key) return;
    void beginAutomaticDownload(rife);
  }, [profile, models, downloadKey]);
  useEffect(() => {
    if (profile !== '60fps' && selectedModel === 'rife-60fps') {
      setSelectedModel(enabledModels.find((model) => model.key !== 'rife-60fps')?.key || '');
    }
  }, [profile, selectedModel, models]);
  useEffect(() => {
    if (selectableModels.length && !selectableModels.some((model) => model.key === selectedModel)) {
      setSelectedModel(selectableModels[0].key);
    }
  }, [models, selectedModel, mediaKind]);
  useEffect(() => {
    // Still images have no frame interpolation; never leave the 60 FPS profile selected in image mode.
    if (mediaKind === 'image' && profile === '60fps') setProfile('full_hd');
  }, [mediaKind, profile]);
  useEffect(() => { localStorage.setItem('ove:model', selectedModel); }, [selectedModel]);
  useEffect(() => { localStorage.setItem('ove:profile', profile); }, [profile]);
  useEffect(() => {
    if (!models.length) return;
    const active = models.find((model) => model.key === selectedModel);
    if (active?.unsupported) {
      const fallback = selectableModels[0];
      setSelectedModel(fallback?.key || '');
      if (profile === '60fps') setProfile('full_hd');
      setStatus(fallback
        ? `${active.name} is not supported on this machine. Switched to ${fallback.name}.`
        : `${active.name} is not supported on this machine, and no supported enabled models are available.`);
    }
  }, [models, selectedModel, profile]);
  useEffect(() => { localStorage.setItem('ove:restore-last-video', String(restoreLastVideo)); }, [restoreLastVideo]);
  useEffect(() => { localStorage.setItem('vesper:sidebar-collapsed', String(sidebarCollapsed)); }, [sidebarCollapsed]);
  useEffect(() => { localStorage.setItem('ove:theme', theme); }, [theme]);
  useEffect(() => { localStorage.setItem('ove:reduce-motion', String(reduceMotion)); }, [reduceMotion]);
  useEffect(() => {
    const mediaQuery = window.matchMedia('(prefers-color-scheme: light)');
    const update = () => setSystemIsLight(mediaQuery.matches);
    update();
    mediaQuery.addEventListener('change', update);
    return () => mediaQuery.removeEventListener('change', update);
  }, []);
  useEffect(() => {
    let mounted = true;
    async function restoreActiveJob() {
      let active: any = null;
      try {
        active = await window.ove.request('process_status');
      } catch { /* An older Python bridge may not expose job recovery yet. */ }
      if (!mounted) return;
      if (active?.active) {
        setBusy(true); setCancelRequested(false); cancelRequestedRef.current = false;
        setProgress(active.percent || 0); setStatus(active.status || 'Processing…');
        setCompletedFrames(active.completedFrames || 0); setTotalFrames(active.totalFrames || 0);
        setProfile(active.profile || 'full_hd'); setSelectedModel(active.model || 'realesr-general-x4v3');
      }
      const sourcePath = active?.source || localStorage.getItem('ove:active-source') || (localStorage.getItem('ove:restore-last-video') !== 'false' ? localStorage.getItem('ove:last-source') : null);
      if (!sourcePath) return;
      const kind: MediaKind = isImagePath(sourcePath) ? 'image' : 'video';
      if (mounted) setMediaKind(kind);
      if (!active?.active && localStorage.getItem('ove:active-source') === sourcePath) {
        setStatus('Previous run stopped. Start processing to resume completed chunks.');
      }
      try {
        const result = kind === 'image'
          ? await window.ove.request('probe_image', { path: sourcePath })
          : await window.ove.request('probe_video', { path: sourcePath });
        const mediaUrl = await window.ove.registerMedia(sourcePath);
        let outputUrl: string | undefined;
        if (!active?.active) {
          const lastOutput = localStorage.getItem('ove:last-output');
          if (lastOutput) {
            try { outputUrl = await window.ove.registerMedia(lastOutput); }
            catch { localStorage.removeItem('ove:last-output'); }
          }
        }
        if (mounted) {
          setMedia({ kind, ...result, mediaUrl, outputUrl, outputPath: outputUrl ? localStorage.getItem('ove:last-output') || undefined : undefined });
          setPlaybackTime(0); setIsPlaying(false);
          if (active?.active) setStatus(active.status || 'Processing…');
          else if (outputUrl) {
            setBusy(false); setProgress(100); setStatus('Export complete');
            localStorage.removeItem('ove:active-source');
            localStorage.removeItem('ove:pending-output');
          }
        }
      } catch (error) {
        if (mounted && active?.active) setStatus(`Processing is still active; could not restore its preview: ${String(error)}`);
      }
    }
    void restoreActiveJob();
    return () => { mounted = false; };
  }, []);
  useEffect(() => {
    if (continueAfterDownload && !downloadKey && chosen?.downloaded && media) {
      setContinueAfterDownload(false);
      void startProcess();
    }
  }, [continueAfterDownload, downloadKey, chosen, media]);
  useEffect(() => window.ove.onEvent((event) => {
    if (event.event === 'model_progress') { setDownloadProgress(event.percent); setStatus(event.status); }
    if (event.event === 'model_downloaded') { automaticDownloadRef.current = null; setModels(event.models); setDownloadKey(null); setStatus('Model downloaded and ready'); }
    if (event.event === 'model_error') { automaticDownloadRef.current = null; setDownloadKey(null); setModal({ title: 'Model download failed', message: event.error, kind: 'error' }); }
    if (event.event === 'models_changed' || event.event === 'model_deleted') setModels(event.models || []);
    if (event.event === 'process_progress' && !cancelRequestedRef.current) {
      setBusy(true); setProgress(event.percent); setStatus(event.status);
      const count = event.status?.includes('inference') && /\b(\d+)\s*\/\s*(\d+)\b/.exec(event.status);
      if (count) { setCompletedFrames(Number(count[1])); setTotalFrames(Number(count[2])); }
    }
    if (event.event === 'process_frames') {
      if (!cancelRequestedRef.current) {
        setCompletedFrames(event.completed); setTotalFrames(event.total);
      }
    }
    if (event.event === 'process_preview' && event.preview && !cancelRequestedRef.current) {
      setMedia((current) => current ? { ...current, afterPreview: event.preview, afterPreviewFrameIndex: 0 } : current);
    }
    if (event.event === 'process_done') {
      const isImageOutput = /\.png$/i.test(event.output || '');
      setBusy(false); setProgress(100); setStatus('Export complete');
      cancelRequestedRef.current = false; setCancelRequested(false);
      setPreviewLookupFailed(false);
      localStorage.removeItem('ove:active-source');
      localStorage.removeItem('ove:pending-output');
      setIsPlaying(false);
      const sourceVideo = sourceVideoRef.current;
      if (sourceVideo) sourceVideo.pause();
      localStorage.setItem('ove:last-output', event.output);
      void window.ove.registerMedia(event.output).then((outputUrl) => {
        setMedia((current) => current ? { ...current, outputUrl, outputPath: event.output, afterPreview: event.preview } : current);
      }).catch((error) => {
        setModal({ title: 'Export complete', message: `The enhanced file was saved, but the comparison viewer could not open it:\n${String(error)}`, kind: 'success' });
      });
      setModal({ title: 'Export complete', message: window.ove.isBrowser
        ? (isImageOutput ? 'Enhanced image is ready. Use “Download enhanced image” in the image row to save it to your computer.' : 'Enhanced video is ready. Use “Download enhanced video” in the clip row to save it to your computer.')
        : `${isImageOutput ? 'Enhanced image saved to' : 'Enhanced video saved to'}:\n${event.output}`, kind: 'success' });
    }
    if (event.event === 'process_error') { setBusy(false); setCancelRequested(false); cancelRequestedRef.current = false; setStatus('Processing stopped. Start again to resume completed chunks.'); setModal({ title: 'Processing failed', message: `${event.error}\n\nCompleted chunks are retained when available. Start again with the same source, model, profile, and output path to resume.`, kind: 'error' }); }
    if (event.event === 'process_cancelled') {
      setBusy(false); setCancelRequested(false); cancelRequestedRef.current = false;
      setCompletedFrames(0); setTotalFrames(0); setStatus('Processing cancelled');
      setPreviewLookupFailed(false);
      localStorage.removeItem('ove:active-source');
      localStorage.removeItem('ove:pending-output');
      localStorage.removeItem('ove:last-output');
      setMedia((current) => current ? { ...current, afterPreview: undefined, afterPreviewFrameIndex: undefined, outputUrl: undefined, outputPath: undefined } : current);
    }
  }), []);
  useEffect(() => window.ove.onMenu((name) => {
    if (name === 'menu:import') void importVideo();
    if (name === 'menu:import-image') void importImage();
    if (name === 'menu:process') void startProcess();
    if (name === 'menu:system') setModal({ title: 'System information', message: (health?.checks || []).map((c: any) => `${c.ok ? '✓' : '○'}  ${c.name}: ${c.detail}`).join('\n') || 'Checking system…' });
  }), [health]);

  useEffect(() => {
    if (!busy || !media || media.kind !== 'video' || media.outputUrl || !totalFrames) {
      previewRequestRef.current = null;
      return;
    }
    const frameIndex = Math.min(Math.max(0, Math.floor(playbackTime * (profile === '60fps' ? 60 : media.fps || 24))), totalFrames - 1);
    if (frameIndex >= completedFrames) {
      previewRequestRef.current = null;
      setMedia((current) => current && current.afterPreview && current.afterPreviewFrameIndex !== frameIndex
        ? { ...current, afterPreview: undefined, afterPreviewFrameIndex: undefined } : current);
      return;
    }
    if (previewRequestRef.current === frameIndex) return;
    previewRequestRef.current = frameIndex;
    void window.ove.request('preview_frame', { index: frameIndex }).then((result) => {
      if (previewRequestRef.current !== frameIndex) return;
      if (result.preview) {
        setPreviewLookupFailed(false);
        setMedia((current) => current ? { ...current, afterPreview: result.preview, afterPreviewFrameIndex: frameIndex } : current);
      } else {
        previewRequestRef.current = null;
      }
    }).catch(() => { previewRequestRef.current = null; setPreviewLookupFailed(true); });
  }, [busy, profile, media?.path, media?.kind, media?.outputUrl, media?.fps, playbackTime, completedFrames, totalFrames]);

  async function importVideo() {
    const path = await window.ove.chooseVideo();
    if (!path) return;
    setStatus('Reading video streams…');
    try {
      const result = await window.ove.request('probe_video', { path });
      const mediaUrl = await window.ove.registerMedia(path);
      const wasBusy = busy;
      localStorage.setItem('ove:last-source', path);
      localStorage.removeItem('ove:last-output');
      setMediaKind('video');
      setMedia({ kind: 'video', ...result, mediaUrl }); setPlaybackTime(0); setIsPlaying(false); setWipe(52);
      if (!wasBusy) { setProgress(0); setCompletedFrames(0); setTotalFrames(0); setPreviewLookupFailed(false); setStatus('Video ready to enhance'); }
    } catch (error) { setStatus('Could not open video'); setModal({ title: 'Import failed', message: String(error), kind: 'error' }); }
  }

  async function importImage() {
    const path = await window.ove.chooseImage();
    if (!path) return;
    setStatus('Reading image…');
    try {
      const result = await window.ove.request('probe_image', { path });
      const mediaUrl = await window.ove.registerMedia(path);
      const wasBusy = busy;
      localStorage.setItem('ove:last-source', path);
      localStorage.removeItem('ove:last-output');
      setMediaKind('image');
      setMedia({ kind: 'image', ...result, mediaUrl }); setWipe(52);
      if (!wasBusy) { setProgress(0); setCompletedFrames(0); setTotalFrames(0); setPreviewLookupFailed(false); setStatus('Image ready to upscale'); }
    } catch (error) { setStatus('Could not open image'); setModal({ title: 'Import failed', message: String(error), kind: 'error' }); }
  }

  function selectKind(kind: MediaKind) {
    if (busy || kind === mediaKind) return;
    setMediaKind(kind);
    if (media && media.kind !== kind) {
      setMedia(null);
      setProgress(0); setCompletedFrames(0); setTotalFrames(0); setWipe(52);
      setStatus(kind === 'image' ? 'Ready to upscale an image' : 'Ready when you are');
    }
  }

  function openSettings(section: SettingsSection = 'general') {
    sourceVideoRef.current?.pause();
    enhancedVideoRef.current?.pause();
    setIsPlaying(false);
    setSettingsSection(section);
    setSettingsOpen(true);
  }

  function returnToWorkspace() {
    setSettingsOpen(false);
  }

  const appliedTheme = theme === 'system' ? (systemIsLight ? 'light' : 'dark') : theme;

  function requestModel(model: Model) {
    if (!model.enabled) return;
    if (model.unsupported) {
      setModal({ title: `${model.name} is not supported`, message: model.unsupported, kind: 'error' });
      return;
    }
    if (model.engine === 'rife') {
      setProfile('60fps');
      setSelectedModel(model.key);
      if (!model.downloaded) void beginAutomaticDownload(model);
      return;
    }
    if (profile === '60fps') setProfile('full_hd');
    setSelectedModel(model.key);
    if (model.downloaded) return;
    setModal({ title: `Download ${model.name}?`, message: `This model needs about ${model.size} of disk space. It will be saved to the project's models folder and selected automatically once ready.`, action: 'downloadModel' });
    (window as any).__pendingModel = model;
  }

  function handleModelSelectorKeyDown(event: ReactKeyboardEvent<HTMLButtonElement>) {
    const options = modelSelectorRef.current?.querySelectorAll<HTMLButtonElement>('[role="option"]');
    const isTrigger = event.currentTarget.hasAttribute('data-model-trigger');
    if (event.key === 'Escape') {
      event.preventDefault();
      setModelSelectorOpen(false);
      modelSelectorRef.current?.querySelector<HTMLButtonElement>('[data-model-trigger]')?.focus();
      return;
    }
    if (isTrigger) {
      if (event.key === 'ArrowDown' || event.key === 'ArrowUp' || event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        setModelSelectorOpen(true);
        requestAnimationFrame(() => {
          const renderedOptions = modelSelectorRef.current?.querySelectorAll<HTMLButtonElement>('[role="option"]');
          const selected = [...(renderedOptions || [])].find((option) => option.getAttribute('aria-selected') === 'true');
          (selected || renderedOptions?.[0])?.focus();
        });
      }
      return;
    }
    if (!options?.length || !['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const currentIndex = Number(event.currentTarget.dataset.modelIndex);
    const nextIndex = event.key === 'Home' ? 0
      : event.key === 'End' ? options.length - 1
        : (currentIndex + (event.key === 'ArrowDown' ? 1 : options.length - 1)) % options.length;
    options[nextIndex]?.focus();
  }

  async function downloadFromSettings(model: Model) {
    if (model.downloaded || model.unsupported || downloadKey) return;
    setDownloadKey(model.key); setDownloadProgress(0); setStatus(`Downloading ${model.name}…`);
    try { await window.ove.request('download_model', { key: model.key }); }
    catch (error) { setDownloadKey(null); setModal({ title: 'Model download failed', message: String(error), kind: 'error' }); }
  }

  async function changeModelEnabled(model: Model, enabled: boolean) {
    try {
      const result = await window.ove.request('set_model_enabled', { key: model.key, enabled });
      setModels(result.models);
      setStatus(`${model.name} ${enabled ? 'enabled' : 'disabled'}`);
    } catch (error) {
      setModal({ title: 'Could not update model', message: String(error), kind: 'error' });
    }
  }

  function requestModelDelete(model: Model) {
    setModal({
      title: `Delete ${model.name}?`,
      message: `Remove this model's downloaded files to free up to ${formatStorage(model.diskBytes || model.estimatedBytes)}. You can download it again later.`,
      action: 'deleteModel',
    });
    (window as any).__pendingModel = model;
  }

  async function beginAutomaticDownload(model: Model) {
    if (model.unsupported || model.downloaded || automaticDownloadRef.current === model.key) return;
    automaticDownloadRef.current = model.key;
    setSelectedModel(model.key);
    setDownloadKey(model.key); setDownloadProgress(0); setStatus(`Downloading ${model.name}…`);
    try { await window.ove.request('download_model', { key: model.key }); }
    catch (error) {
      automaticDownloadRef.current = null;
      setDownloadKey(null);
      setModal({ title: 'Model download failed', message: String(error), kind: 'error' });
    }
  }

  async function confirmModelDownload() {
    const model = (window as any).__pendingModel as Model | undefined;
    setModal(null); if (!model) return;
    setDownloadKey(model.key); setDownloadProgress(0); setStatus(`Downloading ${model.name}…`);
    try { await window.ove.request('download_model', { key: model.key }); }
    catch (error) { setDownloadKey(null); setModal({ title: 'Model download failed', message: String(error), kind: 'error' }); }
  }

  async function confirmModelDelete() {
    const model = (window as any).__pendingModel as Model | undefined;
    setModal(null); delete (window as any).__pendingModel;
    if (!model) return;
    setDeleteKey(model.key);
    try {
      const result = await window.ove.request('delete_model', { key: model.key });
      setModels(result.models);
      if (selectedModel === model.key) {
        if (model.key === 'rife-60fps') setProfile('full_hd');
        const next = (result.models as Model[]).find((item) => item.enabled && item.key !== model.key);
        setSelectedModel(next?.key || '');
      }
      setStatus(`${model.name} removed · ${formatStorage(result.freedBytes || 0)} freed`);
    } catch (error) {
      setModal({ title: 'Could not delete model', message: String(error), kind: 'error' });
    } finally { setDeleteKey(null); }
  }

  async function startProcess() {
    if (!media || busy) return;
    if (chosen?.unsupported) {
      setModal({ title: 'Choose a compatible model', message: chosen.unsupported, kind: 'error' });
      return;
    }
    if (!chosen?.downloaded) {
      const model = chosen;
      if (!model) { setModal({ title: 'Choose a model', message: 'Select an AI model before starting processing.', kind: 'error' }); return; }
      setModal({ title: `Download ${model.name}?`, message: `This model needs about ${model.size} of disk space. Download it now to continue.`, action: 'downloadModel' });
      (window as any).__pendingModel = model;
      setContinueAfterDownload(true);
      return;
    }
    const isImage = media.kind === 'image';
    const parsed = media.name.replace(/\.[^.]+$/, '');
    const activeSource = localStorage.getItem('ove:active-source');
    const preferredOutput = activeSource === media.path ? localStorage.getItem('ove:pending-output') || undefined : undefined;
    const output = isImage
      ? await window.ove.chooseImageOutput(`${parsed}_enhanced.png`, media.path, preferredOutput)
      : await window.ove.chooseOutput(`${parsed}_enhanced.mp4`, media.path, preferredOutput);
    if (!output) return;
    localStorage.setItem('ove:last-output', output);
    localStorage.setItem('ove:pending-output', output);
    localStorage.setItem('ove:last-source', media.path);
    localStorage.setItem('ove:active-source', media.path);
    previewRequestRef.current = null;
    setPreviewLookupFailed(false);
    cancelRequestedRef.current = false; setCancelRequested(false);
    setMedia((current) => current ? { ...current, outputUrl: undefined, outputPath: undefined, afterPreview: undefined, afterPreviewFrameIndex: undefined } : current);
    setCompletedFrames(0); setTotalFrames(0);
    setBusy(true); setProgress(0); setStatus(isImage ? 'Starting upscaling…' : 'Starting enhancement…');
    try {
      await window.ove.request(isImage ? 'start_image_process' : 'start_process',
        { source: media.path, output, model: chosen.key, profile });
    }
    catch (error) { setBusy(false); setModal({ title: 'Could not start processing', message: String(error), kind: 'error' }); }
  }

  async function cancelProcessing() {
    if (!busy || cancelRequestedRef.current) return;
    cancelRequestedRef.current = true;
    setCancelRequested(true); setStatus('Cancelling and removing temporary files…');
    try {
      const result = await window.ove.request('cancel_process');
      if (!result.accepted) {
        cancelRequestedRef.current = false; setCancelRequested(false); setStatus('No active processing job');
      }
    } catch (error) {
      cancelRequestedRef.current = false; setCancelRequested(false);
      setModal({ title: 'Could not cancel processing', message: String(error), kind: 'error' });
    }
  }

  async function togglePlayback() {
    const source = sourceVideoRef.current;
    if (!source || !media?.mediaUrl) return;
    const enhanced = enhancedVideoRef.current;
    if (source.paused) {
      if (enhanced && enhanced.readyState >= 1) enhanced.currentTime = source.currentTime;
      try {
        await source.play();
        if (enhanced) await enhanced.play();
        setIsPlaying(true);
      } catch (error) {
        setIsPlaying(false);
        setModal({ title: 'Playback unavailable', message: String(error), kind: 'error' });
      }
    } else {
      source.pause(); enhanced?.pause(); setIsPlaying(false);
    }
  }

  function seekPlayback(value: number) {
    const time = Math.max(0, Math.min(value, media?.duration || 0));
    setPlaybackTime(time);
    const source = sourceVideoRef.current;
    const enhanced = enhancedVideoRef.current;
    if (source && source.readyState >= 1) source.currentTime = time;
    if (enhanced && enhanced.readyState >= 1) enhanced.currentTime = time;
  }

  function syncEnhancedPlayback() {
    const source = sourceVideoRef.current;
    const enhanced = enhancedVideoRef.current;
    if (!source) return;
    setPlaybackTime(source.currentTime);
    if (enhanced?.readyState && Math.abs(enhanced.currentTime - source.currentTime) > 0.12) {
      enhanced.currentTime = source.currentTime;
    }
  }

  function stopPlayback() {
    enhancedVideoRef.current?.pause(); setIsPlaying(false);
  }

  return <main className="app-shell" data-theme={appliedTheme} data-desktop={!window.ove.isBrowser ? 'true' : 'false'} data-mac-desktop={window.ove.isMacDesktop ? 'true' : 'false'} data-reduced-motion={reduceMotion ? 'true' : 'false'}>
    {!window.ove.isBrowser && <aside className={`app-sidebar ${sidebarCollapsed ? 'is-collapsed' : ''}`}>
      <div className="sidebar-brand">
        <div className="brand-mark"><Sparkles size={19} /></div>
        <div className="sidebar-brand-copy"><strong>Vesper</strong><small>Media enhancer</small></div>
        <button className="sidebar-collapse" aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'} title={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'} onClick={() => setSidebarCollapsed((collapsed) => !collapsed)}>
          {sidebarCollapsed ? <PanelLeftOpen size={16} /> : <PanelLeftClose size={16} />}
        </button>
      </div>
      <nav className="app-sidebar-nav" aria-label="Main navigation">
        <button className={!settingsOpen ? 'active' : ''} title="Enhance" aria-label="Enhance" onClick={returnToWorkspace}><Film size={16} /><span className="sidebar-label">Enhance</span></button>
      </nav>
      <div className="app-sidebar-footer">
        <button className={settingsOpen ? 'active' : ''} title="Settings" aria-label="Settings" onClick={() => openSettings()}><Settings size={16} /><span className="sidebar-label">Settings</span></button>
      </div>
    </aside>}
    <div className="app-main">
    <header className="topbar">
      {window.ove.isBrowser && <>
        <div className="brand-mark"><Sparkles size={19} /></div>
        <div className="brand-name"><strong>Vesper</strong><span className="version">BETA</span></div>
      </>}
      <div className="topbar-spacer" />
      {window.ove.isBrowser && (settingsOpen
        ? <button className="quiet-button" title="Back to editor" aria-label="Back to editor" onClick={returnToWorkspace}><ArrowLeft size={15} /> Back to editor</button>
        : <button className="quiet-button" title="Settings" aria-label="Settings" onClick={() => openSettings()}><Settings size={15} /> Settings</button>)}
      <button className="quiet-button system-button" title="System information" aria-label="System information" onClick={() => setModal({ title: 'System information', message: (health?.checks || []).map((c: any) => `${c.ok ? '✓' : '○'}  ${c.name}: ${c.detail}`).join('\n') || 'Checking system…' })}><Activity size={15} /> System</button>
      {!settingsOpen && <>
        <div className="mode-toggle" role="group" aria-label="Media type">
          <button className={mediaKind === 'video' ? 'selected' : ''} title="Enhance video" aria-pressed={mediaKind === 'video'} disabled={busy} onClick={() => selectKind('video')}><Film size={13} /> Video</button>
          <button className={mediaKind === 'image' ? 'selected' : ''} title="Upscale image" aria-pressed={mediaKind === 'image'} disabled={busy} onClick={() => selectKind('image')}><ImageIcon size={13} /> Image</button>
        </div>
        <button className="primary small import-button" title={mediaKind === 'image' ? 'Import image' : 'Import video'} aria-label={mediaKind === 'image' ? 'Import image' : 'Import video'} onClick={() => void (mediaKind === 'image' ? importImage() : importVideo())}><Plus size={16} /> {mediaKind === 'image' ? 'Import image' : 'Import video'}</button>
      </>}
    </header>

    {settingsOpen ? <section className="settings-page">
      <aside className="settings-sidebar">
        <div className="settings-sidebar-heading"><Settings size={16} /> <strong>Settings</strong></div>
        <div className="settings-nav">
          <button className={settingsSection === 'general' ? 'active' : ''} onClick={() => setSettingsSection('general')}><Gauge size={15} /> General</button>
          <button className={settingsSection === 'appearance' ? 'active' : ''} onClick={() => setSettingsSection('appearance')}><Sun size={15} /> Appearance</button>
          <button className={settingsSection === 'models' ? 'active' : ''} onClick={() => setSettingsSection('models')}><Sparkles size={15} /> Models</button>
        </div>
      </aside>
      <div className="settings-content">
        <div className="settings-breadcrumb"><span>Settings</span><b>›</b><strong>{settingsSection === 'general' ? 'General' : settingsSection === 'appearance' ? 'Appearance' : 'Models'}</strong></div>
        <div className="settings-body">
          <div className="settings-title"><span className="settings-title-icon">{settingsSection === 'general' ? <Gauge size={16} /> : settingsSection === 'appearance' ? <Sun size={16} /> : <Sparkles size={16} />}</span><h1>{settingsSection === 'general' ? 'General' : settingsSection === 'appearance' ? 'Appearance' : 'Models'}</h1></div>
          {settingsSection === 'general' ? <>
            <section className="settings-card">
              <div className="setting-row">
                <div className="setting-copy"><strong>Default output profile</strong><span>Used when you start a new enhancement.</span></div>
                <div className="setting-segmented" role="group" aria-label="Default output profile">
                  {visibleProfiles.map((item) => <button key={item.id} className={profile === item.id ? 'selected' : ''} onClick={() => setProfile(item.id)} disabled={busy}>{item.label}</button>)}
                </div>
              </div>
              <div className="setting-row">
                <div className="setting-copy"><strong>Restore last video</strong><span>Reopen the last imported clip when the app starts.</span></div>
                <button className={`switch ${restoreLastVideo ? 'on' : ''}`} role="switch" aria-checked={restoreLastVideo} aria-label="Restore last video" onClick={() => setRestoreLastVideo((value) => !value)}><i /></button>
              </div>
            </section>
            <p className="settings-footnote">Your preferences are saved on this device.</p>
          </> : settingsSection === 'appearance' ? <>
            <section className="settings-card appearance-card">
              <div className="setting-row theme-row">
                <div className="setting-copy"><strong>Theme</strong><span>Choose how Vesper looks.</span></div>
                <div className="theme-options" role="group" aria-label="Theme">
                  <button className={theme === 'light' ? 'selected' : ''} onClick={() => setTheme('light')}><Sun size={15} /> Light</button>
                  <button className={theme === 'dark' ? 'selected' : ''} onClick={() => setTheme('dark')}><Moon size={15} /> Dark</button>
                  <button className={theme === 'system' ? 'selected' : ''} onClick={() => setTheme('system')}><Monitor size={15} /> System</button>
                </div>
              </div>
              <div className="setting-row">
                <div className="setting-copy"><strong>Reduce motion</strong><span>Turn off interface animations and transitions.</span></div>
                <button className={`switch ${reduceMotion ? 'on' : ''}`} role="switch" aria-checked={reduceMotion} aria-label="Reduce motion" onClick={() => setReduceMotion((value) => !value)}><i /></button>
              </div>
            </section>
            <div className="theme-preview"><div className={`theme-preview-window ${appliedTheme}`}><span /><span /><span /></div><div><strong>{theme === 'system' ? 'System theme' : `${theme[0].toUpperCase()}${theme.slice(1)} theme`}</strong><span>{theme === 'system' ? `Following your device setting · currently ${appliedTheme}` : 'Applied across the app'}</span></div></div>
            <p className="settings-footnote">Appearance preferences are saved on this device.</p>
          </> : <>
            <div className="models-intro">
              <p>Choose which models appear in the editor, download models to this device, or remove unused weights to reclaim space.</p>
              <div className="models-library-location"><HardDrive size={14} /> Library: {health?.modelsDirectory || 'project/models'}</div>
              <div className="models-library-summary">{enabledModels.length} enabled · {models.filter((model) => model.downloaded).length} downloaded</div>
            </div>
            <div className="model-library-filter" role="group" aria-label="Filter models">
              <button className={modelFilter === 'enabled' ? 'selected' : ''} onClick={() => setModelFilter('enabled')}>Enabled <span>{enabledModels.length}</span></button>
              <button className={modelFilter === 'disabled' ? 'selected' : ''} onClick={() => setModelFilter('disabled')}>Disabled <span>{models.length - enabledModels.length}</span></button>
              <button className={modelFilter === 'all' ? 'selected' : ''} onClick={() => setModelFilter('all')}>All models</button>
            </div>
            <div className="managed-model-list">
              {managedModels.length ? managedModels.map((model) => <article className={`managed-model-card ${!model.enabled ? 'is-disabled' : ''}`} key={model.key}>
                <div className="managed-model-head">
                  <div className="managed-model-title"><h2>{model.name}</h2><button className="managed-model-info" title={`Best for: ${model.bestFor}`} aria-label={`Best for ${model.name}: ${model.bestFor}`}><Info size={15} /></button><span className={`model-status-pill ${model.downloaded ? 'is-ready' : ''}`}>{model.downloaded ? 'Downloaded' : model.unsupported ? 'Unavailable here' : 'Not downloaded'}</span></div>
                  <label className="model-enable-control"><span>{model.enabled ? 'Enabled' : 'Disabled'}</span><button className={`switch ${model.enabled ? 'on' : ''}`} role="switch" aria-checked={model.enabled} aria-label={`${model.enabled ? 'Disable' : 'Enable'} ${model.name}`} onClick={() => void changeModelEnabled(model, !model.enabled)}><i /></button></label>
                </div>
                <p className="managed-model-description">{model.description}</p>
                <div className="managed-model-best"><strong>Best for</strong><p>{model.bestFor}</p></div>
                <div className="managed-model-specs">
                  <span>Engine <strong>{model.engine === 'seedvr2' ? 'SeedVR2' : model.engine === 'rife' ? 'RIFE' : 'Real-ESRGAN'}</strong></span>
                  <span>Download <strong>{model.size}</strong></span>
                  {model.minimumGpuMiB ? <span>Minimum VRAM <strong>{Math.ceil(model.minimumGpuMiB / 1024)} GiB</strong></span> : null}
                  {model.downloaded ? <span>Installed <strong>{formatStorage(model.diskBytes)}</strong></span> : null}
                </div>
                {model.unsupported && <p className="managed-model-warning"><CircleAlert size={14} /> {model.unsupported}</p>}
                <details className="managed-model-files"><summary>Model files and sources</summary>
                  <ul>{model.files.map((file) => <li key={file.name}><span>{file.name} · {formatStorage(file.size)}</span><a href={file.url} target="_blank" rel="noreferrer">Source</a></li>)}</ul>
                </details>
                {downloadKey === model.key && <div className="download-progress"><div><span>Downloading {model.name}</span><strong>{downloadProgress}%</strong></div><div className="progress-track"><i style={{ width: `${downloadProgress}%` }} /></div></div>}
                <div className="managed-model-actions">
                  {model.downloaded
                    ? <button className="quiet-button danger-action" disabled={Boolean(deleteKey || busy)} onClick={() => requestModelDelete(model)}><Trash2 size={15} /> {deleteKey === model.key ? 'Deleting…' : 'Delete download'}</button>
                    : <button className="primary" disabled={Boolean(downloadKey || model.unsupported || busy)} onClick={() => void downloadFromSettings(model)}><Download size={15} /> {downloadKey === model.key ? 'Downloading…' : `Download · ${model.size}`}</button>}
                </div>
              </article>) : <div className="models-empty">No {modelFilter} models. Change the filter to see the model library.</div>}
            </div>
            <p className="settings-footnote">Models are stored in the project models folder. Disabling a model hides it from the editor but keeps its downloaded files.</p>
          </>}
        </div>
      </div>
    </section> : <section className="workspace">
      <div className="viewer-column">
        <div className="viewer-toolbar">
          <div><span className="eyebrow">PREVIEW</span><h1>{media?.name || (mediaKind === 'image' ? 'Your next sharper image starts here' : 'Your next remaster starts here')}</h1></div>
          <button className="icon-button" title="Fit preview"><Maximize2 size={16} /></button>
        </div>
        <div className={`viewer ${media ? 'has-video' : ''}`}>
          {media?.mediaUrl ? (media.kind === 'image' ? <>
            <img className="preview-image" src={media.mediaUrl} alt={media.name} />
            {media.outputUrl
              ? <img className="preview-image after-image" src={media.outputUrl} alt="Enhanced image" style={{ clipPath: `inset(0 0 0 ${wipe}%)` }} />
              : media.afterPreview
                ? <img className="preview-image after-image" src={media.afterPreview} alt="Enhanced preview" style={{ clipPath: `inset(0 0 0 ${wipe}%)` }} />
                : <div className="after-placeholder" style={{ clipPath: `inset(0 0 0 ${wipe}%)` }}><LoaderCircle className={busy ? 'spin' : ''} size={18} />{busy ? 'Upscaling your image…' : 'Enhanced preview appears here after processing'}</div>}
            <div className="wipe-line" style={{ left: `${wipe}%` }} />
            <span className="image-tag before-tag">ORIGINAL</span><span className="image-tag after-tag">ENHANCED</span>
            <input aria-label="Before and after comparison" className="wipe-input" type="range" min="0" max="100" value={wipe} disabled={!media.afterPreview && !media.outputUrl} onChange={(event) => setWipe(Number(event.target.value))} />
          </> : <>
            <video ref={sourceVideoRef} className="preview-image" src={media.mediaUrl} playsInline preload="auto" onLoadedMetadata={() => seekPlayback(playbackTime)} onTimeUpdate={syncEnhancedPlayback} onEnded={stopPlayback} />
            {media.outputUrl
              ? <video ref={enhancedVideoRef} className="preview-image after-image" src={media.outputUrl} muted playsInline preload="auto" style={{ clipPath: `inset(0 0 0 ${wipe}%)` }} onLoadedMetadata={() => seekPlayback(playbackTime)} />
              : enhancedFrameIsCurrent
                ? <img className="preview-image after-image" src={frameAfter} style={{ clipPath: `inset(0 0 0 ${wipe}%)` }} />
              : <div className="after-placeholder" style={{ clipPath: `inset(0 0 0 ${wipe}%)` }}><LoaderCircle className={busy && !previewLookupFailed ? 'spin' : ''} size={18} />{busy ? currentFrameIndex < completedFrames ? previewLookupFailed ? 'Live frame preview is unavailable for this run; the final comparison will appear after export.' : 'Loading enhanced frame…' : `Frame ${currentFrameIndex + 1} is not upscaled yet` : 'Enhanced preview appears here after processing'}</div>}
            <div className="wipe-line" style={{ left: `${wipe}%` }} />
            <span className="image-tag before-tag">ORIGINAL</span><span className="image-tag after-tag">ENHANCED{media.outputUrl ? '' : media.afterPreviewFrameIndex != null ? ` · FRAME ${media.afterPreviewFrameIndex + 1}` : ''}</span>
            <input aria-label="Before and after comparison" className="wipe-input" type="range" min="0" max="100" value={wipe} disabled={!frameAfter && !media.outputUrl} onChange={(event) => setWipe(Number(event.target.value))} />
          </>) : <div className="empty-preview">
            <div className="empty-icon">{busy ? <LoaderCircle className="spin" size={25} /> : mediaKind === 'image' ? <ImageIcon size={27} /> : <Film size={27} />}</div>
            <h2>{busy ? 'Processing is still running' : mediaKind === 'image' ? 'Bring a photo into focus' : 'Bring a clip into focus'}</h2>
            <p>{busy ? 'The preview was disconnected while the interface refreshed. Reimport the same source to reconnect the preview; processing will continue.' : mediaKind === 'image' ? 'Import an image to inspect it and prepare an upscale.' : 'Import a video to inspect a frame and prepare an enhancement.'}</p>
            <button className="primary" onClick={() => void (mediaKind === 'image' ? importImage() : importVideo())}><Upload size={16} /> {busy ? mediaKind === 'image' ? 'Reconnect source image' : 'Reconnect source video' : mediaKind === 'image' ? 'Choose an image' : 'Choose a video'}</button>
            {!busy && <span className="format-note">{mediaKind === 'image' ? 'PNG · JPG · WEBP · BMP · TIFF' : 'MP4 · MOV · MKV · WEBM'}</span>}
          </div>}
          <div className="viewer-corner"><span className="live-dot" /> {media ? media.kind === 'image' ? 'SOURCE IMAGE' : 'SOURCE FRAME' : 'LOCAL WORKSPACE'}</div>
        </div>
        {media?.kind === 'video' && <div className="transport">
          <div className="transport-time">{timecode(playbackTime)}<span> / {media ? timecode(media.duration || 0) : '00:00'}</span></div>
          <input aria-label="Seek video" title={busy && totalFrames ? `${completedFrames} of ${totalFrames} frames enhanced. Seek within the green section to preview them.` : 'Drag to seek'} className="timeline-input" type="range" min="0" max={media?.duration || 0} step="0.01" value={Math.min(playbackTime, media?.duration || 0)} style={{ background: timelineBackground }} disabled={!media} onChange={(event) => seekPlayback(Number(event.target.value))} />
          <button className="icon-button" title={isPlaying ? 'Pause' : 'Play'} disabled={!media?.mediaUrl} onClick={() => void togglePlayback()}>{isPlaying ? <Pause size={15} /> : <Play size={15} />}</button>
        </div>}
        <div className="clip-row">
          <div className="clip-thumb">{media?.preview && <img src={media.preview} />}</div>
          <div className="clip-info"><strong>{media?.name || (busy ? 'Processing job active' : mediaKind === 'image' ? 'No image loaded' : 'No clip loaded')}</strong><span>{media ? media.kind === 'image' ? `${media.width} × ${media.height} px · still image` : `${dimensions}  ·  ${(media.fps || 0).toFixed(2)} fps  ·  ${timecode(media.duration || 0)}` : busy ? 'Reconnect its source to restore the preview' : mediaKind === 'image' ? 'Import an image to begin' : 'Import a video to begin'}</span></div>
          {media?.kind === 'video' && <span className="audio-pill">{media.hasAudio ? '♫ Audio included' : 'No audio'}</span>}
          {media?.outputPath && window.ove.downloadMedia && <button className="quiet-button" onClick={() => void window.ove.downloadMedia?.(media.outputPath!)}><Download size={15} /> Download enhanced {media.kind === 'image' ? 'image' : 'video'}</button>}
          <button className="quiet-button" onClick={() => void (media?.kind === 'image' ? importImage() : importVideo())}><FolderOpen size={15} /> {media ? 'Replace' : 'Browse'}</button>
        </div>
      </div>

      <aside className="control-panel">
        <div className="panel-heading"><span className="eyebrow">ENHANCEMENT</span><Settings2 size={17} /></div>
        <section className="control-section">
          <div className="section-title"><span>AI model</span><button className="text-icon" title="Manage models" aria-label="Manage models" onClick={() => openSettings('models')}><Settings2 size={14} /></button></div>
          {chosen ? <>
            <div className={`selected-model-card ${chosen.unsupported ? 'unsupported' : ''}`}>
              <span className="model-icon">{chosen.downloaded ? <Check size={16} /> : chosen.unsupported ? <CircleAlert size={16} /> : <Download size={15} />}</span>
              <span className="model-copy"><strong>{chosen.name}</strong><small>{chosen.downloaded ? 'Ready to process' : chosen.unsupported || chosen.description}</small></span>
              <div className={`model-info-wrap ${modelInfoOpen ? 'is-open' : ''}`}>
                <button className="model-info-button" type="button" aria-label={`What is ${chosen.name} best for?`} aria-expanded={modelInfoOpen} aria-describedby="selected-model-best-for" onClick={() => setModelInfoOpen((open) => !open)}><Info size={15} /></button>
                <span className="model-info-tooltip" id="selected-model-best-for" role="tooltip">Best for: {chosen.bestFor}</span>
              </div>
            </div>
            <div className={`model-selector-wrap ${modelSelectorOpen ? 'is-open' : ''}`} ref={modelSelectorRef}>
              <button className="model-selector" type="button" data-model-trigger aria-haspopup="listbox" aria-expanded={modelSelectorOpen} aria-label="Choose a supported enabled AI model" disabled={busy} onClick={() => setModelSelectorOpen((open) => !open)} onKeyDown={handleModelSelectorKeyDown}>
                <span>{chosen.name}{chosen.downloaded ? '' : ` · ${chosen.size}`}</span><ChevronDown size={16} />
              </button>
              {modelSelectorOpen && <div className="model-selector-menu" role="listbox" aria-label="Supported enabled AI models">
                {selectableModels.map((model, index) => <button className="model-selector-option" type="button" role="option" aria-selected={model.key === chosen.key} data-model-index={index} key={model.key} onClick={() => { requestModel(model); setModelSelectorOpen(false); }} onKeyDown={handleModelSelectorKeyDown}>
                  <span>{model.name}</span><small>{model.downloaded ? 'Downloaded' : model.size}</small>{model.key === chosen.key && <Check size={14} />}
                </button>)}
              </div>}
            </div>
            <button className="manage-models-link" onClick={() => openSettings('models')}>Manage models and downloads <span>›</span></button>
          </> : <div className="no-enabled-models"><span>No models enabled</span><button className="manage-models-link" onClick={() => openSettings('models')}>Enable models in Settings <span>›</span></button></div>}
        </section>
        <section className="control-section sizing-section">
          <div className="section-title"><span>Profiles</span><span className="subtle">{profileBoundsLabel(visibleProfiles.find((item) => item.id === profile) || outputProfiles[1], media)}</span></div>
          <div className="segmented profile-segmented" role="group" aria-label="Output profile">
            {visibleProfiles.map((item) => <button key={item.id} className={profile === item.id ? 'selected' : ''} onClick={() => setProfile(item.id)} disabled={busy} title={`${item.label} · ${profileBoundsLabel(item, media)}`}>{item.label}</button>)}
          </div>
          <p className="resolution">{mediaKind === 'image'
            ? media ? `${outputDimensions(media, profile)} · preserves source aspect ratio` : 'Output resolution appears after import'
            : profile === '60fps'
              ? media ? `${outputDimensions(media, profile)} · interpolated to 60 FPS` : 'Preserves source resolution · interpolates to 60 FPS'
              : media ? `${outputDimensions(media, profile)} · preserves source aspect ratio` : 'Output resolution appears after import'}</p>
        </section>
        <section className="control-section engine-section">
          <div className="section-title"><span>Processing engine</span><ShieldCheck size={15} /></div>
          <div className="engine-status"><span className={health?.engineReady ? 'status-green' : ''} />{health?.engineReady ? 'Engine source detected' : 'Engine installs automatically on first run'}</div>
          <div className="platform-note"><Gauge size={14} /> {navigator.platform.includes('Mac') ? 'Apple MPS or CPU' : 'CUDA GPU or CPU'} available</div>
        </section>
        <div className="panel-bottom">
          <div className="status-line"><span className={busy || downloadKey ? 'status-pulse' : ''} />{status}</div>
          <div className="progress-track large"><i style={{ width: `${progress}%` }} /></div>
          {busy
            ? <button className="process-button cancel-button" disabled={cancelRequested} onClick={() => void cancelProcessing()}><X size={16} /> {cancelRequested ? 'Cancelling…' : 'Cancel processing'}</button>
            : <button className="process-button" disabled={!canProcess} onClick={() => void startProcess()}><Play size={15} fill="currentColor" /> {mediaKind === 'image' ? 'Start upscaling' : 'Start processing'} <span>⌘ ↵</span></button>}
          <p className="privacy"><ShieldCheck size={13} /> Media stays on this device</p>
        </div>
      </aside>
    </section>}
    </div>

    {modal && <div className="modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget && !modal.action) setModal(null); }}><section className="modal">
      <button className="modal-close" onClick={() => { setModal(null); setContinueAfterDownload(false); delete (window as any).__pendingModel; }}><X size={17} /></button>
      <div className={`modal-icon ${modal.kind || ''}`}>{modal.kind === 'error' ? <CircleAlert size={20} /> : modal.kind === 'success' ? <Check size={20} /> : modal.action === 'deleteModel' ? <Trash2 size={20} /> : <Download size={20} />}</div>
      <h2>{modal.title}</h2><p>{modal.message}</p>
      <div className="modal-actions"><button className="quiet-button" onClick={() => { setModal(null); setContinueAfterDownload(false); delete (window as any).__pendingModel; }}>{modal.action ? 'Cancel' : 'Close'}</button>
        {modal.action === 'downloadModel' && <button className="primary" onClick={() => void confirmModelDownload()}><Download size={15} /> Download model</button>}
        {modal.action === 'deleteModel' && <button className="primary danger-confirm" onClick={() => void confirmModelDelete()}><Trash2 size={15} /> Delete download</button>}
      </div>
    </section></div>}
  </main>;
}