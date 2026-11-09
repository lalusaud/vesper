import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity, ArrowLeft, Check, CircleAlert, Download, Film,
  FolderOpen, Gauge, HardDrive, Info, LoaderCircle, Maximize2, Pause, Play, Plus,
  Settings, Settings2, ShieldCheck, Sparkles, Sun, Moon, Monitor, Upload, X,
} from 'lucide-react';

type Model = { key: string; name: string; description: string; size: string; estimatedBytes: number; downloaded: boolean; engine?: string; unsupported?: string | null };
type Video = { path: string; mediaUrl: string; outputUrl?: string; outputPath?: string; name: string; width: number; height: number; fps: number; duration: number; hasAudio: boolean; preview?: string; afterPreview?: string; afterPreviewFrameIndex?: number };
type Notice = { title: string; message: string; kind?: 'error' | 'success' };
type SettingsSection = 'general' | 'appearance';
type OutputProfileId = 'hd' | 'full_hd' | '4k' | '60fps';
const outputProfiles: { id: OutputProfileId; label: string; dimensions: string; width: number; height: number }[] = [
  { id: 'hd', label: 'HD', dimensions: '1280 × 720', width: 1280, height: 720 },
  { id: 'full_hd', label: 'Full HD', dimensions: '1920 × 1080', width: 1920, height: 1080 },
  { id: '4k', label: '4K', dimensions: '3840 × 2160', width: 3840, height: 2160 },
  { id: '60fps', label: '60 FPS', dimensions: 'Frame interpolation', width: 0, height: 0 },
];

function outputDimensions(video: Video, profileId: OutputProfileId) {
  if (profileId === '60fps') return `${video.width} × ${video.height} px`;
  const profile = outputProfiles.find((item) => item.id === profileId) || outputProfiles[1];
  const factor = Math.min(profile.width / video.width, profile.height / video.height);
  const even = (value: number) => Math.max(2, Math.floor(value / 2) * 2);
  return `${even(video.width * factor)} × ${even(video.height * factor)} px`;
}

const timecode = (seconds: number) => `${Math.floor(seconds / 60).toString().padStart(2, '0')}:${Math.floor(seconds % 60).toString().padStart(2, '0')}`;

export default function App() {
  const [health, setHealth] = useState<any>(null);
  const [video, setVideo] = useState<Video | null>(null);
  const [models, setModels] = useState<Model[]>([]);
  const [selectedModel, setSelectedModel] = useState(() => localStorage.getItem('ove:model') || 'realesr-general-x4v3');
  const [profile, setProfile] = useState<OutputProfileId>(() => {
    const saved = localStorage.getItem('ove:profile');
    return saved === 'hd' || saved === '4k' || saved === '60fps' ? saved : 'full_hd';
  });
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsSection, setSettingsSection] = useState<SettingsSection>('general');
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
  const [filter, setFilter] = useState<'all' | 'ready'>('all');
  const sourceVideoRef = useRef<HTMLVideoElement>(null);
  const enhancedVideoRef = useRef<HTMLVideoElement>(null);
  const previewRequestRef = useRef<number | null>(null);
  const cancelRequestedRef = useRef(false);
  const automaticDownloadRef = useRef<string | null>(null);
  const chosen = models.find((model) => model.key === selectedModel) || models.find((model) => !model.unsupported) || models[0];
  const visibleModels = filter === 'all' ? models : models.filter((model) => model.downloaded && !model.unsupported);
  const frameAfter = video?.afterPreview;
  const canProcess = Boolean(video && !busy && !downloadKey && !chosen?.unsupported);
  const dimensions = useMemo(() => video ? `${video.width} × ${video.height}` : '—', [video]);
  const completedPercent = video?.outputUrl ? 100 : totalFrames ? Math.min(100, completedFrames * 100 / totalFrames) : 0;
  const timelineBackground = `linear-gradient(90deg, #4d9e86 0 ${completedPercent}%, #26384a ${completedPercent}%)`;
  const previewFps = profile === '60fps' ? 60 : video?.fps || 24;
  const currentFrameIndex = video ? Math.min(Math.max(0, Math.floor(playbackTime * previewFps)), totalFrames ? totalFrames - 1 : Number.MAX_SAFE_INTEGER) : 0;
  const enhancedFrameIsCurrent = Boolean(frameAfter && (!busy || (video?.afterPreviewFrameIndex ?? 0) === currentFrameIndex));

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
    setSelectedModel(rife.key);
    if (rife.downloaded || rife.unsupported || downloadKey || automaticDownloadRef.current === rife.key) return;
    void beginAutomaticDownload(rife);
  }, [profile, models, downloadKey]);
  useEffect(() => {
    if (profile !== '60fps' && selectedModel === 'rife-60fps') setSelectedModel('realesr-general-x4v3');
  }, [profile, selectedModel]);
  useEffect(() => { localStorage.setItem('ove:model', selectedModel); }, [selectedModel]);
  useEffect(() => { localStorage.setItem('ove:profile', profile); }, [profile]);
  useEffect(() => {
    if (!models.length) return;
    const active = models.find((model) => model.key === selectedModel);
    if (active?.unsupported && profile !== '60fps') {
      setSelectedModel(models.find((model) => !model.unsupported)?.key || models[0]?.key);
      setStatus(`${active.name} is not supported on this machine. Switched to a compatible model.`);
    } else if (active?.unsupported) {
      setStatus(`${active.name} is not supported on this machine. ${active.unsupported}`);
    }
  }, [models, selectedModel, profile]);
  useEffect(() => { localStorage.setItem('ove:restore-last-video', String(restoreLastVideo)); }, [restoreLastVideo]);
  useEffect(() => { localStorage.setItem('ove:theme', theme); }, [theme]);
  useEffect(() => { localStorage.setItem('ove:reduce-motion', String(reduceMotion)); }, [reduceMotion]);
  useEffect(() => {
    const media = window.matchMedia('(prefers-color-scheme: light)');
    const update = () => setSystemIsLight(media.matches);
    update();
    media.addEventListener('change', update);
    return () => media.removeEventListener('change', update);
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
        setProgress(active.percent || 0); setStatus(active.status || 'Processing video…');
        setCompletedFrames(active.completedFrames || 0); setTotalFrames(active.totalFrames || 0);
        setProfile(active.profile || 'full_hd'); setSelectedModel(active.model || 'realesr-general-x4v3');
      }
      const sourcePath = active?.source || localStorage.getItem('ove:active-source') || (localStorage.getItem('ove:restore-last-video') !== 'false' ? localStorage.getItem('ove:last-source') : null);
      if (!sourcePath) return;
      if (!active?.active && localStorage.getItem('ove:active-source') === sourcePath) {
        setStatus('Previous run stopped. Start processing to resume completed chunks.');
      }
      try {
        const result = await window.ove.request('probe_video', { path: sourcePath });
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
          setVideo({ ...result, mediaUrl, outputUrl, outputPath: outputUrl ? localStorage.getItem('ove:last-output') || undefined : undefined });
          setPlaybackTime(0); setIsPlaying(false);
          if (active?.active) setStatus(active.status || 'Processing video…');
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
    if (continueAfterDownload && !downloadKey && chosen?.downloaded && video) {
      setContinueAfterDownload(false);
      void startProcess();
    }
  }, [continueAfterDownload, downloadKey, chosen, video]);
  useEffect(() => window.ove.onEvent((event) => {
    if (event.event === 'model_progress') { setDownloadProgress(event.percent); setStatus(event.status); }
    if (event.event === 'model_downloaded') { automaticDownloadRef.current = null; setModels(event.models); setDownloadKey(null); setStatus('Model downloaded and ready'); }
    if (event.event === 'model_error') { automaticDownloadRef.current = null; setDownloadKey(null); setModal({ title: 'Model download failed', message: event.error, kind: 'error' }); }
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
      setVideo((current) => current ? { ...current, afterPreview: event.preview, afterPreviewFrameIndex: 0 } : current);
    }
    if (event.event === 'process_done') {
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
        setVideo((current) => current ? { ...current, outputUrl, outputPath: event.output, afterPreview: event.preview } : current);
      }).catch((error) => {
        setModal({ title: 'Export complete', message: `The video was saved, but the comparison player could not open it:\n${String(error)}`, kind: 'success' });
      });
      setModal({ title: 'Export complete', message: window.ove.isBrowser ? 'Enhanced video is ready. Use “Download enhanced video” in the clip row to save it to your computer.' : `Enhanced video saved to:\n${event.output}`, kind: 'success' });
    }
    if (event.event === 'process_error') { setBusy(false); setCancelRequested(false); cancelRequestedRef.current = false; setStatus('Processing stopped. Start again to resume completed chunks.'); setModal({ title: 'Processing failed', message: `${event.error}\n\nCompleted chunks are retained when available. Start again with the same source, model, profile, and output path to resume.`, kind: 'error' }); }
    if (event.event === 'process_cancelled') {
      setBusy(false); setCancelRequested(false); cancelRequestedRef.current = false;
      setCompletedFrames(0); setTotalFrames(0); setStatus('Processing cancelled');
      setPreviewLookupFailed(false);
      localStorage.removeItem('ove:active-source');
      localStorage.removeItem('ove:pending-output');
      localStorage.removeItem('ove:last-output');
      setVideo((current) => current ? { ...current, afterPreview: undefined, afterPreviewFrameIndex: undefined, outputUrl: undefined, outputPath: undefined } : current);
    }
  }), []);
  useEffect(() => window.ove.onMenu((name) => {
    if (name === 'menu:import') void importVideo();
    if (name === 'menu:process') void startProcess();
    if (name === 'menu:system') setModal({ title: 'System information', message: (health?.checks || []).map((c: any) => `${c.ok ? '✓' : '○'}  ${c.name}: ${c.detail}`).join('\n') || 'Checking system…' });
  }), [health]);

  useEffect(() => {
    if (!busy || !video || video.outputUrl || !totalFrames) {
      previewRequestRef.current = null;
      return;
    }
    const frameIndex = Math.min(Math.max(0, Math.floor(playbackTime * (profile === '60fps' ? 60 : video.fps || 24))), totalFrames - 1);
    if (frameIndex >= completedFrames) {
      previewRequestRef.current = null;
      setVideo((current) => current && current.afterPreview && current.afterPreviewFrameIndex !== frameIndex
        ? { ...current, afterPreview: undefined, afterPreviewFrameIndex: undefined } : current);
      return;
    }
    if (previewRequestRef.current === frameIndex) return;
    previewRequestRef.current = frameIndex;
    void window.ove.request('preview_frame', { index: frameIndex }).then((result) => {
      if (previewRequestRef.current !== frameIndex) return;
      if (result.preview) {
        setPreviewLookupFailed(false);
        setVideo((current) => current ? { ...current, afterPreview: result.preview, afterPreviewFrameIndex: frameIndex } : current);
      } else {
        previewRequestRef.current = null;
      }
    }).catch(() => { previewRequestRef.current = null; setPreviewLookupFailed(true); });
  }, [busy, profile, video?.path, video?.outputUrl, video?.fps, playbackTime, completedFrames, totalFrames]);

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
      setVideo({ ...result, mediaUrl }); setPlaybackTime(0); setIsPlaying(false); setWipe(52);
      if (!wasBusy) { setProgress(0); setCompletedFrames(0); setTotalFrames(0); setPreviewLookupFailed(false); setStatus('Video ready to enhance'); }
    } catch (error) { setStatus('Could not open video'); setModal({ title: 'Import failed', message: String(error), kind: 'error' }); }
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
    setModal({ title: `Download ${model.name}?`, message: `This model needs about ${model.size} of disk space. It will be saved to the project's models folder and selected automatically once ready.` });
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

  async function startProcess() {
    if (!video || busy) return;
    if (chosen?.unsupported) {
      setModal({ title: 'Choose a compatible model', message: chosen.unsupported, kind: 'error' });
      return;
    }
    if (!chosen?.downloaded) {
      const model = chosen;
      if (!model) { setModal({ title: 'Choose a model', message: 'Select an AI model before starting processing.', kind: 'error' }); return; }
      setModal({ title: `Download ${model.name}?`, message: `This model needs about ${model.size} of disk space. Download it now to continue.` });
      (window as any).__pendingModel = model;
      setContinueAfterDownload(true);
      return;
    }
    const parsed = video.name.replace(/\.[^.]+$/, '');
    const activeSource = localStorage.getItem('ove:active-source');
    const preferredOutput = activeSource === video.path ? localStorage.getItem('ove:pending-output') || undefined : undefined;
    const output = await window.ove.chooseOutput(`${parsed}_enhanced.mp4`, video.path, preferredOutput);
    if (!output) return;
    localStorage.setItem('ove:last-output', output);
    localStorage.setItem('ove:pending-output', output);
    localStorage.setItem('ove:last-source', video.path);
    localStorage.setItem('ove:active-source', video.path);
    previewRequestRef.current = null;
    setPreviewLookupFailed(false);
    cancelRequestedRef.current = false; setCancelRequested(false);
    setVideo((current) => current ? { ...current, outputUrl: undefined, outputPath: undefined, afterPreview: undefined, afterPreviewFrameIndex: undefined } : current);
    setCompletedFrames(0); setTotalFrames(0);
    setBusy(true); setProgress(0); setStatus('Starting enhancement…');
    try { await window.ove.request('start_process', { source: video.path, output, model: selectedModel, profile }); }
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
    if (!source || !video?.mediaUrl) return;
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
    const time = Math.max(0, Math.min(value, video?.duration || 0));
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

  return <main className="app-shell" data-theme={appliedTheme} data-reduced-motion={reduceMotion ? 'true' : 'false'}>
    <header className="topbar">
      <div className="brand-mark"><Sparkles size={19} /></div>
      <div className="brand-name"><strong>Vesper</strong><span className="version">BETA</span></div>
      <div className="topbar-spacer" />
      {settingsOpen
        ? <button className="quiet-button" title="Back to editor" aria-label="Back to editor" onClick={returnToWorkspace}><ArrowLeft size={15} /> Back to editor</button>
        : <button className="quiet-button" title="Settings" aria-label="Settings" onClick={() => openSettings()}><Settings size={15} /> Settings</button>}
      <button className="quiet-button system-button" title="System information" aria-label="System information" onClick={() => setModal({ title: 'System information', message: (health?.checks || []).map((c: any) => `${c.ok ? '✓' : '○'}  ${c.name}: ${c.detail}`).join('\n') || 'Checking system…' })}><Activity size={15} /> System</button>
      {!settingsOpen && <button className="primary small import-button" title="Import video" aria-label="Import video" onClick={() => void importVideo()}><Plus size={16} /> Import video</button>}
    </header>

    {settingsOpen ? <section className="settings-page">
      <aside className="settings-sidebar">
        <div className="settings-sidebar-heading"><Settings size={16} /> <strong>Settings</strong></div>
        <div className="settings-nav">
          <button className={settingsSection === 'general' ? 'active' : ''} onClick={() => setSettingsSection('general')}><Gauge size={15} /> General</button>
          <button className={settingsSection === 'appearance' ? 'active' : ''} onClick={() => setSettingsSection('appearance')}><Sun size={15} /> Appearance</button>
        </div>
      </aside>
      <div className="settings-content">
        <div className="settings-breadcrumb"><span>Settings</span><b>›</b><strong>{settingsSection === 'general' ? 'General' : 'Appearance'}</strong></div>
        <div className="settings-body">
          <div className="settings-title"><span className="settings-title-icon">{settingsSection === 'general' ? <Gauge size={16} /> : <Sun size={16} />}</span><h1>{settingsSection === 'general' ? 'General' : 'Appearance'}</h1></div>
          {settingsSection === 'general' ? <>
            <section className="settings-card">
              <div className="setting-row">
                <div className="setting-copy"><strong>Default output profile</strong><span>Used when you start a new enhancement.</span></div>
                <div className="setting-segmented" role="group" aria-label="Default output profile">
                  {outputProfiles.map((item) => <button key={item.id} className={profile === item.id ? 'selected' : ''} onClick={() => setProfile(item.id)} disabled={busy}>{item.label}</button>)}
                </div>
              </div>
              <div className="setting-row">
                <div className="setting-copy"><strong>Restore last video</strong><span>Reopen the last imported clip when the app starts.</span></div>
                <button className={`switch ${restoreLastVideo ? 'on' : ''}`} role="switch" aria-checked={restoreLastVideo} aria-label="Restore last video" onClick={() => setRestoreLastVideo((value) => !value)}><i /></button>
              </div>
            </section>
            <p className="settings-footnote">Your preferences are saved on this device.</p>
          </> : <>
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
          </>}
        </div>
      </div>
    </section> : <section className="workspace">
      <div className="viewer-column">
        <div className="viewer-toolbar">
          <div><span className="eyebrow">PREVIEW</span><h1>{video?.name || 'Your next remaster starts here'}</h1></div>
          <button className="icon-button" title="Fit preview"><Maximize2 size={16} /></button>
        </div>
        <div className={`viewer ${video ? 'has-video' : ''}`}>
          {video?.mediaUrl ? <>
            <video ref={sourceVideoRef} className="preview-image" src={video.mediaUrl} playsInline preload="auto" onLoadedMetadata={() => seekPlayback(playbackTime)} onTimeUpdate={syncEnhancedPlayback} onEnded={stopPlayback} />
            {video.outputUrl
              ? <video ref={enhancedVideoRef} className="preview-image after-image" src={video.outputUrl} muted playsInline preload="auto" style={{ clipPath: `inset(0 0 0 ${wipe}%)` }} onLoadedMetadata={() => seekPlayback(playbackTime)} />
              : enhancedFrameIsCurrent
                ? <img className="preview-image after-image" src={frameAfter} style={{ clipPath: `inset(0 0 0 ${wipe}%)` }} />
              : <div className="after-placeholder" style={{ clipPath: `inset(0 0 0 ${wipe}%)` }}><LoaderCircle className={busy && !previewLookupFailed ? 'spin' : ''} size={18} />{busy ? currentFrameIndex < completedFrames ? previewLookupFailed ? 'Live frame preview is unavailable for this run; the final comparison will appear after export.' : 'Loading enhanced frame…' : `Frame ${currentFrameIndex + 1} is not upscaled yet` : 'Enhanced preview appears here after processing'}</div>}
            <div className="wipe-line" style={{ left: `${wipe}%` }} />
            <span className="image-tag before-tag">ORIGINAL</span><span className="image-tag after-tag">ENHANCED{video.outputUrl ? '' : video.afterPreviewFrameIndex != null ? ` · FRAME ${video.afterPreviewFrameIndex + 1}` : ''}</span>
            <input aria-label="Before and after comparison" className="wipe-input" type="range" min="0" max="100" value={wipe} disabled={!frameAfter && !video.outputUrl} onChange={(event) => setWipe(Number(event.target.value))} />
          </> : <div className="empty-preview">
            <div className="empty-icon">{busy ? <LoaderCircle className="spin" size={25} /> : <Film size={27} />}</div>
            <h2>{busy ? 'Processing is still running' : 'Bring a clip into focus'}</h2>
            <p>{busy ? 'The preview was disconnected while the interface refreshed. Reimport the same source video to reconnect the preview; processing will continue.' : 'Import a video to inspect a frame and prepare an enhancement.'}</p>
            <button className="primary" onClick={() => void importVideo()}><Upload size={16} /> {busy ? 'Reconnect source video' : 'Choose a video'}</button>
            {!busy && <span className="format-note">MP4 · MOV · MKV · WEBM</span>}
          </div>}
          <div className="viewer-corner"><span className="live-dot" /> {video ? 'SOURCE FRAME' : 'LOCAL WORKSPACE'}</div>
        </div>
        <div className="transport">
          <div className="transport-time">{timecode(playbackTime)}<span> / {video ? timecode(video.duration) : '00:00'}</span></div>
          <input aria-label="Seek video" title={busy && totalFrames ? `${completedFrames} of ${totalFrames} frames enhanced. Seek within the green section to preview them.` : 'Drag to seek'} className="timeline-input" type="range" min="0" max={video?.duration || 0} step="0.01" value={Math.min(playbackTime, video?.duration || 0)} style={{ background: timelineBackground }} disabled={!video} onChange={(event) => seekPlayback(Number(event.target.value))} />
          <button className="icon-button" title={isPlaying ? 'Pause' : 'Play'} disabled={!video?.mediaUrl} onClick={() => void togglePlayback()}>{isPlaying ? <Pause size={15} /> : <Play size={15} />}</button>
        </div>
        <div className="clip-row">
          <div className="clip-thumb">{video?.preview && <img src={video.preview} />}</div>
          <div className="clip-info"><strong>{video?.name || (busy ? 'Processing job active' : 'No clip loaded')}</strong><span>{video ? `${dimensions}  ·  ${video.fps.toFixed(2)} fps  ·  ${timecode(video.duration)}` : busy ? 'Reconnect its source to restore the preview' : 'Import a video to begin'}</span></div>
          {video && <span className="audio-pill">{video.hasAudio ? '♫ Audio included' : 'No audio'}</span>}
          {video?.outputPath && window.ove.downloadMedia && <button className="quiet-button" onClick={() => void window.ove.downloadMedia?.(video.outputPath!)}><Download size={15} /> Download enhanced video</button>}
          <button className="quiet-button" onClick={() => void importVideo()}><FolderOpen size={15} /> {video ? 'Replace' : 'Browse'}</button>
        </div>
      </div>

      <aside className="control-panel">
        <div className="panel-heading"><span className="eyebrow">ENHANCEMENT</span><Settings2 size={17} /></div>
        <section className="control-section">
          <div className="section-title"><span>AI model</span><button className="text-icon" title="About model downloads" onClick={() => setModal({ title: 'Model library', message: `Models are stored locally in ${health?.modelsDirectory || 'models/'}. Downloaded models are marked as ready. SeedVR2 diffusion models additionally need an NVIDIA GPU with enough memory; their availability is detected automatically.` })}><Info size={14} /></button></div>
          <div className="model-filter"><button className={filter === 'all' ? 'selected' : ''} onClick={() => setFilter('all')}>All models</button><button className={filter === 'ready' ? 'selected' : ''} onClick={() => setFilter('ready')}>Downloaded</button></div>
          <div className="model-list">{visibleModels.map((model) => <button className={`model-card ${selectedModel === model.key ? 'active' : ''} ${model.unsupported ? 'unsupported' : ''}`} key={model.key} onClick={() => requestModel(model)} title={model.unsupported || undefined}>
            <span className="model-icon">{model.unsupported ? <CircleAlert size={16} /> : model.downloaded ? <Check size={16} /> : <Download size={15} />}</span>
            <span className="model-copy"><strong>{model.name}</strong><small>{model.unsupported || model.description}</small></span>
            <span className={`model-state ${!model.unsupported && model.downloaded ? 'ready' : model.unsupported ? 'blocked' : ''}`}>{model.unsupported ? 'Unsupported' : model.downloaded ? 'Ready' : model.size}</span>
          </button>)}</div>
          {downloadKey && <div className="download-progress"><div><span>Downloading model</span><strong>{downloadProgress}%</strong></div><div className="progress-track"><i style={{ width: `${downloadProgress}%` }} /></div></div>}
          <div className="storage-note"><HardDrive size={13} /> Stored in project/models</div>
        </section>
        <section className="control-section sizing-section">
          <div className="section-title"><span>Profiles</span><span className="subtle">{outputProfiles.find((item) => item.id === profile)?.dimensions}</span></div>
          <div className="segmented profile-segmented" role="group" aria-label="Output profile">
            {outputProfiles.map((item) => <button key={item.id} className={profile === item.id ? 'selected' : ''} onClick={() => setProfile(item.id)} disabled={busy} title={`${item.label} · ${item.dimensions}`}>{item.label}</button>)}
          </div>
          <p className="resolution">{profile === '60fps' ? video ? `${outputDimensions(video, profile)} · interpolated to 60 FPS` : 'Preserves source resolution · interpolates to 60 FPS' : video ? `${outputDimensions(video, profile)} · preserves source aspect ratio` : 'Output resolution appears after import'}</p>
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
            : <button className="process-button" disabled={!canProcess} onClick={() => void startProcess()}><Play size={15} fill="currentColor" /> Start processing <span>⌘ ↵</span></button>}
          <p className="privacy"><ShieldCheck size={13} /> Media stays on this device</p>
        </div>
      </aside>
    </section>}

    {modal && <div className="modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) setModal(null); }}><section className="modal">
      <button className="modal-close" onClick={() => { setModal(null); setContinueAfterDownload(false); delete (window as any).__pendingModel; }}><X size={17} /></button>
      <div className={`modal-icon ${modal.kind || ''}`}>{modal.kind === 'error' ? <CircleAlert size={20} /> : modal.kind === 'success' ? <Check size={20} /> : <Download size={20} />}</div>
      <h2>{modal.title}</h2><p>{modal.message}</p>
      <div className="modal-actions"><button className="quiet-button" onClick={() => { setModal(null); setContinueAfterDownload(false); delete (window as any).__pendingModel; }}>{modal.title.startsWith('Download ') ? 'Cancel' : 'Close'}</button>
        {modal.title.startsWith('Download ') && <button className="primary" onClick={() => void confirmModelDownload()}><Download size={15} /> Download model</button>}
      </div>
    </section></div>}
  </main>;
}
