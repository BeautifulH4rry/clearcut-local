import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { EMPTY_SNAPSHOT, Engine, type EngineSnapshot, type Mode } from './engine';
import { Segmenter, type AiStatus, type ModelStatus } from './ai/segmenter';
import { dict, type Dict, type Lang } from './i18n';
import * as I from './icons';

const ACCEPT = ['image/png', 'image/jpeg', 'image/webp'];

function initialLang(): Lang {
  try {
    const saved = localStorage.getItem('cc-lang');
    if (saved === 'en' || saved === 'ja') return saved;
  } catch {
    /* storage unavailable */
  }
  return 'en';
}

function baseName(name: string) {
  const n = name.replace(/\.[^.]+$/, '').trim();
  return n && n !== 'image' ? n : 'clearcut';
}

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const hostRef = useRef<HTMLDivElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const engineRef = useRef<Engine | null>(null);

  const [snap, setSnap] = useState<EngineSnapshot>(EMPTY_SNAPSHOT);
  const [lang, setLang] = useState<Lang>(initialLang);
  const [mode, setMode] = useState<Mode>('keep');
  const [ai, setAi] = useState<AiStatus>({
    sam: { state: 'idle', progress: 0 },
    inpaint: { state: 'idle', progress: 0 },
    phase: null,
  });
  const [trim, setTrim] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [error, setError] = useState<keyof Dict | null>(null);
  const [notice, setNotice] = useState<keyof Dict | null>(null);
  const [fileName, setFileName] = useState('clearcut');
  const [busy, setBusy] = useState(false);
  const t = dict[lang];

  useEffect(() => {
    const seg = new Segmenter();
    const unsub = seg.subscribe(setAi);
    const engine = new Engine(canvasRef.current!, hostRef.current!, {
      onChange: setSnap,
      detect: (original, pts) => seg.detect(original, pts),
      fill: (image, mask) => seg.fill(image, mask),
      onCut: (m) => setNotice(m.ai ? null : 'aiNone'),
    });
    engineRef.current = engine;
    // Warm up the local AI model in the background.
    const warm = setTimeout(() => void seg.load('sam').catch(() => {}), 300);
    return () => {
      clearTimeout(warm);
      unsub();
      engine.dispose();
      engineRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (engineRef.current) engineRef.current.mode = mode;
  }, [mode]);

  useEffect(() => {
    document.documentElement.lang = lang;
    try {
      localStorage.setItem('cc-lang', lang);
    } catch {
      /* ignore */
    }
  }, [lang]);

  useEffect(() => {
    if (!error) return;
    const id = setTimeout(() => setError(null), 3500);
    return () => clearTimeout(id);
  }, [error]);

  useEffect(() => {
    if (!notice) return;
    const id = setTimeout(() => setNotice(null), 3500);
    return () => clearTimeout(id);
  }, [notice]);

  const loadFile = useCallback(async (file: File | null | undefined) => {
    if (!file) return;
    if (!ACCEPT.includes(file.type)) {
      setError('errUnsupported');
      return;
    }
    const url = URL.createObjectURL(file);
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      engineRef.current?.load(img, img.naturalWidth, img.naturalHeight);
      setFileName(baseName(file.name));
      setError(null);
    } catch {
      setError('errLoad');
    } finally {
      URL.revokeObjectURL(url);
    }
  }, []);

  // Drag & drop anywhere + clipboard paste.
  useEffect(() => {
    const hasFiles = (e: DragEvent) => !!e.dataTransfer && [...e.dataTransfer.types].includes('Files');
    const over = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
      setDragOver(true);
    };
    const leave = (e: DragEvent) => {
      if (!e.relatedTarget) setDragOver(false);
    };
    const drop = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      setDragOver(false);
      void loadFile(e.dataTransfer?.files[0]);
    };
    const paste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const it of items) {
        if (it.kind === 'file' && it.type.startsWith('image/')) {
          e.preventDefault();
          void loadFile(it.getAsFile());
          return;
        }
      }
    };
    window.addEventListener('dragenter', over);
    window.addEventListener('dragover', over);
    window.addEventListener('dragleave', leave);
    window.addEventListener('drop', drop);
    window.addEventListener('paste', paste);
    return () => {
      window.removeEventListener('dragenter', over);
      window.removeEventListener('dragover', over);
      window.removeEventListener('dragleave', leave);
      window.removeEventListener('drop', drop);
      window.removeEventListener('paste', paste);
    };
  }, [loadFile]);

  // Keyboard shortcuts.
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      const eng = engineRef.current;
      if (!eng) return;
      const mod = e.ctrlKey || e.metaKey;
      const k = e.key.toLowerCase();
      if (mod && k === 'z') {
        e.preventDefault();
        if (e.shiftKey) eng.redo();
        else eng.undo();
        return;
      }
      if (mod && k === 'y') {
        e.preventDefault();
        eng.redo();
        return;
      }
      if (mod || e.altKey) return;
      if (e.code === 'Space') {
        e.preventDefault();
        if (!e.repeat) eng.setSpace(true);
        return;
      }
      if (e.repeat) return;
      if (k === 'escape') eng.cancelPath();
      else if (k === 'k') setMode('keep');
      else if (k === 'e') setMode('erase');
      else if (k === 'f') eng.fit();
    };
    const up = (e: KeyboardEvent) => {
      if (e.code === 'Space') {
        e.preventDefault();
        engineRef.current?.setSpace(false);
      }
    };
    const blur = () => engineRef.current?.setSpace(false);
    window.addEventListener('keydown', down);
    window.addEventListener('keyup', up);
    window.addEventListener('blur', blur);
    return () => {
      window.removeEventListener('keydown', down);
      window.removeEventListener('keyup', up);
      window.removeEventListener('blur', blur);
    };
  }, []);

  const download = async () => {
    const eng = engineRef.current;
    if (!eng || busy) return;
    setBusy(true);
    try {
      const blob = await eng.exportPNG(trim);
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${fileName}-cut.png`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
    } finally {
      setBusy(false);
    }
  };

  const has = snap.hasImage;
  const eng = () => engineRef.current;

  return (
    <div className="flex h-dvh flex-col bg-bg font-sans text-slate-200 select-none">
      {/* Header */}
      <header className="flex h-11 shrink-0 items-center justify-between gap-3 border-b border-line bg-panel px-3 sm:px-4">
        <div className="flex min-w-0 items-center gap-2">
          <I.Logo />
          <span className="text-[15px] font-semibold tracking-tight text-white">
            ClearCut<span className="ml-1 font-normal text-slate-500">Local</span>
          </span>
        </div>
        <div className="flex items-center gap-2 sm:gap-3">
          <AiChip status={ai.sam} t={t} />
          <span className="hidden sm:inline-flex items-center gap-1.5 rounded-full border border-line px-2.5 py-0.5 text-[11px] whitespace-nowrap text-slate-400">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 shadow-[0_0_6px] shadow-emerald-400/70" />
            100% Local • Zero Upload
          </span>
          <div className="flex rounded-md border border-line p-0.5 text-[11px] font-medium" role="group" aria-label="Language">
            {(['en', 'ja'] as const).map((l) => (
              <button
                key={l}
                type="button"
                onClick={() => setLang(l)}
                aria-pressed={lang === l}
                className={`rounded px-2 py-0.5 transition-colors ${
                  lang === l ? 'bg-accent/15 text-accent' : 'text-slate-500 hover:text-slate-300'
                }`}
              >
                {l.toUpperCase()}
              </button>
            ))}
          </div>
        </div>
      </header>

      {/* Canvas */}
      <main ref={hostRef} className="relative min-h-0 flex-1 overflow-hidden">
        <canvas ref={canvasRef} className="absolute inset-0 block h-full w-full touch-none" />

        {!has && (
          <div className="absolute inset-0 flex items-center justify-center p-6">
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="group flex w-full max-w-md flex-col items-center gap-3 rounded-2xl border border-dashed border-line bg-panel/50 px-8 py-12 text-center transition-colors hover:border-accent/60 hover:bg-panel focus-visible:border-accent focus-visible:outline-none"
            >
              <span className="flex h-12 w-12 items-center justify-center rounded-xl bg-accent/10 text-accent">
                <I.ImageIcon width={24} height={24} />
              </span>
              <span className="text-base font-medium text-white">{t.dropTitle}</span>
              <span className="text-sm text-slate-400">{t.dropSub}</span>
              <span className="mt-2 text-xs text-slate-500">{t.formats}</span>
            </button>
          </div>
        )}

        {has && (
          <>
            <div className="pointer-events-none absolute bottom-2 left-2 hidden rounded-md bg-bg/80 px-2 py-1 text-[11px] text-slate-400 backdrop-blur sm:block">
              {t.hint}
            </div>
            <div className="pointer-events-none absolute right-2 bottom-2 rounded-md bg-bg/80 px-2 py-1 font-mono text-[11px] text-slate-500 backdrop-blur">
              {snap.width} × {snap.height}
            </div>
          </>
        )}

        {dragOver && (
          <div className="pointer-events-none absolute inset-2 flex items-center justify-center rounded-2xl border-2 border-dashed border-accent bg-accent/10 text-lg font-medium text-accent">
            {t.dropOverlay}
          </div>
        )}

        {snap.busy && (
          <div className="pointer-events-none absolute top-3 left-1/2 flex -translate-x-1/2 items-center gap-2 rounded-full border border-line bg-panel/95 px-3 py-1.5 text-xs text-slate-200 shadow-lg">
            <Spinner />
            {busyLabel(ai, t)}
          </div>
        )}

        {notice && !snap.busy && (
          <div className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 rounded-lg border border-amber-400/40 bg-panel px-3 py-2 text-xs text-amber-200 shadow-lg">
            {t[notice]}
          </div>
        )}

        {error && (
          <div
            role="alert"
            className="absolute top-3 left-1/2 -translate-x-1/2 rounded-lg border border-danger/40 bg-panel px-3 py-2 text-sm text-red-300 shadow-lg"
          >
            {t[error]}
          </div>
        )}
      </main>

      {/* Toolbar */}
      <footer className="shrink-0 border-t border-line bg-panel pb-[env(safe-area-inset-bottom)]">
        <div className="cc-scroll flex items-center gap-2 overflow-x-auto px-2 py-2 sm:gap-3 sm:px-3">
          <ToolButton onClick={() => fileRef.current?.click()} title={t.openTip} label={t.open}>
            <I.ImageIcon />
          </ToolButton>

          <Divider />

          <div className="flex shrink-0 rounded-lg border border-line bg-bg p-0.5" role="radiogroup">
            <ModeButton active={mode === 'keep'} color="accent" onClick={() => setMode('keep')} title={t.keepTip}>
              <I.Lasso />
              {t.keep}
            </ModeButton>
            <ModeButton active={mode === 'erase'} color="danger" onClick={() => setMode('erase')} title={t.eraseTip}>
              <I.Eraser />
              {t.erase}
            </ModeButton>
          </div>


          <Divider />

          <div className="flex shrink-0 items-center gap-1">
            <IconButton onClick={() => eng()?.undo()} disabled={!snap.canUndo} title={t.undo}>
              <I.Undo />
            </IconButton>
            <IconButton onClick={() => eng()?.redo()} disabled={!snap.canRedo} title={t.redo}>
              <I.Redo />
            </IconButton>
            <IconButton onClick={() => eng()?.reset()} disabled={!snap.canReset} title={t.reset}>
              <I.Reset />
            </IconButton>
          </div>

          <Divider />

          <div className="flex shrink-0 items-center gap-1">
            <button
              type="button"
              onClick={() => eng()?.setZoom(1)}
              disabled={!has}
              title={t.zoomTip}
              className="w-14 rounded-md px-1 py-1.5 text-center font-mono text-[11px] text-slate-300 tabular-nums hover:bg-white/5 disabled:opacity-40"
            >
              {has ? `${Math.round(snap.zoom * 100)}%` : '—'}
            </button>
            <ToolButton onClick={() => eng()?.fit()} disabled={!has} title={t.fitTip} label={t.fit}>
              <I.Fit />
            </ToolButton>
          </div>

          <div className="min-w-2 flex-1" />

          <label className="flex shrink-0 cursor-pointer items-center gap-1.5 text-xs text-slate-400" title={t.trimTip}>
            <input
              type="checkbox"
              checked={trim}
              onChange={(e) => setTrim(e.target.checked)}
              className="h-3.5 w-3.5 cursor-pointer accent-[#00C2FF]"
            />
            {t.trim}
          </label>

          <button
            type="button"
            onClick={download}
            disabled={!has || busy}
            title={t.downloadTip}
            className="flex shrink-0 items-center gap-1.5 rounded-lg bg-accent px-3 py-1.5 text-sm font-semibold text-[#00131c] transition-[filter,opacity] hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <I.Download />
            {t.download}
          </button>
        </div>
      </footer>

      <input
        ref={fileRef}
        type="file"
        accept={ACCEPT.join(',')}
        className="hidden"
        onChange={(e) => {
          void loadFile(e.target.files?.[0]);
          e.target.value = '';
        }}
      />
    </div>
  );
}

function Spinner() {
  return <span className="h-3 w-3 animate-spin rounded-full border-2 border-accent/30 border-t-accent" />;
}

function busyLabel(ai: AiStatus, t: Dict) {
  if (ai.phase === 'fill') {
    return ai.inpaint.state === 'loading' ? `${t.fillLoading} ${Math.round(ai.inpaint.progress * 100)}%` : t.filling;
  }
  if (ai.sam.state === 'loading') return `${t.aiLoading} ${Math.round(ai.sam.progress * 100)}%`;
  return t.detecting;
}

function AiChip({ status, t }: { status: ModelStatus; t: Dict }) {
  const { state, progress } = status;
  const label =
    state === 'ready'
      ? t.aiReady
      : state === 'error'
        ? t.aiError
        : `${t.aiLoading}${state === 'loading' && progress > 0 ? ` ${Math.round(progress * 100)}%` : ''}`;
  const dot = state === 'ready' ? 'bg-accent' : state === 'error' ? 'bg-amber-400' : 'bg-slate-500 animate-pulse';
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-full border border-line px-2.5 py-0.5 text-[11px] whitespace-nowrap text-slate-400"
      title={t.aiTip}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${dot}`} />
      {label}
    </span>
  );
}

function Divider() {
  return <div className="h-6 w-px shrink-0 bg-line" />;
}

function IconButton(props: { onClick: () => void; disabled?: boolean; title: string; children: ReactNode }) {
  return (
    <button
      type="button"
      onClick={props.onClick}
      disabled={props.disabled}
      title={props.title}
      aria-label={props.title}
      className="flex h-8 w-8 items-center justify-center rounded-md text-slate-300 transition-colors hover:bg-white/5 hover:text-white disabled:pointer-events-none disabled:opacity-30"
    >
      {props.children}
    </button>
  );
}

function ToolButton(props: { onClick: () => void; disabled?: boolean; title: string; label: string; children: ReactNode }) {
  return (
    <button
      type="button"
      onClick={props.onClick}
      disabled={props.disabled}
      title={props.title}
      className="flex h-8 shrink-0 items-center gap-1.5 rounded-md px-2 text-xs text-slate-300 transition-colors hover:bg-white/5 hover:text-white disabled:pointer-events-none disabled:opacity-30"
    >
      {props.children}
      <span className="hidden sm:inline">{props.label}</span>
    </button>
  );
}

function ModeButton(props: {
  active: boolean;
  color: 'accent' | 'danger';
  onClick: () => void;
  title: string;
  children: ReactNode;
}) {
  const on =
    props.color === 'accent'
      ? 'bg-accent/15 text-accent ring-1 ring-accent/50'
      : 'bg-danger/15 text-red-400 ring-1 ring-danger/50';
  return (
    <button
      type="button"
      role="radio"
      aria-checked={props.active}
      onClick={props.onClick}
      title={props.title}
      className={`flex h-7 items-center gap-1.5 rounded-md px-2.5 text-xs font-medium transition-colors ${
        props.active ? on : 'text-slate-400 hover:text-slate-200'
      }`}
    >
      {props.children}
    </button>
  );
}
