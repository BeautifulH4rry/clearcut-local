/**
 * ClearCut engine: Canvas 2D + Pointer Events.
 *
 * - `work` holds the edited image at the ORIGINAL resolution (100%).
 * - The visible canvas only displays it through a view transform:
 *     screen(css px) = image(px) * scale + (tx, ty)
 *   Points are stored in image space, so zoom / pan / resize never shift them.
 * - A finished lasso is handed to `detect` (local AI), which returns the mask of the
 *   enclosed object. Keep = make everything outside that mask transparent.
 *   Erase = remove the object and fill the hole with generated background (`fill`).
 * - History is a list of operations (with their masks) replayed from the original.
 */
import type { CutMask, Patch } from './ai/segmenter';

export type Mode = 'keep' | 'erase';
export interface Pt {
  x: number;
  y: number;
}

type Op = { kind: 'cut'; mode: Mode; mask: CutMask; patch: Patch | null } | { kind: 'reset' };

export interface EngineSnapshot {
  hasImage: boolean;
  width: number;
  height: number;
  zoom: number;
  canUndo: boolean;
  canRedo: boolean;
  canReset: boolean;
  busy: boolean;
}

export const EMPTY_SNAPSHOT: EngineSnapshot = {
  hasImage: false,
  width: 0,
  height: 0,
  zoom: 1,
  canUndo: false,
  canRedo: false,
  canReset: false,
  busy: false,
};

const MIN_ZOOM = 0.01;
const MAX_ZOOM = 64;
const FIT_PADDING = 24;

const STROKE: Record<Mode, string> = { keep: '#00C2FF', erase: '#EF4444' };
const FILL: Record<Mode, string> = { keep: 'rgba(0,194,255,0.16)', erase: 'rgba(239,68,68,0.18)' };

type Gesture =
  | { type: 'draw'; id: number }
  | { type: 'pan'; id: number; lx: number; ly: number }
  | { type: 'pinch'; d0: number; mx0: number; my0: number; s0: number; tx0: number; ty0: number }
  | null;

const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

function create2d(w: number, h: number): CanvasRenderingContext2D {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D is not available');
  return ctx;
}

export interface EngineOptions {
  onChange: (s: EngineSnapshot) => void;
  detect: (original: HTMLCanvasElement, pts: Pt[]) => Promise<CutMask>;
  /** Generate background for an erased object; null → erase to transparent. */
  fill: (image: HTMLCanvasElement, mask: CutMask) => Promise<Patch | null>;
  onCut?: (m: CutMask) => void;
}

export class Engine {
  mode: Mode = 'keep';

  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly host: HTMLElement;
  private readonly opts: EngineOptions;

  private original: HTMLCanvasElement | null = null;
  private workCtx: CanvasRenderingContext2D | null = null;
  private maskCtx: CanvasRenderingContext2D | null = null;
  private imgW = 0;
  private imgH = 0;

  private ops: Op[] = [];
  private idx = 0;

  private scale = 1;
  private tx = 0;
  private ty = 0;
  private fitted = true;
  private cssW = 0;
  private cssH = 0;
  private kx = 1; // backing pixels per css px (x)
  private ky = 1; // backing pixels per css px (y)
  private rect: DOMRect;

  private path: Pt[] | null = null;
  private pathMode: Mode = 'keep';
  /** Lasso waiting for the AI result. */
  private pending: { pts: Pt[]; mode: Mode } | null = null;
  private loadSeq = 0;
  private lastSX = 0;
  private lastSY = 0;
  private pointers = new Map<number, { x: number; y: number }>();
  private gesture: Gesture = null;
  private space = false;

  private raf = 0;
  private pattern: CanvasPattern | null;
  private cleanup: Array<() => void> = [];

  constructor(canvas: HTMLCanvasElement, host: HTMLElement, opts: EngineOptions) {
    this.canvas = canvas;
    this.host = host;
    this.opts = opts;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D is not available');
    this.ctx = ctx;
    this.pattern = this.makeChecker();
    this.rect = canvas.getBoundingClientRect();

    const ro = new ResizeObserver(() => this.resize());
    ro.observe(host);
    this.cleanup.push(() => ro.disconnect());
    this.listen(window, 'resize', () => this.resize());
    this.listen(canvas, 'pointerdown', this.onDown);
    this.listen(canvas, 'pointermove', this.onMove);
    this.listen(canvas, 'pointerup', this.onUp);
    this.listen(canvas, 'pointercancel', this.onUp);
    this.listen(canvas, 'wheel', this.onWheel, { passive: false });
    this.listen(canvas, 'contextmenu', (e) => e.preventDefault());
    this.resize();
  }

  dispose() {
    cancelAnimationFrame(this.raf);
    this.cleanup.forEach((f) => f());
    this.cleanup = [];
  }

  // ───────────────────────── public API ─────────────────────────

  load(img: CanvasImageSource, w: number, h: number) {
    const o = create2d(w, h);
    o.drawImage(img, 0, 0, w, h);
    this.original = o.canvas;
    this.workCtx = create2d(w, h);
    this.maskCtx = create2d(w, h);
    this.imgW = w;
    this.imgH = h;
    this.ops = [];
    this.idx = 0;
    this.path = null;
    this.pending = null;
    this.loadSeq++;
    this.gesture = null;
    this.restoreOriginal();
    this.fit();
    this.updateCursor();
  }

  undo() {
    if (this.path) return this.cancelPath();
    if (this.pending || this.idx === 0) return;
    this.idx--;
    this.rebuild();
    this.changed();
  }

  redo() {
    if (this.path || this.pending || this.idx >= this.ops.length) return;
    this.applyOp(this.ops[this.idx++]);
    this.changed();
  }

  reset() {
    if (this.pending || !this.canReset()) return;
    this.push({ kind: 'reset' });
  }

  cancelPath() {
    if (!this.path) return;
    this.path = null;
    if (this.gesture?.type === 'draw') this.gesture = null;
    this.requestRender();
  }

  fit() {
    if (!this.workCtx) return;
    const aw = Math.max(1, this.cssW - FIT_PADDING * 2);
    const ah = Math.max(1, this.cssH - FIT_PADDING * 2);
    const s = clamp(Math.min(aw / this.imgW, ah / this.imgH), MIN_ZOOM, MAX_ZOOM);
    this.scale = s;
    this.tx = (this.cssW - this.imgW * s) / 2;
    this.ty = (this.cssH - this.imgH * s) / 2;
    this.fitted = true;
    this.emit();
    this.requestRender();
  }

  /** Set zoom around the viewport centre (1 = 100%). */
  setZoom(z: number) {
    this.zoomAt(this.cssW / 2, this.cssH / 2, z);
  }

  setSpace(down: boolean) {
    this.space = down;
    this.updateCursor();
  }

  async exportPNG(trim: boolean): Promise<Blob | null> {
    const ctx = this.workCtx;
    if (!ctx) return null;
    let src = ctx.canvas;
    if (trim) {
      const b = this.alphaBounds();
      if (b && (b.w !== this.imgW || b.h !== this.imgH)) {
        const out = create2d(b.w, b.h);
        out.drawImage(ctx.canvas, b.x, b.y, b.w, b.h, 0, 0, b.w, b.h);
        src = out.canvas;
      }
    }
    return new Promise((resolve) => src.toBlob(resolve, 'image/png'));
  }

  // ───────────────────────── history / processing ─────────────────────────

  private canReset() {
    return this.idx > 0 && this.ops[this.idx - 1].kind !== 'reset';
  }

  private push(op: Op) {
    this.ops.length = this.idx;
    this.ops.push(op);
    this.idx++;
    this.applyOp(op);
    this.changed();
  }

  private rebuild() {
    let start = 0;
    for (let i = this.idx - 1; i >= 0; i--) {
      if (this.ops[i].kind === 'reset') {
        start = i + 1;
        break;
      }
    }
    this.restoreOriginal();
    for (let i = start; i < this.idx; i++) this.applyOp(this.ops[i]);
  }

  private restoreOriginal() {
    const w = this.workCtx;
    if (!w || !this.original) return;
    w.save();
    w.setTransform(1, 0, 0, 1, 0, 0);
    w.globalCompositeOperation = 'copy';
    w.drawImage(this.original, 0, 0);
    w.restore();
  }

  private applyOp(op: Op) {
    if (op.kind === 'reset') return this.restoreOriginal();
    const m = this.maskCtx;
    const w = this.workCtx;
    if (!m || !w) return;
    if (op.mode === 'erase' && op.patch) {
      w.drawImage(op.patch.canvas, op.patch.x, op.patch.y);
      return;
    }
    // Full-size mask: transparent everywhere except the detected object.
    m.setTransform(1, 0, 0, 1, 0, 0);
    m.clearRect(0, 0, m.canvas.width, m.canvas.height);
    m.drawImage(op.mask.canvas, op.mask.x, op.mask.y);

    w.save();
    w.setTransform(1, 0, 0, 1, 0, 0);
    w.globalCompositeOperation = op.mode === 'keep' ? 'destination-in' : 'destination-out';
    w.drawImage(m.canvas, 0, 0);
    w.restore();
  }

  private alphaBounds(): { x: number; y: number; w: number; h: number } | null {
    const ctx = this.workCtx!;
    const W = this.imgW;
    const H = this.imgH;
    const d = ctx.getImageData(0, 0, W, H).data;
    let top = -1;
    let bottom = -1;
    let left = W;
    let right = -1;
    for (let y = 0; y < H; y++) {
      const row = y * W * 4;
      let rowHas = false;
      for (let x = 0; x < W; x++) {
        if (d[row + x * 4 + 3] !== 0) {
          rowHas = true;
          if (x < left) left = x;
          break;
        }
      }
      if (!rowHas) continue;
      for (let x = W - 1; x > right; x--) {
        if (d[row + x * 4 + 3] !== 0) {
          right = x;
          break;
        }
      }
      if (top < 0) top = y;
      bottom = y;
    }
    if (top < 0) return null;
    return { x: left, y: top, w: right - left + 1, h: bottom - top + 1 };
  }

  // ───────────────────────── view ─────────────────────────

  private resize() {
    const r = this.host.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const prevW = this.cssW;
    const prevH = this.cssH;
    this.cssW = r.width;
    this.cssH = r.height;
    const bw = Math.max(1, Math.round(r.width * dpr));
    const bh = Math.max(1, Math.round(r.height * dpr));
    if (this.canvas.width !== bw) this.canvas.width = bw;
    if (this.canvas.height !== bh) this.canvas.height = bh;
    this.kx = r.width > 0 ? bw / r.width : dpr;
    this.ky = r.height > 0 ? bh / r.height : dpr;
    this.rect = this.canvas.getBoundingClientRect();
    if (this.workCtx) {
      if (this.fitted) this.fit();
      else {
        this.tx += (this.cssW - prevW) / 2;
        this.ty += (this.cssH - prevH) / 2;
      }
    }
    this.render();
  }

  private zoomAt(cx: number, cy: number, z: number) {
    if (!this.workCtx) return;
    const ns = clamp(z, MIN_ZOOM, MAX_ZOOM);
    const ix = (cx - this.tx) / this.scale;
    const iy = (cy - this.ty) / this.scale;
    this.scale = ns;
    this.tx = cx - ix * ns;
    this.ty = cy - iy * ns;
    this.fitted = false;
    this.emit();
    this.requestRender();
  }

  /** Viewport css px → image px (exact inverse of the render transform). */
  private toImage(sx: number, sy: number): Pt {
    return { x: (sx - this.tx) / this.scale, y: (sy - this.ty) / this.scale };
  }

  private local(e: { clientX: number; clientY: number }) {
    return { x: e.clientX - this.rect.left, y: e.clientY - this.rect.top };
  }

  // ───────────────────────── input ─────────────────────────

  private onDown = (e: PointerEvent) => {
    if (!this.workCtx) return;
    this.rect = this.canvas.getBoundingClientRect();
    const p = this.local(e);
    this.pointers.set(e.pointerId, p);
    try {
      this.canvas.setPointerCapture(e.pointerId);
    } catch {
      /* ignore */
    }

    // Two fingers: pinch zoom / pan (cancels an in-progress lasso).
    if (e.pointerType === 'touch' && this.pointers.size === 2) {
      this.path = null;
      const [a, b] = [...this.pointers.values()];
      this.gesture = {
        type: 'pinch',
        d0: Math.max(1, Math.hypot(a.x - b.x, a.y - b.y)),
        mx0: (a.x + b.x) / 2,
        my0: (a.y + b.y) / 2,
        s0: this.scale,
        tx0: this.tx,
        ty0: this.ty,
      };
      this.updateCursor();
      this.requestRender();
      return;
    }
    if (this.gesture) return;

    if (e.button === 1 || e.button === 2 || (e.button === 0 && this.space)) {
      e.preventDefault();
      this.gesture = { type: 'pan', id: e.pointerId, lx: p.x, ly: p.y };
    } else if (e.button === 0 && !this.pending) {
      this.gesture = { type: 'draw', id: e.pointerId };
      this.pathMode = this.mode;
      this.path = [this.toImage(p.x, p.y)];
      this.lastSX = p.x;
      this.lastSY = p.y;
    }
    this.updateCursor();
    this.requestRender();
  };

  private onMove = (e: PointerEvent) => {
    if (!this.pointers.has(e.pointerId)) return;
    const p = this.local(e);
    this.pointers.set(e.pointerId, p);
    const g = this.gesture;
    if (!g) return;

    if (g.type === 'pinch') {
      if (this.pointers.size < 2) return;
      const [a, b] = [...this.pointers.values()];
      const d = Math.max(1, Math.hypot(a.x - b.x, a.y - b.y));
      const mx = (a.x + b.x) / 2;
      const my = (a.y + b.y) / 2;
      const ns = clamp((g.s0 * d) / g.d0, MIN_ZOOM, MAX_ZOOM);
      const ix = (g.mx0 - g.tx0) / g.s0;
      const iy = (g.my0 - g.ty0) / g.s0;
      this.scale = ns;
      this.tx = mx - ix * ns;
      this.ty = my - iy * ns;
      this.fitted = false;
      this.emit();
      this.requestRender();
    } else if (g.type === 'pan' && g.id === e.pointerId) {
      this.tx += p.x - g.lx;
      this.ty += p.y - g.ly;
      g.lx = p.x;
      g.ly = p.y;
      this.fitted = false;
      this.requestRender();
    } else if (g.type === 'draw' && g.id === e.pointerId && this.path) {
      const evs = typeof e.getCoalescedEvents === 'function' ? e.getCoalescedEvents() : [];
      for (const ev of evs.length ? evs : [e]) {
        const q = this.local(ev);
        if (Math.hypot(q.x - this.lastSX, q.y - this.lastSY) < 0.75) continue;
        this.lastSX = q.x;
        this.lastSY = q.y;
        this.path.push(this.toImage(q.x, q.y));
      }
      this.requestRender();
    }
  };

  private onUp = (e: PointerEvent) => {
    this.pointers.delete(e.pointerId);
    const g = this.gesture;
    if (!g) return;
    if (g.type === 'draw' && g.id === e.pointerId) {
      if (e.type === 'pointerup') void this.commitPath();
      this.path = null;
      this.gesture = null;
    } else if (g.type === 'pan' && g.id === e.pointerId) {
      this.gesture = null;
    } else if (g.type === 'pinch' && this.pointers.size < 2) {
      this.gesture = null;
    }
    this.updateCursor();
    this.requestRender();
  };

  private onWheel = (e: WheelEvent) => {
    e.preventDefault();
    if (!this.workCtx || this.gesture?.type === 'pinch') return;
    this.rect = this.canvas.getBoundingClientRect();
    const p = this.local(e);
    const dy = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaMode === 2 ? e.deltaY * 400 : e.deltaY;
    const k = e.ctrlKey ? 0.01 : 0.0015; // ctrl+wheel = trackpad pinch
    this.zoomAt(p.x, p.y, this.scale * Math.exp(-clamp(dy, -400, 400) * k));
  };

  private async commitPath() {
    const pts = this.path;
    if (!pts || pts.length < 3 || !this.original) return;
    // Ignore accidental clicks / tiny scribbles (area in screen px^2).
    let a = 0;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) a += pts[j].x * pts[i].y - pts[i].x * pts[j].y;
    if ((Math.abs(a) / 2) * this.scale * this.scale < 16) return;
    const mode = this.pathMode;
    const seq = this.loadSeq;
    this.pending = { pts, mode };
    this.changed();
    try {
      const mask = await this.opts.detect(this.original, pts);
      if (seq !== this.loadSeq) return; // a new image was loaded meanwhile
      const patch = mode === 'erase' && this.workCtx ? await this.opts.fill(this.workCtx.canvas, mask) : null;
      if (seq !== this.loadSeq) return;
      this.pending = null;
      this.push({ kind: 'cut', mode, mask, patch });
      this.opts.onCut?.(mask);
    } catch (e) {
      console.error(e);
      if (seq === this.loadSeq) this.pending = null;
      this.changed();
    }
  }

  private updateCursor() {
    const g = this.gesture;
    this.canvas.style.cursor = !this.workCtx
      ? 'default'
      : g && g.type !== 'draw'
        ? 'grabbing'
        : this.space && !g
          ? 'grab'
          : 'crosshair';
  }

  // ───────────────────────── rendering ─────────────────────────

  private changed() {
    this.emit();
    this.requestRender();
  }

  private emit() {
    this.opts.onChange({
      hasImage: !!this.workCtx,
      width: this.imgW,
      height: this.imgH,
      zoom: this.scale,
      canUndo: !this.pending && this.idx > 0,
      canRedo: !this.pending && this.idx < this.ops.length,
      canReset: !this.pending && this.canReset(),
      busy: !!this.pending,
    });
  }

  private requestRender() {
    if (this.raf) return;
    this.raf = requestAnimationFrame(() => {
      this.raf = 0;
      this.render();
      if (this.path || this.pending) this.requestRender(); // marching-ants animation
    });
  }

  private makeChecker(): CanvasPattern | null {
    const c = create2d(16, 16);
    c.fillStyle = '#121824';
    c.fillRect(0, 0, 16, 16);
    c.fillStyle = '#1C2433';
    c.fillRect(0, 0, 8, 8);
    c.fillRect(8, 8, 8, 8);
    return this.ctx.createPattern(c.canvas, 'repeat');
  }

  private render() {
    const c = this.ctx;
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.clearRect(0, 0, this.canvas.width, this.canvas.height);
    const work = this.workCtx?.canvas;
    if (!work) return;

    const { kx, ky, scale: s, tx, ty } = this;
    const w = this.imgW * s;
    const h = this.imgH * s;

    c.setTransform(kx, 0, 0, ky, 0, 0);
    c.fillStyle = this.pattern ?? '#121824';
    c.fillRect(tx, ty, w, h);

    c.setTransform(kx * s, 0, 0, ky * s, kx * tx, ky * ty);
    c.imageSmoothingEnabled = s < 2;
    c.imageSmoothingQuality = 'high';
    c.drawImage(work, 0, 0);

    c.setTransform(kx, 0, 0, ky, 0, 0);
    c.strokeStyle = 'rgba(255,255,255,0.08)';
    c.lineWidth = 1;
    c.strokeRect(tx - 0.5, ty - 0.5, w + 1, h + 1);

    if (this.pending) this.drawLasso(this.pending.pts, this.pending.mode, true);
    if (this.path && this.path.length) this.drawLasso(this.path, this.pathMode, false);
  }

  private drawLasso(pts: Pt[], mode: Mode, waiting: boolean) {
    const c = this.ctx;
    const { kx, ky, scale: s, tx, ty } = this;
    c.setTransform(kx, 0, 0, ky, 0, 0);
    const col = STROKE[mode];
    const X = (p: Pt) => p.x * s + tx;
    const Y = (p: Pt) => p.y * s + ty;
    const first = pts[0];
    const last = pts[pts.length - 1];

    c.lineJoin = 'round';
    c.lineCap = 'round';
    c.beginPath();
    c.moveTo(X(first), Y(first));
    for (let i = 1; i < pts.length; i++) c.lineTo(X(pts[i]), Y(pts[i]));
    if (pts.length > 2) {
      if (waiting) c.globalAlpha = 0.55 + 0.45 * Math.sin(performance.now() / 160);
      c.fillStyle = FILL[mode];
      c.fill('nonzero');
      c.globalAlpha = 1;
    }
    c.setLineDash([]);
    c.strokeStyle = 'rgba(0,0,0,0.55)';
    c.lineWidth = 3.5;
    c.stroke();
    c.setLineDash([7, 5]);
    c.lineDashOffset = -((performance.now() / 40) % 12);
    c.strokeStyle = col;
    c.lineWidth = 1.75;
    c.stroke();

    // Guide line: current point back to the start point (auto-close preview).
    if (pts.length > 1 && !waiting) {
      c.beginPath();
      c.moveTo(X(last), Y(last));
      c.lineTo(X(first), Y(first));
      c.setLineDash([3, 5]);
      c.lineDashOffset = 0;
      c.globalAlpha = 0.85;
      c.lineWidth = 1.25;
      c.stroke();
      c.globalAlpha = 1;
    }
    c.setLineDash([]);
    c.beginPath();
    c.arc(X(first), Y(first), 4, 0, Math.PI * 2);
    c.fillStyle = col;
    c.fill();
    c.strokeStyle = 'rgba(0,0,0,0.7)';
    c.lineWidth = 1.5;
    c.stroke();
  }

  private listen<K extends keyof HTMLElementEventMap>(
    el: HTMLElement | Window,
    type: K,
    fn: (e: HTMLElementEventMap[K]) => void,
    opts?: AddEventListenerOptions,
  ) {
    el.addEventListener(type, fn as EventListener, opts);
    this.cleanup.push(() => el.removeEventListener(type, fn as EventListener, opts));
  }
}
