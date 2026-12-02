import type { ModelId, WorkerIn, WorkerOut } from './protocol';

export type ModelState = 'idle' | 'loading' | 'ready' | 'error';
export interface ModelStatus {
  state: ModelState;
  progress: number; // 0..1 while loading
}
export type Phase = 'detect' | 'fill' | null;
export interface AiStatus {
  sam: ModelStatus;
  inpaint: ModelStatus;
  phase: Phase;
}

export interface Pt {
  x: number;
  y: number;
}

/** A cut mask at original resolution, covering only the crop rect (x, y, canvas size). */
export interface CutMask {
  canvas: HTMLCanvasElement;
  x: number;
  y: number;
  ai: boolean; // false = AI found nothing / unavailable, lasso outline was used
}

/** An opaque-where-filled RGBA patch to draw over the image (inpainting result). */
export interface Patch {
  canvas: HTMLCanvasElement;
  x: number;
  y: number;
}

const SAM_SIZE = 1024;
const GUIDE_MAX = 2048;

type Resolver = { resolve: (v: never) => void; reject: (e: Error) => void };

function canvas2d(w: number, h: number) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return [c, c.getContext('2d', { willReadFrequently: true })!] as const;
}

export class Segmenter {
  private worker: Worker | null = null;
  private status: AiStatus = { sam: { state: 'idle', progress: 0 }, inpaint: { state: 'idle', progress: 0 }, phase: null };
  private loads: Partial<Record<ModelId, { p: Promise<void>; resolve: () => void; reject: (e: Error) => void }>> = {};
  private pending = new Map<number, Resolver>();
  private seq = 0;
  private listeners = new Set<(s: AiStatus) => void>();

  subscribe(fn: (s: AiStatus) => void) {
    this.listeners.add(fn);
    fn(this.status);
    return () => void this.listeners.delete(fn);
  }

  private patch(p: Partial<AiStatus>) {
    this.status = { ...this.status, ...p };
    this.listeners.forEach((f) => f(this.status));
  }

  private getWorker(): Worker {
    if (this.worker) return this.worker;
    const w = new Worker(new URL('./ai.worker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (ev: MessageEvent<WorkerOut>) => this.onMessage(ev.data);
    w.onerror = (ev) => {
      const err = new Error(ev.message || 'AI worker failed');
      for (const m of ['sam', 'inpaint'] as const) {
        if (this.status[m].state === 'loading') {
          this.patch({ [m]: { state: 'error', progress: 0 } });
          this.loads[m]?.reject(err);
          delete this.loads[m];
        }
      }
      this.pending.forEach((p) => p.reject(err));
      this.pending.clear();
    };
    this.worker = w;
    return w;
  }

  private onMessage(m: WorkerOut) {
    if (m.type === 'progress') {
      this.patch({ [m.model]: { state: 'loading', progress: m.total ? m.loaded / m.total : 0 } });
    } else if (m.type === 'ready') {
      this.patch({ [m.model]: { state: 'ready', progress: 1 } });
      this.loads[m.model]?.resolve();
    } else if (m.type === 'error') {
      if (m.id !== undefined) {
        this.pending.get(m.id)?.reject(new Error(m.message));
        this.pending.delete(m.id);
      } else if (m.model) {
        this.patch({ [m.model]: { state: 'error', progress: 0 } });
        this.loads[m.model]?.reject(new Error(m.message));
        delete this.loads[m.model]; // allow a retry later
      }
    } else {
      if (m.type === 'segmented') console.debug(`[ClearCut] detect ${m.ms}ms: ${m.alpha ? 'object found' : 'no object'}`);
      else console.debug(`[ClearCut] fill ${m.ms}ms`);
      const p = this.pending.get(m.id);
      this.pending.delete(m.id);
      p?.resolve((m.type === 'segmented' ? m.alpha : m.rgba) as never);
    }
  }

  /** Start downloading / initialising a model (idempotent). */
  load(model: ModelId = 'sam'): Promise<void> {
    const existing = this.loads[model];
    if (existing) return existing.p;
    let resolve!: () => void, reject!: (e: Error) => void;
    const p = new Promise<void>((res, rej) => ((resolve = res), (reject = rej)));
    p.catch(() => {});
    this.loads[model] = { p, resolve, reject };
    this.patch({ [model]: { state: 'loading', progress: 0 } });
    try {
      this.getWorker().postMessage({ type: 'load', model } satisfies WorkerIn);
    } catch (e) {
      this.patch({ [model]: { state: 'error', progress: 0 } });
      reject(e as Error);
      delete this.loads[model];
    }
    return p;
  }

  private call<T>(msg: WorkerIn & { id: number }, transfer: Transferable[]): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      this.pending.set(msg.id, { resolve: resolve as (v: never) => void, reject });
      this.getWorker().postMessage(msg, transfer);
    });
  }

  // ───────────────────────── detection ─────────────────────────

  /** Detect the object enclosed by `pts` (image coords) and return its mask, clipped to the lasso. */
  async detect(source: HTMLCanvasElement, pts: Pt[]): Promise<CutMask> {
    const W = source.width;
    const H = source.height;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const p of pts) {
      minX = Math.min(minX, p.x);
      minY = Math.min(minY, p.y);
      maxX = Math.max(maxX, p.x);
      maxY = Math.max(maxY, p.y);
    }
    const margin = Math.max(16, 0.12 * Math.max(maxX - minX, maxY - minY));
    const x0 = Math.max(0, Math.floor(minX - margin));
    const y0 = Math.max(0, Math.floor(minY - margin));
    const x1 = Math.min(W, Math.ceil(maxX + margin));
    const y1 = Math.min(H, Math.ceil(maxY + margin));
    const cw = Math.max(1, x1 - x0);
    const ch = Math.max(1, y1 - y0);
    if (x1 <= x0 || y1 <= y0) return this.outlineMask(pts, x0, y0, cw, ch);

    this.patch({ phase: 'detect' });
    try {
      await this.load('sam');
      // Encoder input: crop squashed to 1024×1024 (SAM 2 convention).
      const [, sctx] = canvas2d(SAM_SIZE, SAM_SIZE);
      sctx.imageSmoothingQuality = 'high';
      sctx.drawImage(source, x0, y0, cw, ch, 0, 0, SAM_SIZE, SAM_SIZE);
      const small = sctx.getImageData(0, 0, SAM_SIZE, SAM_SIZE).data;
      // Guide: crop at ≤ 2048 px for edge refinement.
      const g = Math.min(1, GUIDE_MAX / Math.max(cw, ch));
      const gw = Math.max(1, Math.round(cw * g));
      const gh = Math.max(1, Math.round(ch * g));
      const [, gctx] = canvas2d(gw, gh);
      gctx.imageSmoothingQuality = 'high';
      gctx.drawImage(source, x0, y0, cw, ch, 0, 0, gw, gh);
      const guide = gctx.getImageData(0, 0, gw, gh).data;
      const poly = new Float32Array(pts.length * 2);
      pts.forEach((p, i) => {
        poly[i * 2] = (p.x - x0) * (gw / cw);
        poly[i * 2 + 1] = (p.y - y0) * (gh / ch);
      });
      const alpha = await this.call<Uint8Array | null>(
        { type: 'segment', id: ++this.seq, small: small.buffer as ArrayBuffer, guide: guide.buffer as ArrayBuffer, gw, gh, poly },
        [small.buffer, guide.buffer, poly.buffer],
      );
      if (alpha) return this.buildMask(alpha, gw, gh, pts, x0, y0, cw, ch);
    } catch (e) {
      console.warn('[ClearCut] AI detection failed, using outline:', e);
    } finally {
      this.patch({ phase: null });
    }
    return this.outlineMask(pts, x0, y0, cw, ch);
  }

  private buildMask(alpha: Uint8Array, gw: number, gh: number, pts: Pt[], x0: number, y0: number, cw: number, ch: number): CutMask {
    const [gc, gctx] = canvas2d(gw, gh);
    const img = gctx.createImageData(gw, gh);
    const d = img.data;
    for (let i = 0, j = 0; i < alpha.length; i++, j += 4) {
      d[j] = d[j + 1] = d[j + 2] = 255;
      d[j + 3] = alpha[i];
    }
    gctx.putImageData(img, 0, 0);
    let c = gc;
    let ctx = gctx;
    if (gw !== cw || gh !== ch) {
      [c, ctx] = canvas2d(cw, ch);
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(gc, 0, 0, cw, ch);
    }
    // Never leak outside the user's lasso.
    ctx.globalCompositeOperation = 'destination-in';
    this.fillPolygon(ctx, pts, x0, y0);
    ctx.globalCompositeOperation = 'source-over';
    return { canvas: c, x: x0, y: y0, ai: true };
  }

  private outlineMask(pts: Pt[], x0: number, y0: number, cw: number, ch: number): CutMask {
    const [c, ctx] = canvas2d(cw, ch);
    this.fillPolygon(ctx, pts, x0, y0);
    return { canvas: c, x: x0, y: y0, ai: false };
  }

  private fillPolygon(ctx: CanvasRenderingContext2D, pts: Pt[], x0: number, y0: number) {
    ctx.fillStyle = '#fff';
    ctx.beginPath();
    ctx.moveTo(pts[0].x - x0, pts[0].y - y0);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x - x0, pts[i].y - y0);
    ctx.closePath();
    ctx.fill('nonzero');
  }

  // ───────────────────────── background fill ─────────────────────────

  /**
   * Fill the area under `mask` so it matches the surrounding background (MI-GAN).
   * Returns a patch to draw over `image`, or null if inpainting is unavailable.
   */
  async fill(image: HTMLCanvasElement, mask: CutMask): Promise<Patch | null> {
    const W = image.width;
    const H = image.height;
    const mw = mask.canvas.width;
    const mh = mask.canvas.height;
    const ma = mask.canvas.getContext('2d', { willReadFrequently: true })!.getImageData(0, 0, mw, mh).data;

    // Bounding box of the hole.
    let bx0 = mw, by0 = mh, bx1 = -1, by1 = -1;
    for (let y = 0; y < mh; y++)
      for (let x = 0; x < mw; x++)
        if (ma[(y * mw + x) * 4 + 3] > 24) {
          if (x < bx0) bx0 = x;
          if (x > bx1) bx1 = x;
          if (y < by0) by0 = y;
          if (y > by1) by1 = y;
        }
    if (bx1 < 0) return null;
    const objW = bx1 - bx0 + 1;
    const objH = by1 - by0 + 1;
    // Grow the hole a little so the object's edge, fringe and contact shadow go too.
    const grow = Math.max(3, Math.min(32, Math.round(0.03 * Math.max(objW, objH))));
    const ctxPad = Math.max(48, Math.round(0.6 * Math.max(objW, objH)));
    const cx0 = Math.max(0, mask.x + bx0 - grow - ctxPad);
    const cy0 = Math.max(0, mask.y + by0 - grow - ctxPad);
    const cx1 = Math.min(W, mask.x + bx1 + 1 + grow + ctxPad);
    const cy1 = Math.min(H, mask.y + by1 + 1 + grow + ctxPad);
    const w = cx1 - cx0;
    const h = cy1 - cy0;

    // Hole in context coordinates, then dilate (separable square max filter).
    let hole: Uint8Array = new Uint8Array(w * h);
    for (let y = 0; y < mh; y++) {
      const ty = mask.y + y - cy0;
      if (ty < 0 || ty >= h) continue;
      for (let x = 0; x < mw; x++) {
        const tx = mask.x + x - cx0;
        if (tx >= 0 && tx < w && ma[(y * mw + x) * 4 + 3] > 24) hole[ty * w + tx] = 1;
      }
    }
    hole = dilate(hole, w, h, grow);

    this.patch({ phase: 'fill' });
    try {
      await this.load('inpaint');
      const [, ictx] = canvas2d(w, h);
      ictx.drawImage(image, cx0, cy0, w, h, 0, 0, w, h);
      const rgba = ictx.getImageData(0, 0, w, h).data;
      const holeCopy = hole.slice();
      const out = await this.call<Uint8ClampedArray>(
        { type: 'inpaint', id: ++this.seq, rgba: rgba.buffer as ArrayBuffer, hole: holeCopy.buffer as ArrayBuffer, w, h },
        [rgba.buffer, holeCopy.buffer],
      );
      // Patch = generated pixels inside the (slightly feathered) hole only.
      const soft = feather(hole, w, h, 2);
      for (let i = 0, j = 3; i < soft.length; i++, j += 4) out[j] = soft[i];
      const [pc, pctx] = canvas2d(w, h);
      pctx.putImageData(new ImageData(out as Uint8ClampedArray<ArrayBuffer>, w, h), 0, 0);
      return { canvas: pc, x: cx0, y: cy0 };
    } catch (e) {
      console.warn('[ClearCut] background fill failed, erasing to transparent instead:', e);
      return null;
    } finally {
      this.patch({ phase: null });
    }
  }
}

/** Binary dilation with a (2r+1)² square, O(N). */
function dilate(src: Uint8Array, w: number, h: number, r: number): Uint8Array {
  const tmp = new Uint8Array(w * h);
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    let last = -Infinity;
    // forward pass: distance to last set pixel on the left; backward: on the right
    for (let x = 0; x < w; x++) {
      if (src[y * w + x]) last = x;
      if (x - last <= r) tmp[y * w + x] = 1;
    }
    last = Infinity;
    for (let x = w - 1; x >= 0; x--) {
      if (src[y * w + x]) last = x;
      if (last - x <= r) tmp[y * w + x] = 1;
    }
  }
  for (let x = 0; x < w; x++) {
    let last = -Infinity;
    for (let y = 0; y < h; y++) {
      if (tmp[y * w + x]) last = y;
      if (y - last <= r) out[y * w + x] = 1;
    }
    last = Infinity;
    for (let y = h - 1; y >= 0; y--) {
      if (tmp[y * w + x]) last = y;
      if (last - y <= r) out[y * w + x] = 1;
    }
  }
  return out;
}

/** Soft 0..255 alpha from a binary mask: box-blurred, but the hole itself stays fully opaque. */
function feather(src: Uint8Array, w: number, h: number, r: number): Uint8Array {
  const grown = dilate(src, w, h, r);
  const f = new Float32Array(w * h);
  for (let i = 0; i < f.length; i++) f[i] = grown[i];
  const tmp = new Float32Array(w * h);
  const k = 2 * r + 1;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let d = -r; d <= r; d++) s += f[y * w + Math.min(w - 1, Math.max(0, x + d))];
      tmp[y * w + x] = s / k;
    }
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let d = -r; d <= r; d++) s += tmp[Math.min(h - 1, Math.max(0, y + d)) * w + x];
      out[y * w + x] = src[y * w + x] ? 255 : Math.round((s / k) * 255);
    }
  return out;
}
