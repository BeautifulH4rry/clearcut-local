/// <reference lib="webworker" />
/**
 * Local AI worker (onnxruntime-web, WASM). Nothing ever leaves the browser.
 *
 * segment : SAM 2.1 (hiera-tiny) finds the object enclosed by the user's lasso
 *           (prompted with the lasso's box and with points inside it), then a guided
 *           filter snaps the mask to the real image edges.
 * inpaint : MI-GAN fills an erased region so it blends with the surrounding background.
 */
import * as ort from 'onnxruntime-web/wasm';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import mjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import type { ModelId, WorkerIn, WorkerOut } from './protocol';

const S = 1024; // SAM input size
const G = 256; // SAM mask grid size
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
/** Masks below these are SAM guesses on texture / flat areas, not real objects. */
const MIN_IOU = 0.6;
const MIN_STABILITY = 0.6;

const BASE = import.meta.env.BASE_URL;
const MODELS = `${BASE}models/`;

ort.env.wasm.wasmPaths = { wasm: new URL(wasmUrl, self.location.href).href, mjs: new URL(mjsUrl, self.location.href).href };
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1)) : 1;
ort.env.wasm.proxy = false;

const post = (m: WorkerOut, transfer: Transferable[] = []) => (self as DedicatedWorkerGlobalScope).postMessage(m, transfer);

// ───────────────────────── model loading ─────────────────────────

type Manifest = Record<string, { parts: string[]; size: number }>;
let manifestP: Promise<Manifest> | null = null;
const manifest = () =>
  (manifestP ??= fetch(`${MODELS}manifest.json`).then((r) => {
    if (!r.ok) throw new Error(`manifest.json: HTTP ${r.status}`);
    return r.json() as Promise<Manifest>;
  }));

/** Download several (possibly split) files, reporting combined progress. */
async function download(model: ModelId, keys: string[]): Promise<Uint8Array[]> {
  const m = await manifest();
  const total = keys.reduce((a, k) => a + m[k].size, 0);
  let loaded = 0;
  return Promise.all(
    keys.map(async (k) => {
      const out = new Uint8Array(m[k].size);
      let o = 0;
      for (const part of m[k].parts) {
        const r = await fetch(MODELS + part);
        if (!r.ok || !r.body) throw new Error(`${part}: HTTP ${r.status}`);
        const reader = r.body.getReader();
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          out.set(value, o);
          o += value.byteLength;
          loaded += value.byteLength;
          post({ type: 'progress', model, loaded, total });
        }
      }
      if (o !== out.length) throw new Error(`${k}: size mismatch`);
      return out;
    }),
  );
}

const OPTS: ort.InferenceSession.SessionOptions = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };

let samP: Promise<{ enc: ort.InferenceSession; dec: ort.InferenceSession }> | null = null;
const loadSam = () =>
  (samP ??= (async () => {
    const [enc, encData, dec, decData] = await download('sam', ['samEncoder', 'samEncoderData', 'samDecoder', 'samDecoderData']);
    const e = await ort.InferenceSession.create(enc, { ...OPTS, externalData: [{ path: 'vision_encoder_int8.onnx_data', data: encData }] });
    const d = await ort.InferenceSession.create(dec, {
      ...OPTS,
      externalData: [{ path: 'prompt_encoder_mask_decoder_int8.onnx_data', data: decData }],
    });
    return { enc: e, dec: d };
  })().catch((err) => {
    samP = null;
    throw err;
  }));

let inpaintP: Promise<ort.InferenceSession> | null = null;
const loadInpaint = () =>
  (inpaintP ??= (async () => {
    const [buf] = await download('inpaint', ['inpaint']);
    return ort.InferenceSession.create(buf, OPTS);
  })().catch((err) => {
    inpaintP = null;
    throw err;
  }));

// ───────────────────────── grid geometry ─────────────────────────

/** Nonzero-winding scanline fill of `poly` (grid coords) into a G×G bitmap. */
function rasterize(poly: Float32Array): Uint8Array {
  const out = new Uint8Array(G * G);
  const n = poly.length / 2;
  const xs: Array<[number, number]> = [];
  for (let gy = 0; gy < G; gy++) {
    const yc = gy + 0.5;
    xs.length = 0;
    for (let i = 0, j = n - 1; i < n; j = i++) {
      const x0 = poly[j * 2], y0 = poly[j * 2 + 1];
      const x1 = poly[i * 2], y1 = poly[i * 2 + 1];
      if ((y0 <= yc && y1 > yc) || (y1 <= yc && y0 > yc)) xs.push([x0 + ((yc - y0) / (y1 - y0)) * (x1 - x0), y1 > y0 ? 1 : -1]);
    }
    if (xs.length < 2) continue;
    xs.sort((a, b) => a[0] - b[0]);
    let wind = 0;
    for (let k = 0; k < xs.length - 1; k++) {
      wind += xs[k][1];
      if (wind === 0) continue;
      const a = Math.max(0, Math.ceil(xs[k][0] - 0.5));
      const b = Math.min(G - 1, Math.floor(xs[k + 1][0] - 0.5));
      for (let gx = a; gx <= b; gx++) out[gy * G + gx] = 1;
    }
  }
  return out;
}

/** Chamfer distance (cells) to the nearest seed. Seeds = cells where `isSeed` is true. */
function chamfer(isSeed: (i: number) => boolean): Float32Array {
  const d = new Float32Array(G * G);
  for (let i = 0; i < d.length; i++) d[i] = isSeed(i) ? 0 : 1e9;
  const D2 = Math.SQRT2;
  const at = (x: number, y: number) => (x < 0 || y < 0 || x >= G || y >= G ? 1e9 : d[y * G + x]);
  for (let y = 0; y < G; y++)
    for (let x = 0; x < G; x++) {
      const i = y * G + x;
      if (d[i]) d[i] = Math.min(d[i], at(x - 1, y) + 1, at(x, y - 1) + 1, at(x - 1, y - 1) + D2, at(x + 1, y - 1) + D2);
    }
  for (let y = G - 1; y >= 0; y--)
    for (let x = G - 1; x >= 0; x--) {
      const i = y * G + x;
      if (d[i]) d[i] = Math.min(d[i], at(x + 1, y) + 1, at(x, y + 1) + 1, at(x + 1, y + 1) + D2, at(x - 1, y + 1) + D2);
    }
  return d;
}

/** Grid cells under the lasso line (off-image parts are clamped onto the crop edge). */
function lineCells(poly: Float32Array): number[] {
  const set = new Set<number>();
  const n = poly.length / 2;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const x0 = poly[j * 2], y0 = poly[j * 2 + 1];
    const x1 = poly[i * 2], y1 = poly[i * 2 + 1];
    const steps = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0) * 2));
    for (let s = 0; s < steps; s++) {
      const t = s / steps;
      const x = Math.min(G - 1, Math.max(0, Math.floor(x0 + (x1 - x0) * t)));
      const y = Math.min(G - 1, Math.max(0, Math.floor(y0 + (y1 - y0) * t)));
      set.add(y * G + x);
    }
  }
  return [...set];
}

interface Geo {
  inside: Uint8Array;
  insideCount: number;
  line: number[];
  lineDist: Float32Array;
  box: [number, number, number, number]; // lasso bbox in SAM (1024) coords
}

/**
 * Size inside the lasso if this mask is an object enclosed by it, else -1.
 * The lasso may cut through the object a little (e.g. a tight loop clipping corners),
 * but a mask that spills far outside or runs along the lasso line is background.
 */
function enclosedArea(L: Float32Array, g: Geo): number {
  let area = 0, inA = 0, near = 0;
  for (let i = 0; i < L.length; i++) {
    if (L[i] <= 0) continue;
    area++;
    if (g.inside[i]) {
      inA++;
      if (g.lineDist[i] <= 2) near++;
    }
  }
  if (area < 4 || inA < g.insideCount * 0.002) return -1;
  if (inA / area < 0.6) return -1; // spills far outside → background
  if (near / inA > 0.25) return -1; // hugs the lasso line → background
  let touch = 0;
  for (const c of g.line) if (L[c] > 0) touch++;
  if (touch / Math.max(1, g.line.length) > 0.4) return -1;
  return inA;
}

/** SAM stability score: IoU of the mask thresholded at +1 vs -1. */
function stability(L: Float32Array): number {
  let hi = 0, lo = 0;
  for (let i = 0; i < L.length; i++) {
    if (L[i] > 1) hi++;
    if (L[i] > -1) lo++;
  }
  return lo ? hi / lo : 0;
}

/** Up to `n` well-separated points deep inside `mask` (farthest-point sampling). */
function spreadPoints(mask: Uint8Array, n: number, minFrac = 0.35): number[] {
  const d = chamfer((i) => !mask[i]);
  let maxD = 0, first = -1;
  for (let i = 0; i < d.length; i++) if (d[i] > maxD) (maxD = d[i]), (first = i);
  if (first < 0 || maxD < 1) return [];
  const minD = Math.max(1, maxD * minFrac);
  const pool: number[] = [];
  for (let i = 0; i < d.length; i += 1) if (d[i] >= minD) pool.push(i);
  const pts = [first];
  while (pts.length < n) {
    let best = -1, bestDist = 0;
    for (const c of pool) {
      const cx = c % G, cy = (c / G) | 0;
      let md = Infinity;
      for (const q of pts) md = Math.min(md, Math.hypot(cx - (q % G), cy - ((q / G) | 0)));
      if (md > bestDist) (bestDist = md), (best = c);
    }
    if (best < 0 || bestDist < 4) break;
    pts.push(best);
  }
  return pts;
}

/** Cells of connected components (L > 0) at least 8% the size of the largest. */
function mainComponents(L: Float32Array): number[] {
  const label = new Int32Array(L.length).fill(-1);
  const comps: number[][] = [];
  const stack: number[] = [];
  for (let s = 0; s < L.length; s++) {
    if (L[s] <= 0 || label[s] >= 0) continue;
    const id = comps.length;
    const cells: number[] = [];
    label[s] = id;
    stack.push(s);
    while (stack.length) {
      const c = stack.pop()!;
      cells.push(c);
      const x = c % G, y = (c / G) | 0;
      for (const nb of [x > 0 ? c - 1 : -1, x < G - 1 ? c + 1 : -1, y > 0 ? c - G : -1, y < G - 1 ? c + G : -1]) {
        if (nb >= 0 && L[nb] > 0 && label[nb] < 0) {
          label[nb] = id;
          stack.push(nb);
        }
      }
    }
    comps.push(cells);
  }
  const biggest = comps.reduce((m, c) => Math.max(m, c.length), 0);
  return comps.filter((c) => c.length >= biggest * 0.08).flat();
}

// ───────────────────────── edge refinement ─────────────────────────

/** Box mean filter (radius r) with clamped borders, O(N). */
function boxMean(src: Float32Array, w: number, h: number, r: number): Float32Array {
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let acc = 0;
    for (let x = -r; x <= r; x++) acc += src[row + Math.min(w - 1, Math.max(0, x))];
    for (let x = 0; x < w; x++) {
      tmp[row + x] = acc / (2 * r + 1);
      acc += src[row + Math.min(w - 1, x + r + 1)] - src[row + Math.max(0, x - r)];
    }
  }
  for (let x = 0; x < w; x++) {
    let acc = 0;
    for (let y = -r; y <= r; y++) acc += tmp[Math.min(h - 1, Math.max(0, y)) * w + x];
    for (let y = 0; y < h; y++) {
      out[y * w + x] = acc / (2 * r + 1);
      acc += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x];
    }
  }
  return out;
}

/** Guided filter (He et al.) — makes the soft mask follow edges of the guide image. */
function guidedFilter(I: Float32Array, p: Float32Array, w: number, h: number, r: number, eps: number): Float32Array {
  const n = w * h;
  const II = new Float32Array(n);
  const Ip = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    II[i] = I[i] * I[i];
    Ip[i] = I[i] * p[i];
  }
  const mI = boxMean(I, w, h, r);
  const mp = boxMean(p, w, h, r);
  const mII = boxMean(II, w, h, r);
  const mIp = boxMean(Ip, w, h, r);
  const a = II; // reuse buffers
  const b = Ip;
  for (let i = 0; i < n; i++) {
    const varI = mII[i] - mI[i] * mI[i];
    const cov = mIp[i] - mI[i] * mp[i];
    a[i] = cov / (varI + eps);
    b[i] = mp[i] - a[i] * mI[i];
  }
  const ma = boxMean(a, w, h, r);
  const mb = boxMean(b, w, h, r);
  for (let i = 0; i < n; i++) ma[i] = ma[i] * I[i] + mb[i];
  return ma;
}

// ───────────────────────── segmentation ─────────────────────────

async function segment(small: Uint8ClampedArray, guide: Uint8ClampedArray, gw: number, gh: number, poly: Float32Array) {
  const { enc, dec } = await loadSam();

  // 1) Encode (SAM 2 resizes to 1024×1024 without keeping aspect ratio).
  const px = new Float32Array(3 * S * S);
  const P = S * S;
  for (let i = 0, o = 0; o < P; i += 4, o++) {
    px[o] = (small[i] / 255 - MEAN[0]) / STD[0];
    px[P + o] = (small[i + 1] / 255 - MEAN[1]) / STD[1];
    px[2 * P + o] = (small[i + 2] / 255 - MEAN[2]) / STD[2];
  }
  const e = await enc.run({ pixel_values: new ort.Tensor('float32', px, [1, 3, S, S]) });
  const embeds = {
    'image_embeddings.0': e['image_embeddings.0'],
    'image_embeddings.1': e['image_embeddings.1'],
    'image_embeddings.2': e['image_embeddings.2'],
  };

  // 2) Lasso geometry on the 256 grid (grid covers the whole crop).
  const kx = G / gw, ky = G / gh;
  const gpoly = new Float32Array(poly.length);
  let bx0 = Infinity, by0 = Infinity, bx1 = -Infinity, by1 = -Infinity;
  for (let i = 0; i < poly.length; i += 2) {
    gpoly[i] = poly[i] * kx;
    gpoly[i + 1] = poly[i + 1] * ky;
    bx0 = Math.min(bx0, gpoly[i]);
    by0 = Math.min(by0, gpoly[i + 1]);
    bx1 = Math.max(bx1, gpoly[i]);
    by1 = Math.max(by1, gpoly[i + 1]);
  }
  const inside = rasterize(gpoly);
  let insideCount = 0;
  for (let i = 0; i < inside.length; i++) insideCount += inside[i];
  if (insideCount < 4) return null;
  const line = lineCells(gpoly);
  const lineSet = new Uint8Array(G * G);
  for (const c of line) lineSet[c] = 1;
  const geo: Geo = {
    inside,
    insideCount,
    line,
    lineDist: chamfer((i) => lineSet[i] === 1),
    box: [Math.max(0, bx0) * 4, Math.max(0, by0) * 4, Math.min(G, bx1) * 4, Math.min(G, by1) * 4],
  };

  const cellXY = (c: number): [number, number] => [((c % G) + 0.5) * 4, (((c / G) | 0) + 0.5) * 4];

  // 3) Decoder helper: optional box + points (label 1 = object, 0 = background).
  async function decode(pos: number[], neg: number[], useBox: boolean) {
    const pts = [...pos.map((c) => [...cellXY(c), 1]), ...neg.map((c) => [...cellXY(c), 0])];
    if (!pts.length) pts.push([0, 0, -10]); // "no point" padding
    const N = pts.length;
    const coords = new Float32Array(N * 2);
    const labels = new BigInt64Array(N);
    pts.forEach(([x, y, l], i) => {
      coords[i * 2] = x;
      coords[i * 2 + 1] = y;
      labels[i] = BigInt(l);
    });
    const r = await dec.run({
      input_points: new ort.Tensor('float32', coords, [1, 1, N, 2]),
      input_labels: new ort.Tensor('int64', labels, [1, 1, N]),
      input_boxes: useBox
        ? new ort.Tensor('float32', Float32Array.from(geo.box), [1, 1, 4])
        : new ort.Tensor('float32', new Float32Array(0), [1, 0, 4]),
      ...embeds,
    });
    const masks = r.pred_masks.data as Float32Array;
    const iou = r.iou_scores.data as Float32Array;
    const obj = (r.object_score_logits.data as Float32Array)[0];
    let best: Float32Array | null = null;
    let bestScore = -Infinity;
    if (obj <= 0) return { best, bestScore };
    for (let m = 0; m < 3; m++) {
      if (iou[m] < MIN_IOU) continue;
      const L = masks.slice(m * G * G, (m + 1) * G * G);
      const a = enclosedArea(L, geo);
      if (a < 0) continue;
      const st = stability(L);
      if (st < MIN_STABILITY) continue;
      const score = iou[m] * st * Math.sqrt(a);
      if (score > bestScore) (bestScore = score), (best = L);
    }
    return { best, bestScore };
  }

  // 4) Candidates: the lasso's bounding box, and single points deep inside the lasso
  //    (without the box, which may also cover neighbouring things). Best enclosed mask wins.
  const pick = { L: null as Float32Array | null, score: -Infinity };
  const tryPrompt = async (pos: number[], useBox: boolean) => {
    try {
      const r = await decode(pos, [], useBox);
      if (r.best && r.bestScore > pick.score) (pick.score = r.bestScore), (pick.L = r.best);
    } catch (err) {
      if (useBox) throw err;
      console.warn('[ClearCut] point prompt failed', err);
    }
  };
  await tryPrompt([], true);
  for (const c of spreadPoints(inside, 5, 0.2)) await tryPrompt([c], false);
  if (!pick.L) return null;
  const L = pick.L;

  // 6) Drop detached blobs; keep the soft band only next to the object.
  const keep = new Uint8Array(G * G);
  for (const c of mainComponents(L)) keep[c] = 1;
  const near = chamfer((i) => keep[i] === 1);
  for (let i = 0; i < L.length; i++) if (near[i] > 1.5) L[i] = -12;

  // 7) Upsample logits (bilinear) to guide resolution → soft alpha.
  const n = gw * gh;
  const alpha = new Float32Array(n);
  const sx = G / gw, sy = G / gh;
  for (let y = 0; y < gh; y++) {
    const v = Math.min(G - 1, Math.max(0, (y + 0.5) * sy - 0.5));
    const y0 = Math.min(G - 2, Math.floor(v));
    const fy = v - y0;
    for (let x = 0; x < gw; x++) {
      const u = Math.min(G - 1, Math.max(0, (x + 0.5) * sx - 0.5));
      const x0 = Math.min(G - 2, Math.floor(u));
      const fx = u - x0;
      const i0 = y0 * G + x0;
      const top = L[i0] + (L[i0 + 1] - L[i0]) * fx;
      const bot = L[i0 + G] + (L[i0 + G + 1] - L[i0 + G]) * fx;
      const l = top + (bot - top) * fy;
      alpha[y * gw + x] = 1 / (1 + Math.exp(-l * 2));
    }
  }

  // 8) Edge refinement with a guided filter on the luminance of the crop.
  const I = new Float32Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) I[i] = (0.299 * guide[j] + 0.587 * guide[j + 1] + 0.114 * guide[j + 2]) / 255;
  const cell = Math.max(gw, gh) / G; // guide px per SAM cell
  const r = Math.max(2, Math.min(24, Math.round(cell * 1.5)));
  const q = guidedFilter(I, alpha, gw, gh, r, 1e-3);
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    // Slight contrast boost so interiors stay solid and background stays clean.
    const v = (q[i] - 0.5) * 1.25 + 0.5;
    out[i] = v <= 0.02 ? 0 : v >= 0.98 ? 255 : Math.round(v * 255);
  }
  return out;
}

// ───────────────────────── inpainting ─────────────────────────

async function inpaint(rgba: Uint8ClampedArray, hole: Uint8Array, w: number, h: number) {
  const sess = await loadInpaint();
  const n = w * h;
  const img = new Uint8Array(3 * n);
  const mask = new Uint8Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    img[i] = rgba[j];
    img[n + i] = rgba[j + 1];
    img[2 * n + i] = rgba[j + 2];
    mask[i] = hole[i] ? 0 : 255; // MI-GAN: 255 = known pixel, 0 = fill
  }
  const r = await sess.run({
    image: new ort.Tensor('uint8', img, [1, 3, h, w]),
    mask: new ort.Tensor('uint8', mask, [1, 1, h, w]),
  });
  const res = r.result.data as Uint8Array;
  const out = new Uint8ClampedArray(4 * n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    out[j] = res[i];
    out[j + 1] = res[n + i];
    out[j + 2] = res[2 * n + i];
    out[j + 3] = 255;
  }
  return out;
}

// ───────────────────────── messaging ─────────────────────────

self.onmessage = async (ev: MessageEvent<WorkerIn>) => {
  const msg = ev.data;
  if (msg.type === 'load') {
    try {
      await (msg.model === 'sam' ? loadSam() : loadInpaint());
      post({ type: 'ready', model: msg.model });
    } catch (err) {
      post({ type: 'error', model: msg.model, message: String((err as Error)?.message ?? err) });
    }
    return;
  }
  const t0 = performance.now();
  try {
    if (msg.type === 'segment') {
      const alpha = await segment(new Uint8ClampedArray(msg.small), new Uint8ClampedArray(msg.guide), msg.gw, msg.gh, msg.poly);
      const ms = Math.round(performance.now() - t0);
      post({ type: 'segmented', id: msg.id, alpha, ms }, alpha ? [alpha.buffer] : []);
    } else if (msg.type === 'inpaint') {
      const rgba = await inpaint(new Uint8ClampedArray(msg.rgba), new Uint8Array(msg.hole), msg.w, msg.h);
      post({ type: 'inpainted', id: msg.id, rgba, ms: Math.round(performance.now() - t0) }, [rgba.buffer]);
    }
  } catch (err) {
    post({ type: 'error', id: msg.id, message: String((err as Error)?.message ?? err) });
  }
};
