export type ModelId = 'sam' | 'inpaint';

export type WorkerIn =
  | { type: 'load'; model: ModelId }
  | {
      type: 'segment';
      id: number;
      /** Crop resized (squashed) to 1024×1024 for the SAM encoder. */
      small: ArrayBuffer;
      /** Crop at "guide" resolution (≤ 2048 long side) used for edge refinement and output. */
      guide: ArrayBuffer;
      gw: number;
      gh: number;
      /** Lasso polygon in guide coordinates (x0, y0, x1, y1, …). */
      poly: Float32Array;
    }
  | { type: 'inpaint'; id: number; rgba: ArrayBuffer; hole: ArrayBuffer; w: number; h: number };

export type WorkerOut =
  | { type: 'progress'; model: ModelId; loaded: number; total: number }
  | { type: 'ready'; model: ModelId }
  | { type: 'error'; model?: ModelId; id?: number; message: string }
  | { type: 'segmented'; id: number; alpha: Uint8Array | null; ms: number }
  | { type: 'inpainted'; id: number; rgba: Uint8ClampedArray; ms: number };
