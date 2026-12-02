/**
 * Downloads the local AI models into public/models and splits large files into
 * <20 MiB parts (Cloudflare Pages serves files up to 25 MiB).
 *
 *   node scripts/fetch-models.mjs
 *
 * - SAM 2.1 hiera-tiny (int8)  : object segmentation   (Apache-2.0)
 * - MI-GAN pipeline v2         : background inpainting (MIT)
 */
import fs from 'node:fs';
import path from 'node:path';

const OUT = path.resolve(import.meta.dirname, '../public/models');
const PART = 20 * 1024 * 1024;

const SAM = 'https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/';
const MIGAN = 'https://huggingface.co/andraniksargsyan/migan/resolve/main/';

const FILES = [
  { key: 'samEncoder', url: SAM + 'vision_encoder_int8.onnx', name: 'sam2/vision_encoder_int8.onnx' },
  { key: 'samEncoderData', url: SAM + 'vision_encoder_int8.onnx_data', name: 'sam2/vision_encoder_int8.onnx_data' },
  { key: 'samDecoder', url: SAM + 'prompt_encoder_mask_decoder_int8.onnx', name: 'sam2/prompt_encoder_mask_decoder_int8.onnx' },
  { key: 'samDecoderData', url: SAM + 'prompt_encoder_mask_decoder_int8.onnx_data', name: 'sam2/prompt_encoder_mask_decoder_int8.onnx_data' },
  { key: 'inpaint', url: MIGAN + 'migan_pipeline_v2.onnx', name: 'migan/migan_pipeline_v2.onnx' },
];

const manifest = {};
for (const f of FILES) {
  process.stdout.write(`↓ ${f.name} … `);
  const res = await fetch(f.url);
  if (!res.ok) throw new Error(`${f.url}: HTTP ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  const dir = path.join(OUT, path.dirname(f.name));
  fs.mkdirSync(dir, { recursive: true });
  for (const old of fs.readdirSync(dir)) if (old.startsWith(path.basename(f.name))) fs.unlinkSync(path.join(dir, old));
  const parts = [];
  if (buf.length <= PART) {
    fs.writeFileSync(path.join(OUT, f.name), buf);
    parts.push(f.name);
  } else {
    for (let i = 0, o = 0; o < buf.length; i++, o += PART) {
      const name = `${f.name}.part${i}`;
      fs.writeFileSync(path.join(OUT, name), buf.subarray(o, o + PART));
      parts.push(name);
    }
  }
  manifest[f.key] = { parts, size: buf.length };
  console.log(`${(buf.length / 1048576).toFixed(1)} MB in ${parts.length} part(s)`);
}
fs.writeFileSync(path.join(OUT, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
console.log('✓ public/models/manifest.json');
